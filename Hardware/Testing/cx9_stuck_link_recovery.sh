#!/bin/bash
# cx9_stuck_link_recover.sh - find CX9 Ethernet ports stuck in "Signal detect" and
# recover them by re-initialising the optical module's host-side datapath.
#
# What a reset does: writes CMIS upper page 10h byte 128 (DPDeinit) for the
# module's active lanes, waits, then restores it. The module's datapath goes
# Deactivated -> Init -> Activated; its light to the peer and its output to the
# CX9 drop for a few seconds. Nothing else is written. Only ports that are
# admin-UP, carrier-down and in "Signal detect" are ever touched.
#
# MFT gotcha this script works around: on MFT 4.35 "mlxlink --cable --write"
# zero-pads every write to 4 bytes, so a 1-byte write to offset 128 also zeroes
# 129-131. This script always writes the full 4 bytes 128-131, preserving the
# original values of 129-131.
#
# Requires: root, MFT (mst, mlxlink) on the host.

set -u
PROG=$(basename "$0")

THRESH=45        # s a port must be seen stuck before it is reset
SETTLE=30        # s to wait for link after each reset
DEINIT_HOLD=5    # s to hold DPDeinit
MAX_TRIES=5      # resets per port before giving up
TOTAL_TIMEOUT=900
DRY_RUN=0
QUIET=0
LOGFILE=""
ONLY=()

usage() {
cat <<EOF
Usage: sudo $PROG [options] [netdev ...]

Scans every ConnectX-9 Ethernet port with a CMIS optical module, reports its
link state, and for any port that is admin-up but stuck in "Signal detect"
(opcode 57) re-initialises the module datapath until the link comes up.

Options:
  -t SECS   time a port must be observed stuck before the first reset (default $THRESH)
  -s SECS   time to wait for link after each reset (default $SETTLE)
  -m N      maximum resets per port (default $MAX_TRIES)
  -T SECS   overall time limit (default $TOTAL_TIMEOUT)
  -n        dry run: report and say what would be done, write nothing
  -q        quiet: only the final summary
  -l FILE   also append all output to FILE
  -h        this help

  netdev    limit to these interfaces (e.g. eth_p0_r2 eth_p0_r7); default: all

Exit status: 0 all checked ports up; 1 setup error; 2 one or more ports still down.
EOF
}

while getopts "t:s:m:T:nql:h" o; do
  case $o in
    t) THRESH=$OPTARG ;; s) SETTLE=$OPTARG ;; m) MAX_TRIES=$OPTARG ;;
    T) TOTAL_TIMEOUT=$OPTARG ;; n) DRY_RUN=1 ;; q) QUIET=1 ;; l) LOGFILE=$OPTARG ;;
    h) usage; exit 0 ;; *) usage; exit 1 ;;
  esac
done
shift $((OPTIND-1)); ONLY=("$@")

if [ -n "$LOGFILE" ]; then exec > >(tee -a "$LOGFILE") 2>&1; fi

ts()   { date '+%H:%M:%S'; }
say()  { [ "$QUIET" = 1 ] || echo "[$(ts)] $*"; }
note() { [ "$QUIET" = 1 ] || echo "           $*"; }
die()  { echo "[$(ts)] ERROR: $*" >&2; exit 1; }
nocolor() { sed 's/\x1b\[[0-9;]*m//g'; }

# ---------- prerequisites ----------
[ "$(id -u)" = 0 ] || die "must run as root (sudo)"
for t in mst mlxlink; do command -v $t >/dev/null || die "'$t' not found - install MFT"; done
if ! ls /dev/mst/ 2>/dev/null | grep -q mt4133_pciconf; then
  say "No CX9 devices under /dev/mst - running 'mst start'"
  mst start >/dev/null 2>&1 || die "mst start failed"
fi

# ---------- helpers ----------
# rd DEV PAGE OFF LEN -> space-separated decimal byte values
rd() {   # (hex -> decimal in bash: Ubuntu's default awk is mawk, which has no strtonum)
  local h out=""
  for h in $(mlxlink -d "$1" -p 1 --cable --read --page "$2" --offset "$3" --length "$4" 2>/dev/null |
             nocolor | awk '/Byte\[/{print $NF}'); do out+="$((h)) "; done
  echo "$out"
}
# wr4 DEV B0 B1 B2 B3 -> write 4 bytes to page 10h offset 128 (decimal args)
wr4() {
  mlxlink -d "$1" -p 1 --cable --write "$(printf '0x%02x,0x%02x,0x%02x,0x%02x' "$2" "$3" "$4" "$5")" \
    --page 0x10 --offset 128 >/dev/null 2>&1
}
# phy DEV -> "State|opcode|recommendation"
phy() {
  mlxlink -d "$1" -p 1 2>/dev/null | nocolor | awk -F': *' '
    /^State /{s=$2} /^Status Opcode/{o=$2} /^Recommendation/{r=$2}
    END{gsub(/ +$/,"",s); gsub(/ +$/,"",o); gsub(/ +$/,"",r); print s"|"o"|"r}'
}
carrier()  { cat "/sys/class/net/$1/carrier" 2>/dev/null || echo 0; }
admin_up() { (( $(cat "/sys/class/net/$1/flags" 2>/dev/null || echo 0) & 1 )); }
# dp_states DEV -> per-lane CMIS DPState nibbles for lanes 1-8 (page 11h 128-131)
dp_states() {
  local b out=""; for b in $(rd "$1" 0x11 128 4); do out+="$((b & 15)) $((b >> 4)) "; done; echo "$out"
}
dpname() { case $1 in 1) echo Deactivated;; 2) echo Init;; 3) echo Deinit;; 4) echo Activated;;
                      5) echo TxTurnOn;; 6) echo TxTurnOff;; 7) echo Initialized;; *) echo "?$1";; esac; }

# lane_mask DEV -> bitmask of lanes in use (staged DPConfig AppSel != 0; fallback: DPState Activated)
lane_mask() {
  local i=0 m=0 b
  for b in $(rd "$1" 0x10 145 8); do (( (b >> 4) != 0 )) && m=$((m | (1 << i))); i=$((i+1)); done
  if [ $m = 0 ]; then
    i=0; for b in $(dp_states "$1"); do [ "$b" = 4 ] && m=$((m | (1 << i))); i=$((i+1)); done
  fi
  echo $m
}

# ---------- discovery ----------
say "Discovering ConnectX-9 Ethernet ports ('mst status -v')"
declare -a PORTS
while read -r dev bdf net; do
  nd=${net#net-}
  [ -e "/sys/class/net/$nd" ] || continue
  if [ ${#ONLY[@]} -gt 0 ]; then printf '%s\n' "${ONLY[@]}" | grep -qx "$nd" || continue; fi
  PORTS+=("$nd|$dev|$bdf")
done < <(mst status -v 2>/dev/null | awk '/^ConnectX9\(/ && $2 ~ /mt4133_pciconf[0-9]+$/ && $5 ~ /^net-/ {print $2, $3, $5}')
[ ${#PORTS[@]} -gt 0 ] || die "no matching CX9 Ethernet ports found"

declare -A DEV BDF PN SN FW STATE0 TRIES RESULT DOWNSINCE UPAT LASTMSG
CAND=()
say "Found ${#PORTS[@]} port(s). Reading link and module state:"
[ "$QUIET" = 1 ] || printf '           %-11s %-8s %-6s %-6s %-14s %-4s %-17s %-15s %s\n' \
  PORT PCI ADMIN CARRIER PHY_STATE OPC MODULE_PN MODULE_SN MODULE_FW
for p in "${PORTS[@]}"; do
  IFS='|' read -r nd dev bdf <<<"$p"; DEV[$nd]=$dev; BDF[$nd]=$bdf
  m=$(mlxlink -d "$dev" -p 1 -m 2>/dev/null | nocolor)
  PN[$nd]=$(awk -F': *' '/^Vendor Part Number/{print $2}' <<<"$m" | xargs)
  SN[$nd]=$(awk -F': *' '/^Vendor Serial Number/{print $2}' <<<"$m" | xargs)
  FW[$nd]=$(awk -F': *' '/^FW Version/{print $2}' <<<"$m" | xargs)
  IFS='|' read -r st op rec <<<"$(phy "$dev")"
  au=$(admin_up "$nd" && echo up || echo DOWN); ca=$(carrier "$nd")
  if [ -n "$st" ]; then STATE0[$nd]="$st (opcode $op)"; else STATE0[$nd]="-"; fi
  [ "$QUIET" = 1 ] || printf '           %-11s %-8s %-6s %-6s %-14s %-4s %-17s %-15s %s\n' \
    "$nd" "$bdf" "$au" "$ca" "$st" "$op" "${PN[$nd]:--}" "${SN[$nd]:--}" "${FW[$nd]:--}"
  TRIES[$nd]=0
  if [ "$ca" = 1 ]; then RESULT[$nd]="up"
  elif [ "$au" = DOWN ]; then RESULT[$nd]="skipped: interface admin-down"
  elif [ -z "${PN[$nd]}" ]; then RESULT[$nd]="skipped: no module info"
  elif [ "$st" != "Signal detect" ]; then RESULT[$nd]="skipped: down in state '$st' (opcode $op) - not the signal-detect stall"
  else
    RESULT[$nd]="stuck"; CAND+=("$nd")
    # Start the stall clock at the kernel's last "<netdev>: Link down" if there is one,
    # so a port that has been stuck for hours is reset without waiting another THRESH s.
    kd=$(journalctl -k -b 0 --no-pager -o short-unix 2>/dev/null | grep -F "$nd: Link down" | tail -1 | awk '{print int($1)}')
    if [ -n "$kd" ] && (( kd <= $(date +%s) )); then DOWNSINCE[$nd]=$kd; else DOWNSINCE[$nd]=$(date +%s); fi
  fi
done

if [ ${#CAND[@]} = 0 ]; then
  say "No port is in the signal-detect stall. Nothing to do."
else
  say "${#CAND[@]} port(s) down in 'Signal detect': ${CAND[*]}"
  for nd in "${CAND[@]}"; do note "$nd: link down for $(( $(date +%s) - DOWNSINCE[$nd] ))s (from kernel log, or since this script started if none)"; done
  note "A port still in Signal detect after ${THRESH}s is treated as stuck."
  note "Recovery = re-initialise the module datapath (CMIS page 10h byte 128 DPDeinit set ${DEINIT_HOLD}s, then cleared)."
  [ "$DRY_RUN" = 1 ] && note "DRY RUN: no writes will be made."
fi

# ---------- recovery loop ----------
START=$(date +%s)
reset_port() {  # reset_port NETDEV
  local nd=$1 dev=${DEV[$1]} b orig mask s
  orig=($(rd "$dev" 0x10 128 4))
  if [ ${#orig[@]} != 4 ]; then say "$nd: could not read module page 10h - skipping this attempt"; return 1; fi
  if [ "${orig[0]}" != 0 ]; then
    say "$nd: DPDeinit is already set (0x$(printf %02x "${orig[0]}")) - someone else is driving this module; not touching it"
    RESULT[$nd]="skipped: DPDeinit already set by someone else"; return 2
  fi
  mask=$(lane_mask "$dev")
  if [ "$mask" = 0 ]; then say "$nd: could not determine the module's active lanes - not touching it"; RESULT[$nd]="skipped: no active lanes found"; return 2; fi
  s=$(dp_states "$dev")
  say "$nd: reset #$((TRIES[$nd]+1)) - module datapath re-init on lane mask 0x$(printf %02x "$mask")"
  note "before: DPState lanes 1-8 = $(for x in $s; do printf '%s ' "$(dpname $x)"; done)"
  note "page 10h 128-131 before = $(printf '0x%02x ' "${orig[@]}")"
  if [ "$DRY_RUN" = 1 ]; then note "DRY RUN: would write $(printf '0x%02x,0x%02x,0x%02x,0x%02x' "$mask" "${orig[1]}" "${orig[2]}" "${orig[3]}"), hold ${DEINIT_HOLD}s, then restore"; return 0; fi
  wr4 "$dev" "$mask" "${orig[1]}" "${orig[2]}" "${orig[3]}"
  sleep 1; s=$(dp_states "$dev")
  note "DPDeinit set; DPState now = $(for x in $s; do printf '%s ' "$(dpname $x)"; done)"
  sleep $((DEINIT_HOLD-1))
  wr4 "$dev" "${orig[@]}"
  b=($(rd "$dev" 0x10 128 4))
  if [ "${b[*]}" != "${orig[*]}" ]; then
    say "$nd: WARNING page 10h 128-131 reads $(printf '0x%02x ' "${b[@]}") after restore, expected $(printf '0x%02x ' "${orig[@]}") - retrying restore"
    wr4 "$dev" "${orig[@]}"
  fi
  note "DPDeinit released; module re-initialising its datapath"
  TRIES[$nd]=$((TRIES[$nd]+1)); return 0
}

while :; do
  pending=()
  for nd in "${CAND[@]}"; do [ "${RESULT[$nd]}" = stuck ] && pending+=("$nd"); done
  [ ${#pending[@]} = 0 ] && break
  if (( $(date +%s) - START > TOTAL_TIMEOUT )); then say "Overall time limit (${TOTAL_TIMEOUT}s) reached"; break; fi

  for nd in "${pending[@]}"; do
    dev=${DEV[$nd]}
    if [ "$(carrier "$nd")" = 1 ]; then
      UPAT[$nd]=$(( $(date +%s) - DOWNSINCE[$nd] ))
      RESULT[$nd]="up (recovered by itself, no reset)"; say "$nd: link came up by itself"; continue
    fi
    IFS='|' read -r st op rec <<<"$(phy "$dev")"
    if [ "$st" != "Signal detect" ]; then
      say "$nd: now in state '$st' (opcode $op: $rec) - link is training, waiting"; continue
    fi
    waited=$(( $(date +%s) - DOWNSINCE[$nd] ))
    if [ ${TRIES[$nd]} = 0 ] && (( waited < THRESH )); then
      if [ "${LASTMSG[$nd]:-x}" != $((waited / 10)) ]; then
        say "$nd: in Signal detect (opcode $op), down ${waited}s of ${THRESH}s before acting"; LASTMSG[$nd]=$((waited / 10))
      fi
      continue
    fi
    if (( TRIES[$nd] >= MAX_TRIES )); then
      RESULT[$nd]="STILL DOWN after ${TRIES[$nd]} resets"; say "$nd: giving up after ${TRIES[$nd]} resets"; continue
    fi
    reset_port "$nd" || continue
    [ "$DRY_RUN" = 1 ] && { RESULT[$nd]="would reset (dry run)"; continue; }
    say "$nd: waiting up to ${SETTLE}s for link"
    t0=$(date +%s); last=""
    while (( $(date +%s) - t0 < SETTLE )); do
      if [ "$(carrier "$nd")" = 1 ]; then break; fi
      IFS='|' read -r st op rec <<<"$(phy "$dev")"
      [ "$st|$op" != "$last" ] && note "+$(( $(date +%s) - t0 ))s  CX9 state: $st (opcode $op)"; last="$st|$op"
      sleep 2
    done
    if [ "$(carrier "$nd")" = 1 ]; then
      UPAT[$nd]=$(( $(date +%s) - DOWNSINCE[$nd] ))
      RESULT[$nd]="RECOVERED after ${TRIES[$nd]} reset(s)"
      say "$nd: LINK UP $(( $(date +%s) - t0 ))s after reset #${TRIES[$nd]}"
    else
      say "$nd: still down after reset #${TRIES[$nd]} (state: $st, opcode $op) - will retry"
    fi
  done
  sleep 2
done
for nd in "${CAND[@]}"; do [ "${RESULT[$nd]}" = stuck ] && RESULT[$nd]="STILL DOWN (time limit) after ${TRIES[$nd]} resets"; done

# ---------- summary ----------
echo
echo "================ $PROG summary  $(date '+%F %T') ================"
printf '%-11s %-8s %-17s %-15s %-11s %-30s %s\n' PORT PCI MODULE_PN MODULE_SN MODULE_FW "INITIAL STATE" RESULT
rc=0
for p in "${PORTS[@]}"; do
  IFS='|' read -r nd dev bdf <<<"$p"
  r=${RESULT[$nd]}; [ -n "${UPAT[$nd]:-}" ] && r+=" (up ${UPAT[$nd]}s after first seen down)"
  printf '%-11s %-8s %-17s %-15s %-11s %-30s %s\n' "$nd" "$bdf" "${PN[$nd]:--}" "${SN[$nd]:--}" "${FW[$nd]:--}" "${STATE0[$nd]}" "$r"
  [ "$(carrier "$nd")" = 1 ] || { admin_up "$nd" && rc=2; }
done
[ "$DRY_RUN" = 1 ] && echo "(dry run - nothing was written)"
exit $rc

