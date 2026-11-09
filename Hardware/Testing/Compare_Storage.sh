#!/bin/bash

RESULT_CSV="results.csv"
DEFAULT_BS="1M"

echo "Device,BS,DD_MBps,FIO_MBps,Diff_Percent" > "${RESULT_CSV}"

run_test() {

    local DEV="$1"
    local BS="$2"

    DEVICE="/dev/${DEV}"

    if [[ ! -b "${DEVICE}" ]]; then
        echo "[ERROR] ${DEVICE} not found"
        return
    fi

    echo
    echo "================================================"
    echo "Testing ${DEVICE} (bs=${BS})"
    echo "================================================"

    #
    # DD TEST
    #
    DD_OUT=$(dd if="${DEVICE}" \
                of=/dev/null \
                bs="${BS}" \
                count=10240 \
                iflag=direct \
                status=progress 2>&1)

    DD_LINE=$(echo "${DD_OUT}" | tail -1)

    DD_SPEED=$(echo "${DD_LINE}" | \
        grep -oP '[0-9.]+ (?=GB/s|MB/s)' | tail -1)

    DD_UNIT=$(echo "${DD_LINE}" | \
        grep -oP '(GB/s|MB/s)' | tail -1)

    if [[ "${DD_UNIT}" == "GB/s" ]]; then
        DD_MBPS=$(awk "BEGIN {printf \"%.2f\", ${DD_SPEED} * 1024}")
    else
        DD_MBPS="${DD_SPEED}"
    fi

    #
    # FIO TEST
    #
    FIO_OUT=$(fio \
        --name="${DEV}" \
        --filename="${DEVICE}" \
        --rw=read \
        --direct=1 \
        --ioengine=libaio \
        --bs="${BS}" \
        --size=10G \
        --output-format=json)

    FIO_BW_BYTES=$(echo "${FIO_OUT}" | jq -r '.jobs[0].read.bw_bytes')

    FIO_MBPS=$(awk "BEGIN {printf \"%.2f\", ${FIO_BW_BYTES}/1024/1024}")

    #
    # Difference
    #
    DIFF=$(awk "BEGIN {
        if (${FIO_MBPS} > 0)
            printf \"%.2f\", ((${DD_MBPS}-${FIO_MBPS})/${FIO_MBPS})*100
        else
            print 0
    }")

    printf "%-12s %-6s DD=%10.2f MB/s  FIO=%10.2f MB/s  DIFF=%8.2f%%\n" \
        "${DEV}" "${BS}" "${DD_MBPS}" "${FIO_MBPS}" "${DIFF}"

    echo "${DEV},${BS},${DD_MBPS},${FIO_MBPS},${DIFF}" \
        >> "${RESULT_CSV}"
}

#
# Parse inputs
#

if [[ $# -eq 0 ]]; then
    echo "Usage:"
    echo "  $0 nvme.fio"
    echo "  $0 nvme0n1 nvme1n1"
    echo "  $0 nvme0n1:1M nvme1n1:2M"
    exit 1
fi

#
# Single file mode
#
if [[ $# -eq 1 && -f "$1" ]]; then

    while read -r DEV BS_FIELD; do

        [[ -z "$DEV" ]] && continue
        [[ "$DEV" =~ ^# ]] && continue

        BS="${BS_FIELD#bs=}"
        [[ -z "$BS" ]] && BS="${DEFAULT_BS}"

        run_test "$DEV" "$BS"

    done < "$1"

else

    #
    # Direct device mode
    #
    for ITEM in "$@"; do

        if [[ "$ITEM" == *":"* ]]; then
            DEV="${ITEM%%:*}"
            BS="${ITEM##*:}"
        else
            DEV="$ITEM"
            BS="${DEFAULT_BS}"
        fi

        run_test "$DEV" "$BS"
    done

fi

echo
echo "Results saved to ${RESULT_CSV}"