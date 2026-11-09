#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# Enhanced NVIDIA + DOCA + Docker + Utilities Setup Script
# - Interactive version selection for DOCA, Ubuntu OS, and CUDA
# - Robust repo construction and consistent dependency versions
# - Better error handling, validation, and post-install notes
# =============================================================================

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

log_info()  { echo -e "${CYAN}[INFO]${NC} $*"; }
log_warn()  { echo -e "${YELLOW}[WARN]${NC} $*"; }
log_ok()    { echo -e "${GREEN}[OK]${NC} $*"; }
log_error() { echo -e "${RED}[ERROR]${NC} $*" >&2; }

# -----------------------------------------------------------------------------
# Root check
# -----------------------------------------------------------------------------
if [[ $EUID -ne 0 ]]; then
    log_error "This script must be run as root (or with sudo)."
    exit 1
fi

# -----------------------------------------------------------------------------
# Detect OS
# -----------------------------------------------------------------------------
if [[ ! -f /etc/os-release ]]; then
    log_error "/etc/os-release not found. Unsupported system."
    exit 1
fi

. /etc/os-release
UBUNTU_VERSION_ID="${VERSION_ID:-}"
UBUNTU_CODENAME="${UBUNTU_CODENAME:-${VERSION_CODENAME:-}}"
ARCH=$(dpkg --print-architecture)
# Map Debian arch to DOCA path arch
case "$ARCH" in
    amd64)  DOCA_ARCH="x86_64" ;;
    arm64)  DOCA_ARCH="arm64"  ;;
    *)      DOCA_ARCH="$ARCH"  ;;
esac

log_info "Detected OS: ${ID} ${UBUNTU_VERSION_ID} (${UBUNTU_CODENAME}), Arch: ${ARCH} (DOCA path: ${DOCA_ARCH})"

# Supported Ubuntu versions for DOCA path
SUPPORTED_UBUNTU=("24.04" "26.04")

# -----------------------------------------------------------------------------
# User input helpers
# -----------------------------------------------------------------------------
prompt_with_default() {
    local prompt="$1"
    local default="$2"
    local reply
    read -rp "$prompt [$default]: " reply
    echo "${reply:-$default}"
}

prompt_choice() {
    local prompt="$1"
    shift
    local options=("$@")
    local i=1
    # Send menu to stderr so it is not captured by command substitution
    echo "$prompt" >&2
    for opt in "${options[@]}"; do
        echo "  $i) $opt" >&2
        ((i++))
    done
    local choice
    while true; do
        read -rp "Select number [1]: " choice
        choice="${choice:-1}"
        if [[ "$choice" =~ ^[0-9]+$ ]] && (( choice >= 1 && choice <= ${#options[@]} )); then
            # Only the selected value goes to stdout
            echo "${options[$((choice-1))]}"
            return
        fi
        log_warn "Invalid selection. Try again."
    done
}

# -----------------------------------------------------------------------------
# Collect versions from user
# -----------------------------------------------------------------------------
echo
log_info "=== Version Selection ==="

# Ubuntu version for DOCA repo (can override detection)
DETECTED_UBUNTU="${UBUNTU_VERSION_ID}"
if [[ ! " ${SUPPORTED_UBUNTU[*]} " =~ " ${DETECTED_UBUNTU} " ]]; then
    log_warn "Detected Ubuntu ${DETECTED_UBUNTU} may not be fully tested. Supported: ${SUPPORTED_UBUNTU[*]}"
fi

UBUNTU_FOR_DOCA=$(prompt_with_default "Ubuntu version for DOCA repo (e.g. 24.04 or 26.04)" "$DETECTED_UBUNTU")

# DOCA version
DOCA_OPTIONS=("3.5.0" "3.4.0" "3.2.0" "latest")
DOCA_VERSION=$(prompt_choice "Select DOCA version:" "${DOCA_OPTIONS[@]}")
if [[ "$DOCA_VERSION" == "latest" ]]; then
    DOCA_VERSION="latest"
fi

# CUDA major version
CUDA_MAJOR=$(prompt_with_default "CUDA major version (e.g. 13)" "13")

# Optional: minor for more precise toolkit (e.g. 13-1). Leave empty to use major meta-package.
CUDA_MINOR=$(prompt_with_default "CUDA minor version (optional, e.g. 1 for cuda-toolkit-13-1; leave empty for cuda-toolkit-13)" "")

# Confirm
echo
log_info "=== Configuration Summary ==="
echo "  Ubuntu (for DOCA):  ubuntu${UBUNTU_FOR_DOCA}"
echo "  DOCA version:       ${DOCA_VERSION}"
echo "  CUDA major:         ${CUDA_MAJOR}"
echo "  CUDA toolkit pkg:   cuda-toolkit-${CUDA_MAJOR}${CUDA_MINOR:+-${CUDA_MINOR}}"
echo "  DCGM package:       datacenter-gpu-manager-4-cuda${CUDA_MAJOR}"
echo "  Driver package:     nvidia-open"
echo

read -rp "Proceed with this configuration? [y/N]: " CONFIRM
if [[ ! "$CONFIRM" =~ ^[Yy]$ ]]; then
    log_warn "Aborted by user."
    exit 0
fi

# -----------------------------------------------------------------------------
# Build DOCA URL
# -----------------------------------------------------------------------------
# Format: https://linux.mellanox.com/public/repo/doca/<version>/ubuntu<ver>/x86_64/
DOCA_URL="https://linux.mellanox.com/public/repo/doca/${DOCA_VERSION}/ubuntu${UBUNTU_FOR_DOCA}/${DOCA_ARCH}/"

log_info "DOCA repository URL: ${DOCA_URL}"

# -----------------------------------------------------------------------------
# 1. Add Required Repositories
# -----------------------------------------------------------------------------
echo
log_info "[1/6] Adding CUDA repository..."
distribution=$(echo "${ID}${VERSION_ID}" | sed -e 's/\.//g')
wget -q https://developer.download.nvidia.com/compute/cuda/repos/${distribution}/x86_64/cuda-keyring_1.1-1_all.deb
dpkg -i cuda-keyring_1.1-1_all.deb
rm -f cuda-keyring_1.1-1_all.deb

log_info "[2/6] Adding DOCA repository..."
curl -fsSL https://linux.mellanox.com/public/repo/doca/GPG-KEY-Mellanox.pub \
    | gpg --dearmor -o /etc/apt/trusted.gpg.d/GPG-KEY-Mellanox.gpg
echo "deb [signed-by=/etc/apt/trusted.gpg.d/GPG-KEY-Mellanox.gpg] ${DOCA_URL} ./" \
    > /etc/apt/sources.list.d/doca.list

log_info "[3/6] Adding Docker repository..."
apt-get install -y ca-certificates
install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg \
    -o /etc/apt/keyrings/docker.asc
chmod a+r /etc/apt/keyrings/docker.asc
echo "deb [arch=${ARCH} signed-by=/etc/apt/keyrings/docker.asc] \
https://download.docker.com/linux/ubuntu \
${UBUNTU_CODENAME} stable" \
    > /etc/apt/sources.list.d/docker.list

log_info "[4/6] Adding NVIDIA container toolkit repository..."
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    > /etc/apt/sources.list.d/nvidia-container-toolkit.list
# Enable experimental if present
sed -i -e '/experimental/ s/^#//g' /etc/apt/sources.list.d/nvidia-container-toolkit.list || true

log_info "[5/6] Updating apt package lists..."
apt-get update -y

# -----------------------------------------------------------------------------
# 2. Install Packages
# -----------------------------------------------------------------------------
log_info "[6/6] Installing base utilities..."
apt-get install -y \
    fio sysstat nvme-cli sshpass ipmitool dos2unix infiniband-diags libibumad3 \
    make gcc hwloc numactl net-tools mstflint pv powertop nload iftop unzip \
    expect dkms jq nfs-common python3 openmpi-bin cifs-utils nmon \
    policycoreutils-python-utils python3-pip python3-matplotlib \
    linux-headers-$(uname -r) build-essential

log_info "Installing Docker..."
apt-get install -y docker-ce docker-ce-cli containerd.io \
    docker-buildx-plugin docker-compose-plugin

# Build CUDA package name
if [[ -n "${CUDA_MINOR}" ]]; then
    CUDA_TOOLKIT_PKG="cuda-toolkit-${CUDA_MAJOR}-${CUDA_MINOR}"
else
    CUDA_TOOLKIT_PKG="cuda-toolkit-${CUDA_MAJOR}"
fi

log_info "Installing NVIDIA + DOCA + CUDA toolkit..."
# doca-all pulls the consistent DOCA stack for the selected version
apt-get install -y \
    doca-all \
    "${CUDA_TOOLKIT_PKG}" \
    nvlsm \
    nvidia-fabricmanager \
    nvidia-container-toolkit

log_info "Installing NCCL + DCGM (matched to CUDA major)..."
apt-get install -y \
    "datacenter-gpu-manager-4-cuda${CUDA_MAJOR}" \
    libnccl-dev \
    libnccl2

log_info "Installing NVIDIA open driver (nvidia-open)..."
apt-get install -y nvidia-open

# -----------------------------------------------------------------------------
# 3. Environment Setup
# -----------------------------------------------------------------------------
log_info "Configuring environment variables..."

# Prefer the /usr/local/cuda symlink when available; fall back to versioned path
if [[ -L /usr/local/cuda ]] || [[ -d /usr/local/cuda ]]; then
    CUDA_PATH="/usr/local/cuda"
else
    # Fallback guess; user may need to adjust after install
    CUDA_PATH="/usr/local/cuda-${CUDA_MAJOR}"
    log_warn "Using fallback CUDA path: ${CUDA_PATH}. Verify after reboot."
fi

# Append only if not already present
BASHRC="${HOME}/.bashrc"
grep -q "export PATH=.*cuda" "$BASHRC" 2>/dev/null || \
    echo "export PATH=${CUDA_PATH}/bin\${PATH:+:\${PATH}}" >> "$BASHRC"
grep -q "export LD_LIBRARY_PATH=.*cuda" "$BASHRC" 2>/dev/null || \
    echo "export LD_LIBRARY_PATH=${CUDA_PATH}/lib64\${LD_LIBRARY_PATH:+:\${LD_LIBRARY_PATH}}" >> "$BASHRC"

# Load ib_umad at boot
modprobe ib_umad 2>/dev/null || log_warn "modprobe ib_umad failed (may need reboot)"
echo "ib_umad" > /etc/modules-load.d/ib_umad.conf 2>/dev/null || \
    echo "ib_umad" > /etc/modules

# -----------------------------------------------------------------------------
# 4. Enable Services
# -----------------------------------------------------------------------------
log_info "Enabling NVIDIA services..."
systemctl enable nvidia-fabricmanager 2>/dev/null || log_warn "nvidia-fabricmanager unit not found yet (normal before driver load)"
systemctl enable nvidia-dcgm 2>/dev/null || true

log_info "Configuring NVIDIA container runtime for Docker..."
nvidia-ctk runtime configure --runtime=docker || log_warn "nvidia-ctk configure failed; retry after reboot"

# -----------------------------------------------------------------------------
# 5. Summary & Reboot prompt
# -----------------------------------------------------------------------------
echo
log_ok "=== Installation Complete ==="
log_info "Key packages installed:"
echo "  - DOCA:          ${DOCA_VERSION} from ${DOCA_URL}"
echo "  - CUDA toolkit:  ${CUDA_TOOLKIT_PKG}"
echo "  - DCGM:          datacenter-gpu-manager-4-cuda${CUDA_MAJOR}"
echo "  - Driver:        nvidia-open"
echo "  - Container:     nvidia-container-toolkit + Docker"
echo
log_info "Post-reboot verification commands:"
echo "  nvidia-smi"
echo "  nvcc --version"
echo "  dcgmi discovery -l   # if DCGM is running"
echo "  ibstat               # InfiniBand / DOCA networking"
echo "  docker run --rm --gpus all nvidia/cuda:${CUDA_MAJOR}.0-base-ubuntu${UBUNTU_VERSION_ID} nvidia-smi"
echo
log_warn "A reboot is required for the new kernel modules / driver to load."
read -rp "Reboot now? [y/N]: " REBOOT
if [[ "$REBOOT" =~ ^[Yy]$ ]]; then
    log_info "Rebooting in 5 seconds... (Ctrl+C to cancel)"
    sleep 5
    reboot
else
    log_info "Reboot skipped. Please reboot manually when ready."
    log_info "After reboot, run: source ~/.bashrc"
fi
