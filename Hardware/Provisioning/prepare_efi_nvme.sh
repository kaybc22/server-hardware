#!/bin/bash

set -e

DEV="/dev/nvme4n1"
PART="${DEV}p1"
MNT="/mnt/efi_nvme"
SRC_FILE="vrm"

echo "[INFO] Wiping existing partition signatures on ${DEV}..."
sudo wipefs -a "${DEV}"

echo "[INFO] Creating GPT partition table..."
sudo parted "${DEV}" --script mklabel gpt

echo "[INFO] Creating FAT32 partition..."
sudo parted "${DEV}" --script mkpart primary fat32 1MiB 100%

echo "[INFO] Formatting ${PART} as FAT32..."
sudo mkfs.vfat -F 32 -n EFI_TOOLS "${PART}"

echo "[INFO] Mounting ${PART}..."
sudo mkdir -p "${MNT}"
sudo mount "${PART}" "${MNT}"

echo "[INFO] Creating VRM directory..."
sudo mkdir -p "${MNT}/VRM"

echo "[INFO] Copying EFI file..."
sudo cp -rf "${SRC_FILE}" "${MNT}/VRM/"

echo "[INFO] Syncing data to disk..."
sync

echo "[INFO] Unmounting ${PART}..."
sudo umount "${MNT}"

echo "[INFO] Completed."
echo "[INFO] In UEFI Shell, run:"
echo "  map -r"
echo "  fs0:   (or fs1:, fs2:, etc.)"
echo "  cd VRM"
echo "  ${SRC_FILE}"
