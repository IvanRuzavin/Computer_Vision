#!/bin/bash
# Makes Jetson flashing over USB work from WSL2 (only needed for flashing, Phase 0).
#
# Problem: during l4t_initrd_flash the Jetson boots a helper system that talks to the host
# through a USB network of type RNDIS. The WSL2 kernel ships WITHOUT the RNDIS host driver
# (CONFIG_USB_NET_RNDIS_HOST is not set), and its cdc_ether.ko was built with the RNDIS
# check compiled out. Result: "Waiting for target to boot-up..." -> Timeout.
#
# Fix: build cdc_ether.ko + rndis_host.ko from Microsoft's WSL2 kernel source (same version as
# the running kernel) with RNDIS enabled, and load them. Lasts until WSL restarts.
# The kernel uses MODVERSIONS, so a Module.symvers is synthesized from the symbol versions
# stored in the installed modules (minus the symbols our two modules export themselves).
#
# Run inside WSL Ubuntu:  sudo bash setup/wsl_build_rndis.sh
# Tested with WSL kernel 6.18.40.1-microsoft-standard-WSL2.
set -e
export DEBIAN_FRONTEND=noninteractive
KVER=$(uname -r)                       # e.g. 6.18.40.1-microsoft-standard-WSL2
TAG="linux-msft-wsl-${KVER%%-*}"       # e.g. linux-msft-wsl-6.18.40.1
W=/root/wslk

step() { echo "=== [$(date +%T)] $*"; }

step "installing build tools"
apt-get update -qq
apt-get install -y -qq build-essential gcc-12 flex bison libelf-dev libssl-dev bc dwarves cpio kmod python3 git >/dev/null

mkdir -p $W && cd $W
if [ ! -d src ]; then
  step "downloading WSL kernel source ($TAG)"
  git clone -q --depth 1 --branch "$TAG" https://github.com/microsoft/WSL2-Linux-Kernel.git src
fi
cd src

step "configuring (running kernel's config + RNDIS host driver)"
zcat /proc/config.gz > .config
scripts/config --module CONFIG_USB_NET_RNDIS_HOST
make -s CC=gcc-12 olddefconfig
make -s CC=gcc-12 -j"$(nproc)" modules_prepare

mkdir -p $W/usbnet2
cp drivers/net/usb/cdc_ether.c drivers/net/usb/rndis_host.c $W/usbnet2/
printf 'obj-m := cdc_ether.o rndis_host.o\n' > $W/usbnet2/Makefile
grep -ohP 'EXPORT_SYMBOL(_GPL)?\(\K[A-Za-z0-9_]+' $W/usbnet2/*.c | sort -u > $W/usbnet2/own_exports.txt

step "collecting symbol versions from installed modules"
find /lib/modules/$KVER -name '*.ko*' | while read k; do modprobe --dump-modversions "$k" 2>/dev/null; done \
  | awk '{print $1"\t"$2}' | sort -u -k2,2 \
  | awk -F'\t' 'NR==FNR{own[$1]=1; next} !($2 in own){printf "%s\t%s\tvmlinux\tEXPORT_SYMBOL\t\n",$1,$2}' \
      $W/usbnet2/own_exports.txt - > Module.symvers

step "building cdc_ether.ko + rndis_host.ko"
make CC=gcc-12 -C $W/src M=$W/usbnet2 KBUILD_MODPOST_WARN=1 modules 2>&1 | grep -E "WARNING|ERROR|LD \[M\]" || true

step "loading"
rmmod rndis_host 2>/dev/null || true
rmmod cdc_ncm 2>/dev/null || true
rmmod cdc_ether 2>/dev/null || true
modprobe usbnet
insmod $W/usbnet2/cdc_ether.ko && echo "cdc_ether (with RNDIS) LOADED OK"
insmod $W/usbnet2/rndis_host.ko && echo "rndis_host LOADED OK"
lsmod | grep -E "rndis|cdc_ether|usbnet"
step "done"
