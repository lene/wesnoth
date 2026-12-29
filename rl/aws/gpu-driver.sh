#!/bin/bash
# Installs the driver for an Nvidia graphics card on Ubuntu 24.04, without a restart. Needs apt-get update first.
set -e
export DEBIAN_FRONTEND=noninteractive
driver=580-server-open
apt-get install -y "linux-modules-nvidia-$driver-$(uname -r)" "nvidia-headless-no-dkms-$driver" "nvidia-utils-${driver%-open}" \
    || apt-get install -y "linux-headers-$(uname -r)" "nvidia-headless-$driver" "nvidia-utils-${driver%-open}"
# The free driver that comes with the kernel has taken the card already.
for card in /sys/bus/pci/drivers/nouveau/0000:*; do
    if [ -e "$card" ]; then basename "$card" > /sys/bus/pci/drivers/nouveau/unbind; fi
done
modprobe -r nouveau || true
modprobe nvidia
modprobe nvidia-uvm
nvidia-smi
