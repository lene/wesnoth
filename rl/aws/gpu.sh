#!/bin/bash
# Like machine.sh, but for machines with an Nvidia graphics card: installs its driver and runs gpu_speed.py.
shutdown -h +@MINUTES@   # hard limit: the machine is terminated when it shuts down
exec > /var/log/wesnoth-rl.log 2>&1
say() { echo "WRL $*" > /dev/console; }
fail() { say "FAILED at: $1"; tail -c 1500 /var/log/wesnoth-rl.log | base64 -w 120 | sed 's/^/WRL LOG /' > /dev/console; sleep 240; shutdown -h now; }
export DEBIAN_FRONTEND=noninteractive HOME=/root
say "start $(uname -m) $(nproc) $(uname -r)"
apt-get update && apt-get install -y git python3-venv ubuntu-drivers-common || fail packages
git clone --depth 1 --branch @BRANCH@ https://github.com/lene/wesnoth /opt/wesnoth || fail clone
driver=580-server-open
say "driver $driver"
apt-get install -y "linux-modules-nvidia-$driver-$(uname -r)" "nvidia-headless-no-dkms-$driver" "nvidia-utils-${driver%-open}" \
    || apt-get install -y "linux-headers-$(uname -r)" "nvidia-headless-$driver" "nvidia-utils-${driver%-open}" || fail driver
# The free driver that comes with the kernel has taken the card already.
for card in /sys/bus/pci/drivers/nouveau/0000:*; do [ -e "$card" ] && basename "$card" > /sys/bus/pci/drivers/nouveau/unbind; done
modprobe -r nouveau
modprobe nvidia && modprobe nvidia-uvm; nvidia-smi || { lspci | grep -i nvidia; dmesg | grep -i -A3 nvrm | tail -20; fail nvidia-smi; }
say "$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
python3 -m venv /opt/venv && /opt/venv/bin/pip install -q --no-cache-dir numpy torch || fail pytorch
say "measuring"
cd /opt/wesnoth/rl && /opt/venv/bin/python gpu_speed.py @ARGUMENTS@ --out /tmp/result.json || fail gpu_speed
say "done"
gzip -c /tmp/result.json | base64 -w 120 | sed 's/^/WRL RESULT /' > /dev/console
say "END"
sleep 300                # leaves time to read the console
shutdown -h now
