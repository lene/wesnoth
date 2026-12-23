#!/bin/bash
# Runs on the AWS machine at first boot (EC2 user data, filled in by aws/run.py).
# Results go to the serial console, because that can be read with EC2 permissions alone.
shutdown -h +@MINUTES@   # hard limit: the machine is terminated when it shuts down
exec > /var/log/wesnoth-rl.log 2>&1
say() { echo "WRL $*" > /dev/console; }
fail() { say "FAILED at: $1"; tail -c 1500 /var/log/wesnoth-rl.log | base64 -w 120 | sed 's/^/WRL LOG /' > /dev/console; sleep 600; shutdown -h now; }
export DEBIAN_FRONTEND=noninteractive HOME=/root
say "start $(uname -m) $(nproc)"
apt-get update && apt-get install -y git cmake ninja-build g++ gettext libboost-all-dev libsdl2-dev libsdl2-image-dev \
    libsdl2-mixer-dev libvorbis-dev libpango1.0-dev libcairo2-dev libfontconfig1-dev \
    libcurl4-openssl-dev libssl-dev libreadline-dev python3-venv || fail packages
git clone --depth 1 --branch @BRANCH@ https://github.com/lene/wesnoth /opt/wesnoth && cd /opt/wesnoth \
    && git submodule update --init --depth 1 src/modules/lua || fail clone
python3 -m venv /opt/venv && /opt/venv/bin/pip install -q numpy || fail python
/opt/venv/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu || fail pytorch
say "building"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DENABLE_SERVER=OFF -DENABLE_CAMPAIGN_SERVER=OFF \
    -DENABLE_TESTS=OFF -DENABLE_NLS=OFF && ninja -C build || fail build
say "measuring"
cd rl && /opt/venv/bin/python benchmark.py @ARGUMENTS@ --out /tmp/result.json || fail benchmark
say "done"
gzip -c /tmp/result.json | base64 -w 120 | sed 's/^/WRL RESULT /' > /dev/console
say "END"
sleep 900                # leaves time to read the console
shutdown -h now
