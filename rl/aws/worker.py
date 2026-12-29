#!/usr/bin/env python3
"""Runs on the training machine: continues the training named in run.json and copies its progress to the bucket, or plays the
games for another computer that learns ("program": "player.py" in run.json). A machine with a graphics card reads
learner.json instead, and learns from the games of the other group.

The Auto Scaling group replaces the machine whenever it disappears, so this program has to stop the group itself:
when training is finished, after MAX_ATTEMPTS starts in a row without a finished round, or if no end date is set.
"""
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

BUCKET, GROUP = os.environ["BUCKET"], os.environ["GROUP"]
RUN = os.environ.get("RUN", "run.json")  # which file in the bucket says what this machine does
PLAYERS = os.environ.get("PLAYERS")  # on a machine that only learns: the group whose machine plays for it
MAX_ATTEMPTS = 3
REPOSITORY = Path(__file__).resolve().parent.parent.parent
LOG = Path(os.environ.get("WORKER_LOG", "/var/log/wesnoth-ai.log"))
PACKAGES = """cmake ninja-build g++ gettext libboost-all-dev libsdl2-dev libsdl2-image-dev libsdl2-mixer-dev
    libvorbis-dev libpango1.0-dev libcairo2-dev libfontconfig1-dev libcurl4-openssl-dev libssl-dev libreadline-dev"""


def say(*words):
    print(datetime.now(timezone.utc).strftime("%F %T"), *words, flush=True)


class Bucket:
    def __init__(self):
        self.s3 = boto3.client("s3")

    def read(self, key):
        try:
            return self.s3.get_object(Bucket=BUCKET, Key=key)["Body"].read()
        except ClientError as error:
            if error.response["Error"]["Code"] in ("NoSuchKey", "404"):
                return None
            raise

    def write(self, key, data):
        self.s3.put_object(Bucket=BUCKET, Key=key, Body=data)


def stop_group(reason):
    """Tells the group to run no machine. It then terminates this one."""
    say("stopping the group:", reason)
    while True:
        try:
            boto3.client("autoscaling").set_desired_capacity(AutoScalingGroupName=GROUP, DesiredCapacity=0)
            return
        except ClientError as error:
            say("cannot stop the group, trying again:", error)
            time.sleep(60)


def wake_players(bucket, name):
    """The machine that plays stops when nobody learns, for example while AWS had no graphics card for us."""
    players = json.loads(bucket.read("run.json"))
    if players["name"] == name and players.get("program") == "player.py" and has_end_date(PLAYERS):
        boto3.client("autoscaling").set_desired_capacity(AutoScalingGroupName=PLAYERS, DesiredCapacity=1)


def has_end_date(group=GROUP):
    found = boto3.client("autoscaling").describe_scheduled_actions(AutoScalingGroupName=group)
    return any(a.get("DesiredCapacity") == 0 and a["StartTime"] > datetime.now(timezone.utc)
               for a in found["ScheduledUpdateGroupActions"])


def tag_spot_request():
    """The launch template cannot safely tag the spot request, so the machine does it."""
    base = "http://169.254.169.254/latest/"
    token = urllib.request.urlopen(urllib.request.Request(
        base + "api/token", method="PUT", headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"}), timeout=5).read().decode()
    me = urllib.request.urlopen(urllib.request.Request(
        base + "meta-data/instance-id", headers={"X-aws-ec2-metadata-token": token}), timeout=5).read().decode()
    ec2 = boto3.client("ec2")
    request = ec2.describe_instances(InstanceIds=[me])["Reservations"][0]["Instances"][0]["SpotInstanceRequestId"]
    ec2.create_tags(Resources=[request], Tags=[{"Key": "wesnoth", "Value": "1"}, {"Key": "project", "Value": "wesnoth-ai"}])


def prepare(bucket):
    """Installs what the game needs and gets a finished build from the bucket, or makes one and stores it there."""
    def run(command):
        subprocess.run(command, shell=True, check=True, cwd=REPOSITORY)

    if PLAYERS:
        run("rl/aws/gpu-driver.sh")
        run(f"{sys.executable} -m pip install -q numpy torch")
        return
    run("apt-get install -y " + " ".join(PACKAGES.split()))
    run(f"{sys.executable} -m pip install -q numpy")
    run(f"{sys.executable} -m pip install -q torch --index-url https://download.pytorch.org/whl/cpu")
    source = subprocess.run("git rev-parse HEAD:src HEAD:CMakeLists.txt | sha256sum | cut -c1-16; uname -m", shell=True,
                            check=True, cwd=REPOSITORY, capture_output=True, text=True).stdout.split()
    key = f"builds/wesnoth-{'-'.join(source)}.gz"
    target = REPOSITORY / "build" / "wesnoth"
    target.parent.mkdir(exist_ok=True)
    packed = bucket.read(key)
    if packed:
        say("using the finished build", key)
        Path("/tmp/wesnoth.gz").write_bytes(packed)
        run("gunzip -c /tmp/wesnoth.gz > build/wesnoth && chmod +x build/wesnoth")
    else:
        say("building the game")
        run("git submodule update --init --depth 1 src/modules/lua")
        run("cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DENABLE_SERVER=OFF -DENABLE_CAMPAIGN_SERVER=OFF "
            "-DENABLE_TESTS=OFF -DENABLE_NLS=OFF && ninja -C build && strip build/wesnoth")
        run("gzip -c build/wesnoth > /tmp/wesnoth.gz")
        bucket.write(key, Path("/tmp/wesnoth.gz").read_bytes())


def pack_starts(directory, target):
    """Training goes on meanwhile, so files can vanish. New ones only get their name when they are complete."""
    with tarfile.open(target, "w") as tar:  # they are compressed already
        for path in sorted(directory.rglob("*.gz")):
            try:
                for file in (Path(f"{path}.json"), path):
                    tar.add(file, file.relative_to(directory.parent))
            except FileNotFoundError:
                pass


class Progress:
    """Copies the files of a training directory to the bucket whenever they change, and the starts of later scenarios
    whenever there is a new network. Those have to be in "starts" in that directory (train.py out/x --starts out/x/starts)."""

    def __init__(self, bucket, name, directory):
        self.bucket, self.prefix, self.directory, self.seen = bucket, f"runs/{name}/", directory, {}

    def load(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        for name in ("latest.pt", "log.jsonl"):
            data = self.bucket.read(self.prefix + name)
            if data:
                (self.directory / name).write_bytes(data)
                self.seen[name] = (self.directory / name).stat().st_mtime_ns
        starts = self.bucket.read(self.prefix + "starts.tar")
        if starts:
            shutil.rmtree(self.directory / "starts", ignore_errors=True)
            with tarfile.open(fileobj=io.BytesIO(starts)) as tar:
                tar.extractall(self.directory, filter="data")
        say("continuing saved progress" if "latest.pt" in self.seen else "nothing saved yet, starting from the beginning")

    def save(self):
        """Returns whether there is a newly saved network."""
        new = False
        for path in [*self.directory.glob("*.pt"), self.directory / "log.jsonl"]:
            if not path.exists():
                continue
            changed = path.stat().st_mtime_ns
            if self.seen.get(path.name) != changed:
                self.bucket.write(self.prefix + path.name, path.read_bytes())
                self.seen[path.name] = changed
                new |= path.name == "latest.pt"
        if new and (self.directory / "starts").exists():
            packed = self.directory / "starts.tar"
            pack_starts(self.directory / "starts", packed)
            self.bucket.write(self.prefix + packed.name, packed.read_bytes())
        return new


def copy_log(bucket, name, whose=""):
    if LOG.exists():
        bucket.write(f"runs/{name}/machine{whose}.log", LOG.read_bytes()[-200_000:])


def train(bucket, run, wait=10):
    """Returns why training ended: "finished", or None after a crash."""
    name = run["name"]
    if run.get("program") == "player.py":  # another computer learns; this one plays for it and keeps nothing itself
        process = subprocess.Popen([sys.executable, "player.py", f"s3://{BUCKET}/runs/{name}", *run["arguments"]], cwd=REPOSITORY / "rl")
        while (ended := process.poll()) is None:
            copy_log(bucket, name, "-player")
            time.sleep(6 * wait)
        copy_log(bucket, name, "-player")
        say(f"player.py ended with code {ended}")
        return "finished" if ended == 0 else None
    directory = REPOSITORY / "rl" / "out" / name
    progress = Progress(bucket, name, directory)
    progress.load()
    process = subprocess.Popen([sys.executable, "train.py", str(directory), *run["arguments"]], cwd=REPOSITORY / "rl")
    rounds, logged = 0, 0
    while True:
        ended = process.poll()
        if progress.save():
            rounds += 1
            # The first save of a fresh run is the untrained network, which is no progress yet.
            if (directory / "log.jsonl").exists():
                bucket.write(f"runs/{name}/attempts", b"0")
        if time.monotonic() - logged > 60 or ended is not None:
            copy_log(bucket, name)
            logged = time.monotonic()
        if ended is not None:
            say(f"train.py ended with code {ended} after {rounds} saves")
            return "finished" if ended == 0 else None
        time.sleep(wait)


def main(prepare=prepare, wait=10):
    bucket = Bucket()
    run = json.loads(bucket.read(RUN))
    whose = "-player" if run.get("program") == "player.py" else ""  # both machines of a run use the same directory
    attempts_key = f"runs/{run['name']}/attempts{whose}"
    try:
        tag_spot_request()
    except Exception as error:  # not worth stopping for
        say("could not tag the spot request:", error)
    prepared = False
    while True:
        if not has_end_date():
            return stop_group("no end date is set")
        attempts = int(bucket.read(attempts_key) or 0)
        if attempts >= MAX_ATTEMPTS:
            return stop_group(f"{attempts} starts in a row without a finished round")
        bucket.write(attempts_key, str(attempts + 1).encode())
        say("attempt", attempts + 1)
        try:
            if not prepared:
                prepare(bucket)
                prepared = True
            if PLAYERS:
                wake_players(bucket, run["name"])
            if train(bucket, run, wait):
                bucket.write(f"runs/{run['name']}/finished{whose}", b"")
                return stop_group("training is finished")
        except (subprocess.CalledProcessError, OSError, ClientError) as error:
            say("failed:", error)
        time.sleep(wait)


if __name__ == "__main__":
    main()
