"""How train.py on one computer gets its games from player.py on another: through a directory, or a bucket on AWS.

The learner writes jobs/N (which games to play in round N, the network that plays them and the starts it needs), the player
answers with games/N/A-B-C, the finished games with these numbers. Nobody has to delete anything: the learner replaces what
it has read with empty files. plan.json and plan-starts.tar change the scenarios while the training goes on, see
Elsewhere.new_plan. Only use a directory or bucket that nobody else can write to, because pickle is not safe."""
import io
import json
import lzma
import os
import pickle
import tarfile
import time
import zlib
from pathlib import Path

import numpy as np


class Folder:
    def __init__(self, path):
        self.path = Path(path)

    def read(self, key):
        try:
            return (self.path / key).read_bytes()
        except FileNotFoundError:
            return None

    def write(self, key, data):
        path = self.path / key
        path.parent.mkdir(parents=True, exist_ok=True)
        new = path.with_name(f".{path.name}.new")
        new.write_bytes(data)
        os.replace(new, path)

    def names(self, prefix):
        """The names after this prefix, which ends with a slash."""
        folder = self.path / prefix
        return sorted(p.name for p in folder.iterdir() if p.name[0] != ".") if folder.is_dir() else []


class Bucket:
    def __init__(self, bucket, prefix, client=None):
        import boto3
        from botocore.config import Config
        self.s3 = client or boto3.client("s3", config=Config(retries={"mode": "adaptive", "max_attempts": 10}))
        self.bucket, self.prefix = bucket, prefix.strip("/") + "/"

    def read(self, key):
        try:
            return self.s3.get_object(Bucket=self.bucket, Key=self.prefix + key)["Body"].read()
        except self.s3.exceptions.NoSuchKey:
            return None

    def write(self, key, data):
        self.s3.put_object(Bucket=self.bucket, Key=self.prefix + key, Body=data)

    def names(self, prefix):
        whole = self.prefix + prefix
        pages = self.s3.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=whole)
        return sorted(o["Key"][len(whole):] for page in pages for o in page.get("Contents", []))


def open_store(place):
    """s3://bucket/some/name or a directory"""
    if str(place).startswith("s3://"):
        return Bucket(*str(place)[5:].split("/", 1))
    return Folder(place)


def pack_game(steps, unpack):
    """The decisions of one game in about an eighth of the memory: only what changed on the map since the last decision."""
    maps, rest, last = zlib.compressobj(6), [], None
    pieces = []
    for packed, *numbers in steps:
        p = unpack(packed)
        now = p.planes.view(np.uint32)
        changed = now if last is None or last.shape != now.shape else now ^ last
        last = now
        pieces.append(maps.compress(changed.tobytes()))
        rest.append((now.shape, p.globals, p.kinds, p.sources, p.targets, p.features, p.groups, numbers))
    return b"".join(pieces) + maps.flush(), lzma.compress(pickle.dumps(rest, 5), preset=1)


def unpack_game(game, pack):
    from wesnoth_rl.encode import Encoded
    maps, rest = io.BytesIO(zlib.decompress(game[0])), pickle.loads(lzma.decompress(game[1]))
    steps, last = [], None
    for shape, general, kinds, sources, targets, features, groups, numbers in rest:
        changed = np.frombuffer(maps.read(4 * int(np.prod(shape))), np.uint32).reshape(shape)
        now = changed if last is None or last.shape != shape else changed ^ last
        last = now
        steps.append((pack(Encoded(now.view(np.float32), general, kinds, sources, targets, features, groups)), *numbers))
    return steps


def round_name(number):
    return f"{number:06}"


def finished_games(store, number):
    """{name: the numbers of the games in it} for one round"""
    return {name: [int(n) for n in name.split("-")] for name in store.names(f"games/{round_name(number)}/")}


def with_side_file(path):
    """A kept start is two files."""
    return Path(path).read_bytes(), Path(f"{path}.json").read_bytes()


def write_start(directory, scenario, name, data, side):
    folder = Path(directory, scenario)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.json").write_bytes(side)
    new = folder / f".{name}.new"
    new.write_bytes(data)
    os.replace(new, folder / name)
    return folder / name


class Elsewhere:
    """The learner's side. Rounds are ordered before they are needed, so that nobody waits: the player plays round N with
    the network from before round N - 1."""

    def __init__(self, store, pool, starts=None, wait=10, give_up=90):
        """`give_up`: after this many minutes without a new game, so that an AWS machine does not wait for days."""
        self.store, self.pool, self.starts, self.wait, self.give_up, self.plan = store, pool, starts, wait, 60 * give_up, None

    def ordered(self, number):
        return round_name(number) in self.store.names("jobs/")

    def finished(self, yes):
        self.store.write("over", b"yes" if yes else b"")

    def new_plan(self):
        """What aws/group.py change has asked for since the last call, or None: {"scenarios": all to train from now on,
        "goals" and "easier": what is in goals/ for them, "levels": {scenario: where its easier starts begin}}. Starts for
        scenarios that have none yet are unpacked."""
        data = self.store.read("plan.json")
        if not data or data == self.plan:
            return None
        self.plan, plan = data, json.loads(data)
        starts = self.store.read("plan-starts.tar") if self.starts else None
        if starts:
            files = {}
            with tarfile.open(fileobj=io.BytesIO(starts)) as tar:
                for member in tar:
                    if member.isfile():
                        *_, campaign, scenario, name = member.name.split("/")
                        files[f"{campaign}/{scenario}", name] = tar.extractfile(member).read()
            empty = {s for s, _ in files if s in plan["scenarios"] and not any(Path(self.starts, s).glob("*.gz"))}
            for (scenario, name), content in files.items():
                if scenario in empty and name.endswith(".gz"):
                    write_start(self.starts, scenario, name, content, files[scenario, f"{name}.json"])
        return plan

    def order(self, number, jobs, network, rules):
        """`jobs` as for train.play, `rules` as for train.use_rules."""
        paths = sorted({job[9] for job in jobs if job[9]})
        self.store.write(f"jobs/{round_name(number)}", pickle.dumps(
            {"jobs": jobs, "rules": rules, "network": Path(network).read_bytes(), "starts": {p: with_side_file(p) for p in paths}}, 5))

    def collect(self, number):
        """Waits for the games of a round. Returns them like train.play_many."""
        count = len(pickle.loads(self.store.read(f"jobs/{round_name(number)}"))["jobs"])
        results, seen, last, told = {}, set(), time.monotonic(), 0
        while len(results) < count:
            new = {name: games for name, games in finished_games(self.store, number).items() if name not in seen}
            for name in new:
                key = f"games/{round_name(number)}/{name}"
                data = self.store.read(key)
                seen.add(name)
                if not data:
                    raise SystemExit(f"{key} has been used before: the training files are older than the games")
                results.update(self._open(data))
            if new:
                last, told = time.monotonic(), 0
            elif len(results) < count:
                idle = time.monotonic() - last
                if idle > self.give_up:
                    raise SystemExit(f"no games for {idle / 60:.0f} minutes")
                if idle > told + 600:
                    print(f"still waiting for {count - len(results)} games of round {number}", flush=True)
                    told = idle
                time.sleep(self.wait)
        return [results[i] for i in range(count)]

    def _open(self, data):
        part = pickle.loads(data)
        for scenario, name, *files in part["starts"]:
            if self.starts:
                write_start(self.starts, scenario, name, *files)
        games = part["games"]
        return {i: (row, steps) for (i, row, _), steps in zip(games, self.pool.map(open_game, [g for _, _, g in games]))}

    def forget(self, number):
        """Empties the files of a round, once what was learned from it is safe."""
        if number < 1 or not self.store.read(f"jobs/{round_name(number)}"):
            return
        self.store.write(f"jobs/{round_name(number)}", b"")
        for name in finished_games(self.store, number):
            self.store.write(f"games/{round_name(number)}/{name}", b"")


def open_game(game):
    import train
    return unpack_game(game, train.pack) if game else []
