#!/usr/bin/env python3
"""Train a network to copy the recorded moves of the built-in AI.

  imitate.py out/imitation out/recordings --positions 400000       continues where it stopped
  train.py out/imitation --evaluate 200 --scenarios ...            how often the copy wins

One game in 20 is kept apart to measure how well the network predicts moves it was not trained on.
"""
import argparse
import json
import math
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from train import DISCOUNT
from wesnoth_rl.network import Network, collate, load, save
from wesnoth_rl.recording import encoded_examples, outcome


def find_games(directory):
    """{scenario directory: {"won": [...], "lost": [...], "test": [...]}}"""
    paths = sorted(directory.glob("*/*.jsonl.gz"))
    with ProcessPoolExecutor() as pool:
        ends = list(pool.map(outcome, paths, chunksize=50))
    games = defaultdict(lambda: {"won": [], "lost": [], "test": []})
    for path, end in zip(paths, ends):
        won = end["result"] == "victory"
        if int(path.name.split(".")[0]) % 20 == 0:
            games[path.parent.name]["test"].append((path, won))
        else:
            games[path.parent.name]["won" if won else "lost"].append((path, won))
    return dict(sorted(games.items()))


def positions(path, won, weight=1.0):
    """(position, right actions, kind, how the game ended, discounted to this moment, weight for learning the value)"""
    found = list(encoded_examples(path))
    return [(*e, (1 if won else -1) * DISCOUNT ** (len(found) - 1 - i), weight) for i, e in enumerate(found) if e[1]]


class Batches(torch.utils.data.IterableDataset):
    """Batches from one scenario at a time, so that maps have one size. All scenarios come equally often.
    Won games are picked more often than lost ones, because their moves are more worth copying. The weights undo this
    for the value, which would otherwise expect too many wins."""

    def __init__(self, games, size, seed, prefer_won):
        self.games, self.size, self.seed, self.prefer_won = games, size, seed, prefer_won

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = random.Random(f"{self.seed}/{info.id if info else 0}")
        waiting = {scenario: [] for scenario in self.games}
        while True:
            for scenario in rng.sample(list(self.games), len(self.games)):
                pools, buffer = self.games[scenario], waiting[scenario]
                while len(buffer) < 6 * self.size:  # mixes positions of several games
                    weight, pool = 1.0, "won" if pools["won"] else "lost"
                    if pools["won"] and pools["lost"]:
                        pool = "won" if rng.random() < self.prefer_won else "lost"
                        share = len(pools[pool]) / (len(pools["won"]) + len(pools["lost"]))
                        weight = share / (self.prefer_won if pool == "won" else 1 - self.prefer_won)
                    buffer += positions(*rng.choice(pools[pool]), weight)
                rng.shuffle(buffer)
                yield pack(buffer[:self.size])
                del buffer[:self.size]


def pack(examples):
    batch = collate([e[0] for e in examples])
    count, right, owner = 0, [], []
    for i, (position, numbers, *_) in enumerate(examples):
        right += [count + n for n in numbers]
        owner += [i] * len(numbers)
        count += len(position.kinds)
    batch["right"], batch["right_owner"] = torch.tensor(right), torch.tensor(owner)
    batch["ends"] = torch.tensor([e[3] for e in examples], dtype=torch.float32)
    batch["value_weights"] = torch.tensor([e[4] for e in examples], dtype=torch.float32)
    batch["names"] = [e[2] for e in examples]
    return batch


def losses(network, batch):
    """For each position: how surprising the right action was (any weapon counts if the recording names none), and the
    error of the value; also whether the network's favourite action was right."""
    logp, value = network(batch)
    n = len(value)
    p = torch.zeros(n).index_add(0, batch["right_owner"], logp[batch["right"]].exp())
    best = torch.full((n,), -torch.inf).scatter_reduce(0, batch["owner"], logp.detach(), "amax")
    best_right = torch.full((n,), -torch.inf).scatter_reduce(0, batch["right_owner"], logp.detach()[batch["right"]], "amax")
    return -torch.log(p + 1e-9), batch["value_weights"] * (value - batch["ends"]) ** 2, best_right >= best


@torch.no_grad()
def test(network, batches):
    network.eval()
    out = {}
    for scenario, parts in batches.items():
        surprise, value, hits = [], [], defaultdict(list)
        for batch in parts:
            s, v, right = losses(network, batch)
            surprise += s.tolist()
            value += v.tolist()
            for name, r in zip(batch["names"], right.tolist()):
                hits[name].append(r)
        everything = [r for rs in hits.values() for r in rs]
        out[scenario] = {"surprise": round(sum(surprise) / len(surprise), 3), "value": round(sum(value) / len(value), 3),
                         "right": round(sum(everything) / len(everything), 3),
                         **{k: round(sum(rs) / len(rs), 2) for k, rs in sorted(hits.items())}}
    network.train()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path)
    parser.add_argument("recordings", type=Path)
    parser.add_argument("--positions", type=int, default=400_000, help="stop after learning from this many in total")
    parser.add_argument("--start", type=Path, help="begin with this network. Also give recordings of its own games in the "
                        "scenarios it should not forget")
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--rate", type=float, default=1e-3, help="highest learning rate")
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--prefer-won", type=float, default=0.75, help="share of won games, where there are any")
    parser.add_argument("--loaders", type=int, default=1, help="processes that prepare batches")
    parser.add_argument("--test-every", type=int, default=50_000)
    args = parser.parse_args()

    args.directory.mkdir(parents=True, exist_ok=True)
    latest, games = args.directory / "latest.pt", find_games(args.recordings)
    for scenario, pools in games.items():
        print(scenario, {k: len(v) for k, v in pools.items()}, flush=True)
    done, data = 0, None
    if latest.exists():
        network, data = load(latest)
        done = data["positions"]
    else:
        network = load(args.start)[0] if args.start else Network(args.channels, args.blocks)
    network.half_precision = True
    optimizer = torch.optim.AdamW(network.parameters(), lr=args.rate, weight_decay=1e-4)
    if data and "optimizer" in data:
        optimizer.load_state_dict(data["optimizer"])

    rng, tests = random.Random(0), {}
    for scenario, pools in games.items():
        found = [p for game in pools["test"][:12] for p in positions(*game)]
        found = rng.sample(found, min(len(found), 512))
        tests[scenario] = [pack(found[i:i + 128]) for i in range(0, len(found), 128)]

    loader = iter(torch.utils.data.DataLoader(Batches(games, args.batch, done, args.prefer_won), batch_size=None,
                                              num_workers=args.loaders, prefetch_factor=4))
    totals, counted, started = Counter(), 0, time.monotonic()
    while done < args.positions:
        # Warm up briefly, then lower the rate smoothly to a twentieth.
        part = done / args.positions
        rate = args.rate * min(1, (done + args.batch) / 10_000) * (0.05 + 0.95 * (1 + math.cos(math.pi * part)) / 2)
        for group in optimizer.param_groups:
            group["lr"] = rate
        surprise, value, right = losses(network, next(loader))
        optimizer.zero_grad()
        (surprise.mean() + 0.5 * value.mean()).backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
        optimizer.step()
        before, done = done, done + len(value)
        totals.update(surprise=surprise.sum().item(), value=value.sum().item(), right=right.sum().item())
        counted += len(value)
        if done // args.test_every != before // args.test_every or done >= args.positions:
            row = {"positions": done, **{k: round(v / counted, 3) for k, v in totals.items()},
                   "per_second": round(counted / (time.monotonic() - started)), "test": test(network, tests)}
            save(latest, network, optimizer=optimizer.state_dict(), positions=done, round=0, decisions=0)
            with open(args.directory / "log.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
            totals, counted, started = Counter(), 0, time.monotonic()


if __name__ == "__main__":
    main()
