#!/usr/bin/env python3
"""Train a network with reinforcement learning (PPO, https://arxiv.org/abs/1707.06347).

  train.py out/tiny --scenarios RL_Test/rl_tiny --rounds 100     continues where it stopped if out/tiny exists
  train.py out/tiny --evaluate 200                               win rate of the latest network
  train.py out/new --start out/imitation/latest.pt --progress 0  starts from a network that imitate.py trained
  train.py ... --starts out/starts                               later scenarios begin with the gold and units of earlier
                                                                 wins, and new wins add to these starts

Each round, several processes play whole games with the current network, then the network learns from them.
The directory gets latest.pt (network and optimizer), average.pt with --average, generation-*.pt every few rounds, and log.jsonl.
"""
import argparse
import json
import math
import pickle
import random
import time
import uuid
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from wesnoth_rl import Game, GameError
from wesnoth_rl.game import EASIER, difficulty_of
from wesnoth_rl.encode import Progress
from wesnoth_rl.learned_policy import LearnedPolicy
from wesnoth_rl.prospects import Prospects, by_scenario, carried, reward, success
from wesnoth_rl.network import Network, collate, load, save, save_average

DISCOUNT, TRACE = 0.998, 0.95  # per decision
PURCHASE_TRACE = 0.997  # a purchase pays off late: it is judged mostly by how the game ends
ENOUGH = 8  # games at the current level before it can change, see --easier
_loaded = (None, None)  # each process keeps the network it used last


def start_worker():
    torch.set_num_threads(1)  # the processes share the cores between them


def pack(position):
    """Most numbers in a position are zero, so this takes a small part of the memory."""
    return zlib.compress(pickle.dumps(position, pickle.HIGHEST_PROTOCOL), 1)


def unpack(data):
    return pickle.loads(zlib.decompress(data))


def play(job):
    """Plays one game. Returns its result and, for learning, the decisions with their advantages and returns."""
    global _loaded
    path, version, scenario, seed, best, learn, weight, ease, difficulty, start, starts, leader_out, buy_well, prospects, levels = job
    if _loaded[0] != (path, version):
        _loaded = (path, version), load(path)[0]
    record, progress, potentials, purchases, seconds = [], Progress(), [], [], time.monotonic()
    policy = LearnedPolicy(_loaded[1], seed, best, record=record, leader_out=leader_out, buy_well=buy_well)
    row = {"scenario": scenario, "ease": ease, "leader_out": leader_out, "buy_well": buy_well}
    try:
        with Game(*scenario.split("/"), ease=ease, start=start, difficulty=difficulty) as game:
            row["lower_difficulty"] = below(game.difficulty, difficulty)
            if start:
                row["carried"] = carried(start)
            while (request := game.next_request()) is not None:
                potential = weight * progress(request["state"] if request["t"] == "choice" else request, game)
                action = policy(request, game)
                game.reply(action)
                if len(record) > len(potentials):
                    potentials.append(potential)
                    purchases.append(request["t"] != "choice" and action[0] in ("recruit", "recall"))
                    record[-1] = (pack(record[-1][1]), *record[-1][2:]) if learn else record[-1][1:]
            row.update({k: game.result[k] for k in ("result", "turn", "lost", "killed", "levelups")})
            if starts and row["result"] == "victory" and carries_over(scenario, ease) and game.next_scenario():
                path = starts / game.key / f"{uuid.uuid4().hex}.gz"
                row["gold"] = game.save_start(path)
                if prospects:
                    judged = game.key, carried(path), levels.get(game.key, 0), row["lower_difficulty"]
                    row["worth"], row["ratio"] = prospects.worth(*judged), prospects.ratio(*judged)
    except GameError as error:
        return {**row, "result": "failed", "error": str(error)[:500]}, []
    row.update(decisions=len(record), seconds=round(time.monotonic() - seconds, 2))
    if not learn or not record:
        return row, []
    values = [r[3] for r in record]
    outcome = reward(row.get("ratio")) if row["result"] == "victory" else -1.0
    advantages, returns = credit(values, potentials, outcome, purchases)
    return row, [(*r[:3], a, g, r[4]) for r, a, g in zip(record, advantages, returns)]


def credit(values, potentials, outcome, purchases=()):
    """How much better each decision turned out than expected (generalized advantage estimation), and the target for
    the value estimate. The reward is the outcome at the end, plus the change in progress at each step.
    `purchases` says for each decision whether it bought a unit."""
    n, advantages, running, patient = len(values), np.zeros(len(values), np.float32), 0.0, 0.0
    judged = np.zeros(n, np.float32)
    for t in reversed(range(n)):
        last = t == n - 1
        reward = (outcome if last else DISCOUNT * potentials[t + 1]) - potentials[t]
        surprise = reward + (0 if last else DISCOUNT * values[t + 1]) - values[t]
        running = surprise + (0 if last else DISCOUNT * TRACE * running)
        patient = surprise + (0 if last else DISCOUNT * PURCHASE_TRACE * patient)
        advantages[t], judged[t] = running, patient if len(purchases) and purchases[t] else running
    return judged, advantages + np.array(values, np.float32)


def gradient(job):
    """The gradient of the loss for some decisions, summed over them, and sums for the log."""
    network, weights, half_precision, steps, args = job
    if isinstance(network, dict):  # in another process, only its shape and weights arrive
        network = Network(**network)
        torch.nn.utils.vector_to_parameters(torch.from_numpy(weights), network.parameters())
        network.half_precision = half_precision
    device = next(network.parameters()).device
    network.zero_grad()
    batch = collate([unpack(s[0]) for s in steps], device)
    chosen, before, advantage, target = (
        torch.tensor([s[i] for s in steps], device=device, dtype=torch.int64 if i == 1 else torch.float32)
        for i in range(1, 5))
    logp, value = network(batch)
    counts = torch.bincount(batch["owner"], minlength=len(steps))
    now = logp[torch.cumsum(counts, 0) - counts + chosen]
    ratio = torch.exp(now - before)
    gain = torch.minimum(ratio * advantage, ratio.clamp(1 - args.clip, 1 + args.clip) * advantage).sum()
    error = torch.nn.functional.mse_loss(value, target, reduction="sum")
    entropy = -(logp.exp() * logp).sum()
    lesson = 0
    if args.teach:
        # Where a rule like --buy-well ruled out some purchases: the share they have among all purchases. Only the share,
        # because pushing down their probability itself would push up everything else, such as leaving the keep.
        for first, s in zip((torch.cumsum(counts, 0) - counts).tolist(), steps):
            if s[5]:
                bad, good = (logp[[first + i for i in part]].logsumexp(0) for part in s[5])
                lesson = lesson + torch.logaddexp(bad, good) - good
    (-gain + args.value_weight * error - args.entropy * entropy + args.teach * lesson).backward()
    found = torch.cat([p.grad.flatten() for p in network.parameters()])
    return found.cpu().numpy(), {"value_error": error.item(), "entropy": entropy.item(),
                                 "drift": (before - now).sum().item()}


def learn(network, optimizer, steps, args, pool=None):
    """Several passes over the decisions of this round. Returns averages for the log. With a pool, its processes share
    the work: on processors, that is faster than one process with many threads."""
    advantages = np.array([s[3] for s in steps])
    mean, spread = advantages.mean(), advantages.std() + 1e-6
    steps = [(*s[:3], (s[3] - mean) / spread, *s[4:]) for s in steps]
    totals, seen = Counter(), 0
    parameters = list(network.parameters())
    for _ in range(args.passes):
        random.shuffle(steps)
        for start in range(0, len(steps), args.batch):
            part = steps[start:start + args.batch]
            if pool:
                weights = torch.nn.utils.parameters_to_vector(parameters).detach().numpy()
                size = math.ceil(len(part) / args.workers)
                size = min(size, 32)  # small enough for the processor's cache
                results = list(pool.map(gradient, [(network.config, weights, network.half_precision, part[i:i + size], args)
                                                   for i in range(0, len(part), size)]))
            else:
                results = [gradient((network, None, None, part, args))]
            whole = torch.from_numpy(sum(r[0] for r in results) / len(part)).to(parameters[0].device)
            position = 0
            for p in parameters:
                p.grad = whole[position:position + p.numel()].view_as(p).clone()
                position += p.numel()
            torch.nn.utils.clip_grad_norm_(parameters, 0.5)
            optimizer.step()
            for _, numbers in results:
                totals.update(numbers)
            seen += len(part)
            drift = sum(numbers["drift"] for _, numbers in results) / len(part)
        if drift > 0.05:  # the policy has moved far from the one that played: stop reusing these games
            break
    return {k: round(v / seen, 4) for k, v in totals.items()}


def below(own, wanted):
    """Whether a start comes from a game on a lower difficulty than the one to learn."""
    return own is not None and wanted is not None and own < wanted


def carries_over(scenario, ease):
    """Whether a game can begin with the units of an earlier win, and can hand on its own. Most easier starts change
    where the units are or when the scenario begins, which does not go together; more turns and
    fewer or poorer enemies, or more gold, do."""
    return not ease or EASIER[scenario]["kind"] in ("longer", "poorer", "richer", "fewer", "longer_and_fewer")


def starts(level, games, rng):
    """Where the games of one scenario start this round: half at the current level, some between it and the easiest
    start, so that those are not forgotten, and some at the real start (0), to see how the bot does there."""
    if not level:
        return [0] * games
    return [0 if i % 8 == 0 else level if i % 2 else rng.randint(level, 100) for i in range(games)]


def find_starts(directory, scenarios):
    """{scenario: the starts kept for it, the oldest first}"""
    found = {s: sorted((directory / s).glob("*.gz"), key=lambda p: (p.stat().st_mtime_ns, p.name))
             for s in scenarios} if directory else {}
    return {s: paths for s, paths in found.items() if paths}


def drop_old_starts(directory, scenarios, keep=200):
    """The bot should practise with what it brings along now, not with what it had long ago."""
    for paths in find_starts(directory, scenarios).values():
        for path in paths[:-keep]:
            path.unlink()
            Path(f"{path}.json").unlink(missing_ok=True)


def wins_at(level, rows):
    """For every finished game that began at this level: whether it was won."""
    return [r["result"] == "victory" for r in rows if r["ease"] == level and r["result"] != "failed"]


def next_level(level, rows):
    """Closer to the real start when the bot wins often enough from the current level, back when it hardly ever does."""
    here = wins_at(level, rows)
    if not level or len(here) < ENOUGH:
        return level
    wins = sum(here) / len(here)
    return max(level - 15, 0) if wins >= 0.75 else max(level - 5, 0) if wins >= 0.5 else min(level + 3, 100) if wins <= 0.1 else level


def advance(levels, waiting, rows):
    """The levels for the next round. A scenario with few games at its level in one round collects them over several
    rounds, in `waiting`."""
    after = {}
    for scenario, level in levels.items():
        here = waiting.pop(scenario, []) + [{"ease": r["ease"], "result": r["result"]} for r in rows
                                            if r["scenario"] == scenario and r["ease"] == level and r["result"] != "failed"]
        after[scenario] = next_level(level, here)
        if level and len(here) < ENOUGH:
            waiting[scenario] = here
    return after


def remember(path, rows):
    """Keeps how the games that began with the units of an earlier win went on, to learn what such a start is worth."""
    with open(path, "a") as f:
        for r in rows:
            if "carried" in r and r["result"] != "failed":
                f.write(json.dumps({**{k: r[k] for k in ("scenario", "carried", "ease", "lower_difficulty", "buy_well")},
                                    "success": success(r["result"] == "victory", r.get("worth"))}) + "\n")


def recall(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def summarize(rows):
    out = {}
    def kind(r):
        return r["scenario"], r["ease"] > 0, r["leader_out"], r["buy_well"], r.get("lower_difficulty", False)
    for scenario, easier, out_there, buy_well, lower in sorted({kind(r) for r in rows}):
        done = [r for r in rows if kind(r) == (scenario, easier, out_there, buy_well, lower) and r["result"] != "failed"]
        scenario += (" (easier)" if easier else "") + (" (leader out)" if out_there else "") + (" (buying well)" if buy_well else "") + (" (lower difficulty)" if lower else "")
        n = max(len(done), 1)
        out[scenario] = {"games": len(done), "won": sum(r["result"] == "victory" for r in done),
                         **{k: round(sum(r[k] for r in done) / n, 2) for k in ("turn", "lost", "killed", "levelups",
                                                                            "decisions")}}
        gold = [r["gold"] for r in done if "gold" in r]
        if gold:
            out[scenario]["gold"] = round(sum(gold) / len(gold), 1)
        worth = [r["worth"] for r in done if r.get("worth") is not None]
        if worth:
            out[scenario]["worth"] = round(sum(worth) / len(worth), 3)
    return out


def interval(won, games):
    """95% Wilson interval of a win rate, in percent."""
    if not games:
        return 0, 100
    z, p = 1.96, won / games
    middle, half = p + z * z / 2 / games, z * math.sqrt(p * (1 - p) / games + z * z / 4 / games ** 2)
    return tuple(round(100 * (middle + sign * half) / (1 + z * z / games), 1) for sign in (-1, 1))


def play_many(pool, jobs):
    results = list(pool.map(play, jobs))
    failed = [r["error"] for r, _ in results if r["result"] == "failed"]
    for error in failed:
        print("game failed:", error, flush=True)
    if len(failed) > len(jobs) / 10:
        raise SystemExit("too many games failed")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--scenarios", nargs="+", default=["RL_Test/rl_tiny"])
    parser.add_argument("--rounds", type=int, default=100, help="stop after this many rounds in total")
    parser.add_argument("--games", type=int, default=64, help="games per round, shared between the scenarios")
    parser.add_argument("--workers", type=int, default=torch.get_num_threads())
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--start", type=Path, help="begin a new training with this network")
    parser.add_argument("--sharpness", type=float, help="with --start: above 1, likely actions become even more likely")
    parser.add_argument("--progress", type=float, default=1.0,
                        help="weight of the reward for progress. Use 0 after imitate.py: that network already expects "
                             "only the outcome, and can tell from the position how well it is doing")
    parser.add_argument("--progress-in", nargs="+", default=[], metavar="SCENARIO",
                        help="give the full reward for progress in these scenarios, whatever --progress says. For "
                             "scenarios that are never won, where the outcome alone teaches nothing")
    parser.add_argument("--campaign", action="store_true",
                        help="with --starts: a victory earns more, the better the campaign usually goes on from there. "
                             "See wesnoth_rl/prospects.py")
    parser.add_argument("--half-precision", action="store_true", help="learn faster on some processors with bfloat16 (AMX), but far slower on AWS Graviton")
    parser.add_argument("--rate", type=float, default=3e-4, help="learning rate")
    parser.add_argument("--passes", type=int, default=4, help="how often each round's decisions are used")
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--entropy", type=float, default=0.01, help="reward for staying undecided, so it keeps exploring")
    parser.add_argument("--value-weight", type=float, default=0.5)
    parser.add_argument("--keep-every", type=int, default=10, help="rounds between saved generations")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--easier", nargs="*", metavar="SCENARIO",
                        help="start these scenarios, or all in goals/easier.json, closer to the goal and move the start back when "
                             "the bot wins at least half of these games")
    parser.add_argument("--ease", type=int, default=0, help="with --evaluate: 0 is the real start, 100 the easiest")
    parser.add_argument("--leader-out", type=float, default=0, metavar="SHARE",
                        help="in this share of the games, a leader without the money to recruit has to leave the keep, so "
                             "that the bot learns what else a leader is good for")
    parser.add_argument("--buy-well", type=float, default=0, metavar="SHARE",
                        help="in this share of the games, the bot neither recalls units that are cheaper to recruit nor "
                             "recruits only one type, and its leader stays while there is money to recruit, so that it "
                             "learns what other purchases are good for")
    parser.add_argument("--average", type=float, default=0, metavar="SHARE",
                        help="also keep average.pt, a running average of the networks after each round, in which the newest "
                             "counts SHARE. Practice goes on with the newest, tests are better with the average")
    parser.add_argument("--teach", type=float, default=0, metavar="WEIGHT",
                        help="besides learning from wins and defeats, move away from the purchases that --buy-well ruled out. "
                             "A win gives credit to every purchase of the game, so by itself it hardly shows which were good")
    parser.add_argument("--buy-well-in", nargs="+", metavar="SCENARIO", help="only in these scenarios; default: all")
    parser.add_argument("--starts", type=Path, help="directory with starts of later scenarios, made by earlier wins here or "
                                                    "by campaign.py. Each game takes a random one. Scenarios without any "
                                                    "begin as if there had been nothing before")
    parser.add_argument("--difficulty", type=int, help="from 1, the first in the campaign menu; default: NORMAL. Kept "
                                                       "starts have the difficulty of the game they come from")
    parser.add_argument("--evaluate", type=int, metavar="GAMES", help="only play this many games per scenario")
    parser.add_argument("--best", action="store_true", help="with --evaluate: always take the most likely action")
    parser.add_argument("--generation", type=Path, help="with --evaluate: this file instead of the latest")
    args = parser.parse_args()

    latest = args.directory / "latest.pt"
    carried = find_starts(args.starts, args.scenarios)

    def start_of(scenario, rng):
        return rng.choice(carried[scenario]) if scenario in carried else None

    pool = ProcessPoolExecutor(args.workers, initializer=start_worker)
    if args.evaluate:
        path = str(args.generation or latest)
        jobs = [(path, 0, s, -1 - n, args.best, False, 0, args.ease if s in EASIER else 0,
                 args.difficulty, start_of(s, random.Random(n)), None, args.leader_out > 0, args.buy_well > 0, None, {}) for n in range(args.evaluate) for s in args.scenarios]
        for scenario, numbers in summarize([r for r, _ in play_many(pool, jobs)]).items():
            print(scenario, json.dumps(numbers), "win rate 95% interval", interval(numbers["won"], numbers["games"]))
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.directory.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    done, decisions = 0, 0
    waiting = {}
    levels = {s: 100 for s in args.scenarios if args.easier is not None and s in (args.easier or EASIER)}
    if latest.exists():
        network, data = load(latest, device)
        done, decisions = data["round"], data["decisions"]
        levels = {s: data.get("levels", {}).get(s, level) for s, level in levels.items()}
        waiting = data.get("waiting", {})
    else:
        network = Network(args.channels, args.blocks).to(device)
        if args.start:
            old, _ = load(args.start, device)
            network = Network(**{**old.config, "sharpness": args.sharpness or old.sharpness}).to(device)
            network.load_state_dict(old.state_dict())
    network.half_precision = args.half_precision
    optimizer = torch.optim.Adam(network.parameters(), lr=args.rate, eps=1e-5)
    if done:
        if "optimizer" in data:
            optimizer.load_state_dict(data["optimizer"])
            for group in optimizer.param_groups:
                group["lr"] = args.rate
        log = args.directory / "log.jsonl"
        if log.exists():  # an interrupted run can have logged a round that latest.pt does not have
            rows = [line for line in log.read_text().splitlines(True)
                    if line.endswith("\n") and json.loads(line)["round"] <= done]
            log.write_text("".join(rows))
    else:
        save(latest, network, optimizer=optimizer.state_dict(), round=0, decisions=0, levels=levels)
    print(f"{sum(p.numel() for p in network.parameters()):,} parameters, {device}, starting after round {done}", flush=True)

    for number in range(done + 1, args.rounds + 1):
        random.seed(args.seed * 1_000_003 + number)
        carried = find_starts(args.starts, args.scenarios)
        prospects = Prospects(by_scenario(recall(args.directory / "from-starts.jsonl")))
        started = time.monotonic()
        share = math.ceil(args.games / len(args.scenarios))
        plan = [(s, ease, start_of(s, random) if carries_over(s, ease) else None)
                for s in args.scenarios for ease in starts(levels.get(s, 0), share, random)]
        # A start from a lower difficulty is easy enough as it is.
        plan = [(s, 0 if start and below(difficulty_of(start), args.difficulty) else ease, start) for s, ease, start in plan]
        jobs = [(str(latest), number, s, random.getrandbits(48), False, True, 1.0 if s in args.progress_in else args.progress, ease, args.difficulty,
                 start, args.starts,
                 random.random() < args.leader_out, random.random() < args.buy_well and s in (args.buy_well_in or args.scenarios),
                 prospects if args.campaign else None, levels)
                for s, ease, start in plan]
        random.shuffle(jobs)
        results = play_many(pool, jobs)
        remember(args.directory / "from-starts.jsonl", [r for r, _ in results])
        played = time.monotonic()
        steps = [s for _, game in results for s in game]
        decisions += len(steps)
        row = {"round": number, "decisions": decisions, **learn(network, optimizer, steps, args, pool if device == "cpu" else None),
               "play_seconds": round(played - started, 1), "learn_seconds": round(time.monotonic() - played, 1),
               "scenarios": summarize([r for r, _ in results]),
               **({"levels": levels, "at_level": {s: [sum(won), len(won)] for s, level in levels.items()
                                                  for won in [wins_at(level, [r for r, _ in results if r["scenario"] == s])]}} if levels else {}),
               **({"starts": {s: len(paths) for s, paths in carried.items()}} if args.starts else {})}
        drop_old_starts(args.starts, args.scenarios)
        levels = advance(levels, waiting, [r for r, _ in results])
        save(latest, network, optimizer=optimizer.state_dict(), round=number, decisions=decisions, levels=levels, waiting=waiting)
        if args.average:
            save_average(args.directory / "average.pt", network, args.average, round=number, decisions=decisions)
        if number % args.keep_every == 0:
            save(args.directory / f"generation-{number:05}.pt", network, round=number, decisions=decisions)
        with open(args.directory / "log.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
