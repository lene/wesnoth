#!/usr/bin/env python3
"""Train a network with reinforcement learning (PPO, https://arxiv.org/abs/1707.06347).

  train.py out/tiny --scenarios RL_Test/rl_tiny --rounds 100     continues where it stopped if out/tiny exists
  train.py out/tiny --evaluate 200                               win rate of the latest network
  train.py out/new --start out/imitation/latest.pt --progress 0  starts from a network that imitate.py trained
  train.py ... --starts out/starts                               later scenarios begin with the gold and units of earlier
                                                                 wins, and new wins add to these starts
  train.py ... --scenarios Two_Brothers/01_Rooting_Out_a_Mage Two_Brothers/01_Rooting_Out_a_Mage@1
                                                                 the same scenario on two difficulties
  train.py ... --play-at s3://bucket/runs/third                  another computer plays the games, with player.py, while
                                                                 this one learns, best on a graphics card

Each round, several processes play whole games with the current network, then the network learns from them.
The directory gets latest.pt (network and optimizer), generation-*.pt every few rounds, and log.jsonl.
"""
import argparse
import json
import math
import os
import pickle
import random
import shutil
import statistics
import struct
import tempfile
import time
import uuid
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

import exchange
from wesnoth_rl import Game, GameError, goals
from wesnoth_rl.game import EASIER
from wesnoth_rl.encode import PLANE, Progress
from wesnoth_rl.learned_policy import LearnedPolicy
from wesnoth_rl.notebook import Notebook
from wesnoth_rl.network import Network, collate, load, save
from wesnoth_rl.prospects import Prospects, carried as carried_over, remember, reward

DISCOUNT, TRACE = 0.998, 0.95  # per decision
ONWARD = 0.7  # in a run, how much the rest of it counts for the decisions of the scenario before
LOST = -0.6  # with --each-win. The value of a position is a tanh: near -1 it cannot settle and stays too high, which looks as
# if everything that the bot does in a lost scenario, above all buying units, were a mistake
PURCHASE_TRACE = 0.997  # a purchase pays off late: it is judged mostly by how the game ends
TURN_DISCOUNT, TURN_TRACE, TURN_PURCHASE_TRACE = 0.967, 0.8, 0.95  # with --credit-per-turn. A turn has about 17 decisions, so
# only the trace differs much from the above: decisions of the last five turns share the credit, instead of the last one
PORTIONS = (2, 4, 8, 16, 32)  # how many decisions a process may learn from at a time: Learners finds the fastest
_loaded = (None, None)  # each process keeps the network it used last
_learning = (None, None, None)  # and the one it learns with: (directory, step, network)


def start_worker():
    torch.set_num_threads(1)  # the processes share the cores between them


def pack(position):
    """Most numbers in a position are zero, so this takes a small part of the memory. Its size comes first."""
    size = struct.pack("<II", int(np.count_nonzero(position.planes[PLANE["on_board"]])), len(position.kinds))
    return size + zlib.compress(pickle.dumps(position, pickle.HIGHEST_PROTOCOL), 1)


def unpack(data):
    return pickle.loads(zlib.decompress(memoryview(data)[8:]))


def size_of(data):
    """The numbers of hexes and of legal actions of a packed position."""
    return struct.unpack_from("<II", data)


def with_difficulty(scenario, default=None):
    """"Campaign/scenario@1" -> ("Campaign/scenario", 1); without @, the default difficulty."""
    key, _, difficulty = scenario.partition("@")
    return key, int(difficulty) if difficulty else default


def rules():
    """What the computer that plays has to know about the scenarios: the files in goals/."""
    return {"goals": goals.ALL, "easier": EASIER}


def use_rules(new):
    """Replaces what was read from goals/ at the start, everywhere in this process."""
    if new:
        for now, then in (goals.ALL, new["goals"]), (EASIER, new["easier"]):
            then = dict(then)
            now.clear()
            now.update(then)


def play(job):
    """Plays one game, or a run if the job says so: after a victory, it goes on with the next scenario, with the
    units and the gold that are left, until a defeat or until there is no next scenario. Returns the result and, for
    learning, the decisions with their advantages and returns. The results of the later scenarios of a run are in "then"."""
    if len(job) < 19 or not job[18]:
        row, parts = play_scenario(job)
        return row, credited([parts], [row], job) if parts else []
    rows, parts, kept = [], [], Path(tempfile.mkdtemp(prefix="wesnoth-run-"))
    try:
        while True:
            row, part = play_scenario(job, kept / f"{len(rows) + 1}.gz")
            if row["result"] == "failed" and rows:  # what came before is still good, as if the run had not gone on
                print("a run ended early:", row.get("error"), flush=True)
                break
            rows.append(row)
            parts.append(part)
            if not row.pop("next", None):
                break
            job = (*job[:2], row["following"], job[3] + 1, *job[4:7], 0, job[8], str(kept / f"{len(rows)}.gz"), *job[10:])
    finally:
        shutil.rmtree(kept, ignore_errors=True)
    return {**rows[0], "then": rows[1:]}, credited(parts, rows, job) if all(parts) else []


def play_scenario(job, keep=None):
    """Plays one scenario. Returns the result and what credited() needs. `starts` in the job: None, or the directory for
    starts of later scenarios and the scenarios that need them. The last ones are optional: whether credit fades per turn,
    (directory with the notebooks, whether the bot may read them in this game), the reward for the first item that our units
    take, whether units have to explore, what judges starts for --campaign, whether this is a run, whether this is for
    --expect-first, and the reward for each completed scenario with --each-win. `keep`: where to put the start of the next scenario for this run."""
    global _loaded
    path, version, scenario, seed, best, learn, weight, ease, difficulty, start, starts, leader_out, buy_well, *more = job
    per_turn, notebook, finds, explore, prospects = (*more, *(False, None, 0, False, None)[len(more):])[:5]
    if _loaded[0] != (path, version):
        _loaded = (path, version), load(path)[0]
    record, progress, potentials, purchases, turns, seconds, ratio = [], Progress(), [], [], [], time.monotonic(), None
    policy = LearnedPolicy(_loaded[1], seed, best, record=record, leader_out=leader_out, buy_well=buy_well, explore=explore)
    row = {"scenario": scenario, "ease": ease, "leader_out": leader_out, "buy_well": buy_well, "explore": explore}
    key, difficulty = with_difficulty(scenario, difficulty)
    if prospects and start:
        row["carried"] = carried_over(start)
    notes = Notebook(notebook and Path(notebook[0]) / f"{scenario}.json") if notebook or finds else None
    try:
        with Game(*key.split("/"), ease=ease, start=start, difficulty=difficulty, notebook=notes) as game:
            while (request := game.next_request()) is not None:
                row["turns"] = max((request["state"] if request["t"] == "choice" else request)["max_turns"], 0)
                if notes and not (notebook and notebook[1]):  # as in a scenario that is new to the bot, but it takes notes
                    (request["state"] if request["t"] == "choice" else request).pop("notebook")
                potential = weight * progress(request["state"] if request["t"] == "choice" else request, game) + finds * (min(notes.taken, 1) if notes else 0)
                action = policy(request, game)
                game.reply(action)
                if len(record) > len(potentials):
                    potentials.append(potential)
                    turns.append((request["state"] if request["t"] == "choice" else request)["turn"])
                    purchases.append(request["t"] != "choice" and action[0] in ("recruit", "recall", "menu"))
                    record[-1] = (pack(record[-1][1]), *record[-1][2:]) if learn else record[-1][1:]
            row.update({k: game.result[k] for k in ("result", "turn", "lost", "killed", "levelups")})
            if notes:
                row["items"] = notes.taken
                if notebook:
                    notes.save()
            if starts and row["result"] == "victory" and carries_over(scenario, ease) and game.next_scenario():
                following = game.key + scenario[len(key):]
                if following in starts[1]:
                    path = starts[0] / following / f"{uuid.uuid4().hex}.gz"
                    game.save_start(path)
                    row["following"] = following
                    if keep:  # a copy, because the player hands on the others while the run goes on
                        shutil.copy(path, keep)
                        shutil.copy(f"{path}.json", f"{keep}.json")
                        row["next"] = True
                    if prospects:
                        row["worth"], ratio = prospects.judge(following, carried_over(path))
    except GameError as error:
        return {**row, "result": "failed", "error": str(error)[:500]}, []
    row.update(decisions=len(record), seconds=round(time.monotonic() - seconds, 2))
    if not learn or not record:
        return row, []
    row["reward"] = reward(ratio) if row["result"] == "victory" else -1.0
    return row, [record, potentials, purchases, turns, policy.made_to]


def credited(parts, rows, job):
    """The decisions of the scenarios of a run with their advantages and returns. The run is one long game: the reward of
    each scenario is won with its last decision, and what comes later counts for the decisions before it too. So the value of
    a position is what the run still brings in. The rewards are scaled so that it stays between -1, lost at once, and 1:

        a scenario completed    1 - ONWARD, and then ONWARD * (what the rest of the run brings)
        a defeat                -1
        nothing left to play     1

    With `each` (--each-win), the run simply counts the completed scenarios: LOST + each * their number, without fading, and
    `longer` (--last-longer) * the share of the turns that the lost scenario lasted. Without the latter, nothing that the bot
    does in a scenario that it always loses makes a difference, and it slowly forgets how to play there."""
    each, longer = job[20] if len(job) > 20 and job[20] else (0, 0)
    finds, per_turn = job[15] if len(job) > 15 else 0, job[13] if len(job) > 13 else False
    records, potentials, purchases, turns, made_to, ends = [], [], [], [], set(), {}
    for i, ((record, p, bought, when, made), row) in enumerate(zip(parts, rows)):
        made_to |= {len(records) + n for n in made}
        records += record
        potentials += p
        purchases += bought
        turns += [t + (turns[-1] if turns and i else 0) for t in when] if per_turn else []
        on = i < len(parts) - 1
        if each:
            lasted = 0 if row["result"] == "victory" else min(row["turn"] / (row.get("turns") or 40), 1)
            won, onward = each * (row["result"] == "victory") + longer * lasted + (0 if on else LOST), on
        else:
            won, onward = 1 - ONWARD if on else row["reward"], ONWARD if on else 0
        ends[len(records) - 1] = won + finds * min(row.get("items", 0), 1), onward
    values = [r[3] for r in records]
    advantages, returns = credit(values, potentials, ends, purchases, turns or None, job[19] if len(job) > 19 else False, 1 if each else DISCOUNT)
    # Where a unit was made to explore, the network only learns from what turned out better than it expected. Otherwise it
    # would learn never to go there, because these detours lose games as long as it does not know what to do next.
    return [(*r[:3], a, g) for i, (r, a, g) in enumerate(zip(records, advantages, returns)) if i not in made_to or a > 0]


def credit(values, potentials, outcome, purchases=(), turns=None, only_outcome=False, fade=DISCOUNT):
    """How much better each decision turned out than expected (generalized advantage estimation), and the target for
    the value estimate. The reward is the change in progress at each step, plus `outcome` at the end. For a run, `outcome` is
    {last decision of a scenario: (its reward, how much counts what comes after it)}.
    `purchases` says for each decision whether it bought a unit. With `turns`, the turn of each decision, credit fades
    from turn to turn instead of from decision to decision. With `only_outcome`, the target does not depend on `values`.
    `fade`: how much less the future counts with every decision, without `turns`."""
    n, advantages, running, patient = len(values), np.zeros(len(values), np.float32), 0.0, 0.0
    judged = np.zeros(n, np.float32)
    ends = outcome if isinstance(outcome, dict) else {n - 1: (outcome, 0)}
    for t in reversed(range(n)):
        last = t == n - 1
        won, onward = ends.get(t, (0, 1))
        discount, trace, purchase_trace = fade, TRACE, PURCHASE_TRACE
        if turns and not last:
            passed = max(turns[t + 1] - turns[t], 0)
            discount, trace, purchase_trace = TURN_DISCOUNT ** passed, TURN_TRACE ** passed, TURN_PURCHASE_TRACE ** passed
        if only_outcome:
            trace = purchase_trace = 1
        discount *= onward
        reward = won + (0 if last else discount * potentials[t + 1]) - potentials[t]
        surprise = reward + (0 if last else discount * values[t + 1]) - values[t]
        running = surprise + (0 if last else discount * trace * running)
        patient = surprise + (0 if last else discount * purchase_trace * patient)
        advantages[t], judged[t] = running, patient if len(purchases) and purchases[t] else running
    return judged, advantages + np.array(values, np.float32)


def gradient(network, steps, args):
    """The gradient of the loss for some decisions, summed over them, and sums for the log."""
    network.zero_grad()
    numbers = add_up(network, prepare(steps), args)
    return torch.cat([p.grad.flatten() for p in network.parameters()]), {k: v.item() for k, v in numbers.items()}


def prepare(steps):
    """The input of add_up for some decisions."""
    batch = collate([unpack(s[0]) for s in steps])
    for i, name in enumerate(("chosen", "before", "advantage", "target"), 1):
        batch[name] = torch.tensor([s[i] for s in steps], dtype=torch.int64 if i == 1 else torch.float32)
    batch["weight"] = torch.tensor([s[5] if len(s) > 5 else 1.0 for s in steps])
    return batch


def add_up(network, batch, args):
    """Adds the gradient of the loss to those of the parameters."""
    chosen, before, advantage, target, weight = (batch[k] for k in ("chosen", "before", "advantage", "target", "weight"))
    logp, value = network(batch)
    counts = torch.bincount(batch["owner"], minlength=len(chosen))
    now = logp[torch.cumsum(counts, 0) - counts + chosen]
    ratio = torch.exp(now - before)
    gain = (weight * torch.minimum(ratio * advantage, ratio.clamp(1 - args.clip, 1 + args.clip) * advantage)).sum()
    error = (weight * (value - target) ** 2).sum()
    entropy = -(weight[batch["owner"]] * logp.exp() * logp).sum()
    (-gain + args.value_weight * error - args.entropy * entropy).backward()
    return {"value_error": error.detach(), "entropy": entropy.detach(), "drift": (before - now).detach().sum()}


def shared_array(path, size, mode="r+"):
    return np.memmap(path, np.float32, mode, shape=(size,))


def add_gradient(job):
    """Runs in another process: adds the gradient for some decisions to this process's file. Returns the name of that
    file and the sums for the log."""
    global _learning
    directory, step, config, half_precision, steps, args = job
    if _learning[0] != directory:
        _learning = directory, None, Network(**config)
    network, new = _learning[2], _learning[1] != step
    size = sum(p.numel() for p in network.parameters())
    if new:
        weights = np.array(shared_array(f"{directory}/weights", size, "r"))
        torch.nn.utils.vector_to_parameters(torch.from_numpy(weights), network.parameters())
        _learning = directory, step, network
    network.half_precision = half_precision
    found, numbers = gradient(network, steps, args)
    path = Path(directory, f"gradient-{os.getpid()}")
    total = shared_array(path, size, "r+" if path.exists() else "w+")
    if new:
        total[:] = found.numpy()
    else:
        total += found.numpy()
    return path.name, numbers


class Learners:
    """Shares the work of learning between the processes of a pool, however many there are. The weights and gradients are
    in shared memory, so that only the decisions have to be sent.

    A process gets a few decisions at a time, from maps of similar size, because smaller maps are filled up to the
    largest one. How many are best depends on the processor and on how many processes there are, so the first steps try
    several numbers. This changes the speed, but not the result."""

    def __init__(self, pool, tries=3):
        self.pool, self.tries, self.step = pool, tries, 0
        self.portion, self.seconds = None, {n: [] for n in PORTIONS}
        self.memory = tempfile.TemporaryDirectory(prefix="wesnoth-ai-", dir="/dev/shm" if os.path.isdir("/dev/shm") else None)

    def next_portion(self):
        return self.portion or min(self.seconds, key=lambda n: len(self.seconds[n]))

    def measured(self, portion, seconds):
        if not self.portion:
            self.seconds[portion].append(seconds)
            if all(len(s) >= self.tries for s in self.seconds.values()):
                self.portion = min(self.seconds, key=lambda n: statistics.median(self.seconds[n]))

    def gradients(self, network, batches, args):
        """One after the other, because the network changes in between."""
        return (self.gradient(network, steps, args) for steps in batches)

    def gradient(self, network, steps, args):
        """As the function of the same name."""
        started, directory, self.step = time.monotonic(), self.memory.name, self.step + 1
        weights = torch.nn.utils.parameters_to_vector(network.parameters()).detach().numpy()
        path = Path(directory, "weights")
        shared_array(path, weights.size, "r+" if path.exists() else "w+")[:] = weights
        portion = self.next_portion()
        # The most work first, so that no process still has much to do when the others are finished.
        ordered = sorted(steps, key=lambda s: size_of(s[0]), reverse=True)
        results = list(self.pool.map(add_gradient, [
            (directory, self.step, network.config, network.half_precision, ordered[i:i + portion], args)
            for i in range(0, len(ordered), portion)]))
        found, numbers = np.zeros_like(weights), Counter()
        for name in {name for name, _ in results}:
            found += shared_array(Path(directory, name), weights.size, "r")
        for _, some in results:
            for k, v in some.items():
                numbers[k] += v
        self.measured(portion, (time.monotonic() - started) / len(steps))
        return torch.from_numpy(found), numbers


class GraphicsCard:
    """Learns on a graphics card, while a few processes prepare the next decisions for it.

    Calculating whole maps is faster on some cards (RTX 4060) and slower on others (T4), so the first steps try both."""
    portion = 32  # the fastest on both

    def __init__(self, processes, tries=8):
        self.processes, self.tries, self.seconds = processes, tries, {True: [], False: []}

    def choose(self, network):
        """Decides how the network calculates its next step."""
        if all(len(s) >= self.tries for s in self.seconds.values()):
            # without the first ones, which also start the card
            network.whole_maps = min(self.seconds, key=lambda way: statistics.median(self.seconds[way][self.tries // 2:]))
        else:
            network.whole_maps = min(self.seconds, key=lambda way: len(self.seconds[way]))

    def gradients(self, network, batches, args):
        portions, ends = [], set()
        for steps in batches:
            ordered = sorted(steps, key=lambda s: size_of(s[0]))
            portions += [ordered[i:i + self.portion] for i in range(0, len(ordered), self.portion)]
            ends.add(len(portions) - 1)
        device = next(network.parameters()).device
        ready = torch.utils.data.DataLoader(portions, batch_size=None, collate_fn=prepare, num_workers=self.processes,
                                            pin_memory=device.type == "cuda", timeout=600 if self.processes else 0,
                                            prefetch_factor=4 if self.processes else None,
                                            multiprocessing_context="fork" if self.processes else None)
        totals, started = Counter(), time.monotonic()
        network.zero_grad()
        self.choose(network)
        for i, batch in enumerate(ready):
            totals.update(add_up(network, {k: v.to(device, non_blocking=True) for k, v in batch.items()}, args))
            if i in ends:
                found, numbers = torch.cat([p.grad.flatten() for p in network.parameters()]), {k: v.item() for k, v in totals.items()}
                self.seconds[network.whole_maps].append(time.monotonic() - started)
                yield found, numbers
                totals, started = Counter(), time.monotonic()
                network.zero_grad()
                self.choose(network)


def learn(network, optimizer, steps, args, learners=None, only_expect=False):
    """Several passes over the decisions of this round. Returns averages for the log. With Learners, several processes
    share the work: on processors, that is faster than one process with many threads. A decision can have a weight as its
    last element, 1 on average. `only_expect`: the network learns to expect what the games brought, but plays as before."""
    advantages, weights = np.array([s[3] for s in steps]), np.array([s[5] if len(s) > 5 else 1.0 for s in steps])
    mean = np.average(advantages, weights=weights)
    spread = np.average((advantages - mean) ** 2, weights=weights) ** 0.5 + 1e-6
    steps = [(*s[:3], (s[3] - mean) / spread, *s[4:]) for s in steps]
    totals, seen = Counter(), 0
    parameters = list(network.parameters())
    trained = list(network.value.parameters()) if only_expect else parameters
    for _ in range(args.passes):
        random.shuffle(steps)
        batches = [steps[start:start + args.batch] for start in range(0, len(steps), args.batch)]
        for part, (found, numbers) in zip(batches, learners.gradients(network, batches, args) if learners else
                                          (gradient(network, part, args) for part in batches)):
            whole = found / len(part)
            position = 0
            for p in parameters:
                p.grad = whole[position:position + p.numel()].view_as(p).clone()
                position += p.numel()
            for p in parameters if only_expect else ():
                if not any(p is t for t in trained):
                    p.grad = None  # the optimizer leaves it alone
            torch.nn.utils.clip_grad_norm_(trained, 0.5)
            optimizer.step()
            totals.update(numbers)
            seen += len(part)
            drift = numbers["drift"] / len(part)
        if drift > 0.05:  # the policy has moved far from the one that played: stop reusing these games
            break
    return {k: round(v / seen, 4) for k, v in totals.items()}


def weigh_games(games):
    """The decisions of all games, with weights that let every game count the same."""
    games = [g for g in games if g]
    average = sum(map(len, games)) / max(len(games), 1)
    return [(*s, average / len(game)) for game in games for s in game]


def carries_over(scenario, ease):
    """Whether a game can begin with the units of an earlier win, and can hand on its own. Most easier starts change
    where the units are or when the scenario begins, which does not go together; more turns and
    fewer or poorer enemies, or more gold, do. "with_carryover" in a rule says that it works anyway."""
    rule = EASIER.get(with_difficulty(scenario)[0], {})
    return not ease or rule.get("with_carryover") or rule["kind"] in ("longer", "poorer", "richer", "fewer", "longer_and_fewer")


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
    if not level or len(here) < 8:
        return level
    wins = sum(here) / len(here)
    return max(level - 15, 0) if wins >= 0.75 else max(level - 3, 0) if wins >= 0.4 else min(level + 2, 100) if wins <= 0.1 else level


def share_games(total, wins, more=()):
    """{scenario: games} for one round: more for scenarios the bot often loses, but enough for all of them that none is
    forgotten. `wins` has the recent win rate of each from its real start. Those in `more` get as many as a scenario
    that is never won. Those won nearly always get fewer; with a quarter of the games, the bot began to forget them."""
    weights = {s: 1 if s in more else 0.2 if w >= 0.95 else max(1 - w, 0.4) for s, w in wins.items()}
    return {s: math.ceil(total * w / sum(weights.values())) for s, w in weights.items()}


def recent_wins(wins, rows):
    """The win rates from the real starts, changed by a quarter of the way to those of this round."""
    out = {}
    for s, old in wins.items():
        here = [r["result"] == "victory" for r in rows if r["scenario"] == s and not r["ease"] and r["result"] != "failed"]
        out[s] = 0.75 * old + 0.25 * sum(here) / len(here) if here else old
    return out


def summarize(rows):
    out = {}
    def kind(r):
        return r["scenario"], r["ease"] > 0, r["leader_out"], r["buy_well"], r.get("explore", False)
    for scenario, easier, out_there, buy_well, explore in sorted({kind(r) for r in rows}):
        done = [r for r in rows if kind(r) == (scenario, easier, out_there, buy_well, explore) and r["result"] != "failed"]
        scenario += (" (easier)" if easier else "") + (" (leader out)" if out_there else "") + (" (buying well)" if buy_well else "") + (" (exploring)" if explore else "")
        n = max(len(done), 1)
        out[scenario] = {"games": len(done), "won": sum(r["result"] == "victory" for r in done),
                         **{k: round(sum(r[k] for r in done) / n, 2) for k in ("turn", "lost", "killed", "levelups",
                                                                            "decisions")},
                         **({"items": round(sum(r["items"] for r in done) / n, 2)} if done and "items" in done[0] else {})}
        worth = [r["worth"] for r in done if r.get("worth") is not None]
        if worth:  # of the starts that these games won for the next scenario
            out[scenario]["worth"] = round(sum(worth) / len(worth), 3)
    return out


def all_rows(results):
    """The results of all scenarios, also of those that a run went on to."""
    return [r for row, _ in results for r in (row, *row.get("then", ()))]


def how_far(results, firsts):
    """{first scenario: the runs that began there, how many scenarios they completed on average, and [how many runs
    completed at least one, two, ...]}"""
    out = {}
    for first in firsts:
        done = [sum(r["result"] == "victory" for r in (row, *row.get("then", ()))) for row, _ in results
                if row["scenario"] == first and row["result"] != "failed"]
        if done:
            out[first] = {"runs": len(done), "completed": round(statistics.mean(done), 3),
                          "reached": [sum(d >= n for d in done) for n in range(1, max(done) + 1)]}
    return out


def first_scenarios(scenarios):
    """Those that no other one of the same campaign comes before, at any difficulty, by the numbers in their names."""
    keys = [with_difficulty(s)[0] for s in scenarios]
    return [s for s, key in zip(scenarios, keys) if key == min(k for k in keys if k.split("/")[0] == key.split("/")[0])]


def interval(won, games):
    """95% Wilson interval of a win rate, in percent."""
    if not games:
        return 0, 100
    z, p = 1.96, won / games
    middle, half = p + z * z / 2 / games, z * math.sqrt(p * (1 - p) / games + z * z / 4 / games ** 2)
    return tuple(round(100 * (middle + sign * half) / (1 + z * z / games), 1) for sign in (-1, 1))


def longest_first(jobs, seconds):
    """So that no process still plays a long game when the others are finished. `seconds`: how long the games of each
    scenario took lately; new ones could be long."""
    return sorted(jobs, key=lambda job: seconds.get(job[2], math.inf), reverse=True)


def play_many(pool, jobs):
    return without_failures(list(pool.map(play, jobs)))


def without_failures(results):
    failed = [r["error"] for r, _ in results if r["result"] == "failed"]
    for error in failed:
        print("game failed:", error, flush=True)
    if len(failed) > len(results) / 10:
        raise SystemExit("too many games failed")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--scenarios", nargs="+", default=["RL_Test/rl_tiny"],
                        help="campaign id/scenario id, and @ with a number for another difficulty than --difficulty")
    parser.add_argument("--rounds", type=int, default=100, help="stop after this many rounds in total")
    parser.add_argument("--games", type=int, default=64, help="games per round; scenarios the bot loses more often get more of them")
    parser.add_argument("--more", nargs="+", default=[], metavar="SCENARIO",
                        help="give these as many games as one that is never won, for example because the bot is forgetting them")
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
    parser.add_argument("--half-precision", action="store_true", help="learn faster on some processors with bfloat16 (AMX), but far slower on AWS Graviton")
    parser.add_argument("--rate", type=float, default=3e-4, help="learning rate")
    parser.add_argument("--passes", type=int, default=4, help="how often each round's decisions are used")
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--weigh-games", action="store_true", help="every game counts the same, instead of every decision")
    parser.add_argument("--credit-per-turn", action="store_true",
                        help="credit for what happens later fades from turn to turn, not from decision to decision")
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
    parser.add_argument("--buy-well-in", nargs="+", metavar="SCENARIO", help="only in these scenarios; default: all")
    parser.add_argument("--starts", type=Path, help="directory with starts of later scenarios, made by earlier wins here or "
                                                    "by campaign.py. Each game takes a random one. Scenarios without any "
                                                    "begin as if there had been nothing before")
    parser.add_argument("--campaign", action="store_true", help="with --starts: a victory earns more, the better the "
                        "campaign usually goes on with the units and the gold that are left. See wesnoth_rl/prospects.py")
    parser.add_argument("--runs", type=float, default=0, metavar="SHARE", help="with --starts: every game plays on through "
                        "its campaign until a defeat, and its reward is for the whole run, see credited(). This share of the "
                        "games begins with the first scenarios, the others with later ones, which few runs would reach")
    parser.add_argument("--each-win", type=float, default=0, metavar="REWARD", help="with --runs: every completed scenario of "
                        "a run adds this much, without fading. The longest run has to stay below 1: LOST + REWARD * scenarios")
    parser.add_argument("--last-longer", type=float, default=0, metavar="REWARD", help="with --each-win: what a scenario is "
                        "worth that is lost in its last turn, and less if it is lost earlier. See credited()")
    parser.add_argument("--expect-first", type=int, default=0, metavar="ROUNDS", help="when a network goes on with other "
                        "rewards: in the first rounds it only learns what they bring. Otherwise it unlearns winning moves "
                        "that bring less than it expected")
    parser.add_argument("--notebooks", type=Path, metavar="DIRECTORY", help="the bot remembers there what it saw of each "
                        "scenario in earlier games: the map, items and who tried them")
    parser.add_argument("--finds", type=float, default=0, metavar="REWARD", help="for the first item our units take in a "
                        "game, where a win and a loss are 2 apart. Only the first: some scenarios have more than ten")
    parser.add_argument("--explore", type=float, default=0, metavar="SHARE", help="in this share of the games, some units "
                        "have to look at what is new to the bot: the unknown map, items, places that a label gives to them")
    parser.add_argument("--without-notebook", type=float, default=0.3, metavar="SHARE", help="of the practice games, in "
                        "which the bot has to do without, as in a new scenario")
    parser.add_argument("--difficulty", type=int, help="from 1, the first in the campaign menu; default: NORMAL. Kept "
                                                       "starts have the difficulty of the game they come from")
    parser.add_argument("--play-at", metavar="PLACE", help="s3://bucket/some/name or a directory where player.py gets its orders")
    parser.add_argument("--ahead", type=int, default=2, metavar="ROUNDS",
                        help="with --play-at: how many rounds are ordered at a time. 1: the players wait until this "
                             "computer has learned. 2: they go on, with a network that is one round old")
    parser.add_argument("--evaluate", type=int, metavar="GAMES", help="only play this many games per scenario")
    parser.add_argument("--best", action="store_true", help="with --evaluate: always take the most likely action")
    parser.add_argument("--generation", type=Path, help="with --evaluate: this file instead of the latest")
    args = parser.parse_args()

    latest = args.directory / "latest.pt"
    carried = find_starts(args.starts, args.scenarios)

    def start_of(scenario, rng):
        return rng.choice(carried[scenario]) if scenario in carried else None

    def first_levels():
        return {s: 100 for s in args.scenarios if args.easier is not None
                and (s in args.easier if args.easier else with_difficulty(s)[0] in EASIER)}

    def follow(plan):
        """Trains other scenarios from now on, see exchange.Elsewhere.new_plan."""
        nonlocal wins, levels
        print("scenarios added:", *sorted({*plan["scenarios"]} - {*args.scenarios}), "- dropped:",
              *sorted({*args.scenarios} - {*plan["scenarios"]}), flush=True)
        use_rules(plan)
        args.scenarios = plan["scenarios"]
        wins = {s: wins.get(s, 0.5) for s in args.scenarios}
        levels = {s: levels.get(s, plan["levels"].get(s, level)) for s, level in first_levels().items()}

    pool = ProcessPoolExecutor(args.workers, initializer=start_worker)
    if args.evaluate:
        path = str(args.generation or latest)
        jobs = [(path, 0, s, -1 - n, args.best, False, 0, args.ease if with_difficulty(s)[0] in EASIER else 0,
                 args.difficulty, start_of(s, random.Random(n)), None, args.leader_out > 0, args.buy_well > 0,
                 False, args.notebooks and (str(args.notebooks), True)) for n in range(args.evaluate) for s in args.scenarios]
        for scenario, numbers in summarize([r for r, _ in play_many(pool, jobs)]).items():
            print(scenario, json.dumps(numbers), "win rate 95% interval", interval(numbers["won"], numbers["games"]))
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.directory.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    done, decisions = 0, 0
    elsewhere = exchange.Elsewhere(exchange.open_store(args.play_at), pool, args.starts) if args.play_at else None
    plan = elsewhere and elsewhere.new_plan()
    if plan:  # from before this computer was replaced
        use_rules(plan)
        args.scenarios = plan["scenarios"]
        carried = find_starts(args.starts, args.scenarios)
    levels = {s: plan["levels"].get(s, level) if plan else level for s, level in first_levels().items()}
    wins, memory = {s: 0.5 for s in args.scenarios}, {}
    if latest.exists():
        network, data = load(latest, device)
        wins = {s: data.get("wins", {}).get(s, w) for s, w in wins.items()}
        done, decisions, memory = data["round"], data["decisions"], data.get("from_starts", {})
        levels = {s: data.get("levels", {}).get(s, level) for s, level in levels.items()}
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

    def jobs_of(number):
        """The games of a round, planned with what is known now."""
        rng = random.Random(args.seed * 1_000_003 + number)
        firsts = first_scenarios(args.scenarios)
        share, prospects = share_games(args.games, wins, args.more), Prospects(memory, levels) if args.campaign else None
        games = [(s, ease) for s in args.scenarios for ease in starts(levels.get(s, 0), share[s], rng)]
        if args.runs:
            later = share_games(args.games - round(args.runs * args.games), {s: w for s, w in wins.items() if s in carried and s not in firsts}, args.more)
            games = [(s, 0) for s in firsts for _ in range(round(args.runs * args.games / len(firsts)))]
            games += [(s, ease) for s, n in later.items() for ease in starts(levels.get(s, 0), n, rng)]
        jobs = [(str(latest), number, s, rng.getrandbits(48), False, True, 1.0 if s in args.progress_in else args.progress, ease, args.difficulty,
                 start_of(s, rng) if carries_over(s, ease) else None, args.starts and (args.starts, args.scenarios),
                 rng.random() < args.leader_out, rng.random() < args.buy_well and s in (args.buy_well_in or args.scenarios), args.credit_per_turn,
                 (str(args.notebooks), rng.random() >= args.without_notebook) if args.notebooks else None, args.finds, rng.random() < args.explore, prospects, args.runs > 0, number <= args.expect_first, (args.each_win, args.last_longer))
                for s, ease in games]
        rng.shuffle(jobs)
        return jobs

    def order_rounds(last):
        for number in range(done + 1, min(last, args.rounds) + 1):
            if not elsewhere.ordered(number):
                elsewhere.order(number, jobs_of(number), latest, rules())

    learners = Learners(pool) if device == "cpu" else GraphicsCard(max(os.cpu_count() // 2, 1))
    seconds = {}
    if elsewhere:
        elsewhere.finished(False)
        order_rounds(done + args.ahead)
        collector = ThreadPoolExecutor(1)
        coming = collector.submit(elsewhere.collect, done + 1)
    for number in range(done + 1, args.rounds + 1):
        random.seed(args.seed * 1_000_003 + number)
        carried = find_starts(args.starts, args.scenarios)
        started = time.monotonic()
        if elsewhere:  # play_seconds is then the time spent waiting for games
            results = without_failures(coming.result())
            if args.ahead > 1 and number < args.rounds:
                coming = collector.submit(elsewhere.collect, number + 1)
        else:
            results = play_many(pool, longest_first(jobs_of(number), seconds))
        for s in args.scenarios:
            took = [sum(x.get("seconds", 0) for x in (r, *r.get("then", ()))) for r, _ in results if r["scenario"] == s and "seconds" in r]
            seconds[s] = statistics.mean(took) if took else seconds.get(s, math.inf)
        played, rows = time.monotonic(), all_rows(results)
        steps = weigh_games([game for _, game in results]) if args.weigh_games else [s for _, game in results for s in game]
        decisions += len(steps)
        row = {"round": number, "decisions": decisions, **learn(network, optimizer, steps, args, learners, number <= args.expect_first),
               "play_seconds": round(played - started, 1), "learn_seconds": round(time.monotonic() - played, 1),
               "portion": learners.portion, "whole_maps": network.whole_maps,
               "scenarios": summarize(rows), **({"runs": how_far(results, first_scenarios(args.scenarios))} if args.runs else {}),
               **({"levels": levels, "at_level": {s: [sum(won), len(won)] for s, level in levels.items()
                                                  for won in [wins_at(level, [r for r in rows if r["scenario"] == s])]}} if levels else {}),
               **({"starts": {s: len(paths) for s, paths in carried.items()}} if args.starts else {})}
        drop_old_starts(args.starts, args.scenarios)
        levels = {s: next_level(level, [r for r in rows if r["scenario"] == s]) for s, level in levels.items()}
        wins = recent_wins(wins, rows)
        memory = remember(memory, rows)
        save(latest, network, optimizer=optimizer.state_dict(), round=number, decisions=decisions, levels=levels, wins=wins, from_starts=memory)
        if number % args.keep_every == 0:
            save(args.directory / f"generation-{number:05}.pt", network, round=number, decisions=decisions)
        with open(args.directory / "log.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
        if elsewhere:
            done = number
            if plan := elsewhere.new_plan():
                follow(plan)
            carried = find_starts(args.starts, args.scenarios)
            order_rounds(number + args.ahead)
            elsewhere.forget(number - 1)  # not this round yet: on AWS, the new network still has to be copied to the bucket
            if args.ahead == 1 and number < args.rounds:
                coming = collector.submit(elsewhere.collect, number + 1)
    if elsewhere:
        elsewhere.finished(True)


if __name__ == "__main__":
    main()
