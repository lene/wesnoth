"""What a victory is worth for the rest of the campaign.

Decisions in one scenario matter in later ones: gold, veterans and their experience are carried over. So a victory should
earn more, the better the campaign goes on from there. This learns from practice games how well a scenario goes from a given
start. Nobody has to say how much gold or a veteran is worth.

    worth of a start = average success of the games from starts like it
    success of a game = 0 after a defeat, else 1 - LATER + LATER * (worth of the start for the next scenario)

    a victory counts        1 - LATER + LATER * (worth of the next start / what such starts are usually worth, at most MOST)

The count goes by proportion, since the chance to win a campaign is a product: twice the chance in the next scenario is as
good as winning this one twice as often, even where that chance is small.

Because the next scenario's worth contains the one after it, consequences travel back through the whole campaign. Each
scenario counts LATER times as much as the one before, because effects far away drown in chance."""
import gzip
import re

import numpy as np

LATER = 0.5
MOST = 1.5  # one lucky victory must not count for everything
ENOUGH = 60  # games from starts of a scenario before their worth is judged
MEMORY = 600  # newest games per scenario to learn from: the bot of long ago played differently
CARRIED = ["gold", "units", "cost", "experience"]


def carried(start):
    """What a start brings along: gold, the number of units besides the leader, what they cost, and their experience."""
    with gzip.open(start, "rt", errors="replace") as f:
        text = f.read()
    begin = text.index("[carryover_sides_start]")
    side = text[begin:text.index("[/carryover_sides_start]", begin)]

    def numbers(key, part):
        return [int(n) for n in re.findall(rf'\n\t\t\t{key}="?(-?\d+)', part)]
    gold = re.search(r'\n\t\tgold="?(-?\d+)', side)
    units = [u for u in side.split("\n\t\t[unit]")[1:] if "\n\t\t\tcanrecruit=yes" not in u]
    return {"gold": int(gold[1]) if gold else 0, "units": len(units), "cost": sum(sum(numbers("cost", u)[:1]) for u in units),
            "experience": sum(sum(numbers("experience", u)[:1]) for u in units)}


def success(won, worth_of_next):
    """`worth_of_next` is None at the end of a campaign and while nothing is known about the next scenario."""
    if not won:
        return 0.0
    return 1.0 if worth_of_next is None else 1 - LATER + LATER * worth_of_next


def reward(ratio):
    """Of a victory, between -1 (what a defeat gets) and 1 (the best one). `ratio` is None at the end of a campaign and
    while nothing is known about the next scenario."""
    if ratio is None:
        return 1.0
    return 2 * (1 - LATER + LATER * min(ratio, MOST)) / (1 - LATER + LATER * MOST) - 1


def remember(memory, rows):
    """`memory`, {scenario: games that began with the units of an earlier win}, with those of a round. A game is
    {"carried", "ease", "success"}."""
    out = {scenario: list(games) for scenario, games in memory.items()}
    for r in rows:
        if "carried" in r and r["result"] != "failed":
            out.setdefault(r["scenario"], []).append(
                {"carried": r["carried"], "ease": r["ease"], "success": success(r["result"] == "victory", r.get("worth"))})
    return {scenario: games[-MEMORY:] for scenario, games in out.items()}


class Prospects:
    """Judges starts by the games of remember(). `levels`: the level at which each scenario is practised now. Where the real
    start is always lost, only easier ones can show what helps. Small enough to send along with every game."""

    def __init__(self, memory, levels):
        self.models = {}
        for scenario, games in memory.items():
            if len(games) < ENOUGH:
                continue
            ease = levels.get(scenario, 0)
            model = _fit(np.array([_inputs(g["carried"], g["ease"]) for g in games], float), np.array([g["success"] for g in games]))
            usual = float(np.mean([_worth(model, g["carried"], ease) for g in games]))
            self.models[scenario] = model, ease, max(usual, 1e-6)

    def judge(self, scenario, start):
        """The worth of a start, between 0 and 1, and what it is compared with the usual one. None if too few games are known."""
        if scenario not in self.models:
            return None, None
        model, ease, usual = self.models[scenario]
        worth = _worth(model, start, ease)
        return worth, worth / usual


def _inputs(start, ease):
    return [*(start[k] for k in CARRIED), ease]


def _worth(model, start, ease):
    mean, scale, weights = model
    return float(_chance((np.array(_inputs(start, ease)) - mean) / scale, weights))


def _chance(x, weights):
    return 1 / (1 + np.exp(-np.clip(x @ weights[1:] + weights[0], -30, 30)))


def _fit(x, y, pull=3.0):
    """Logistic regression by Newton's method. `pull` keeps the weights small when there are few games."""
    mean, scale = x.mean(0), x.std(0)
    scale = np.where(scale <= 1e-6, np.inf, scale)  # what never changes says nothing
    x = (x - mean) / scale
    full, weights = np.c_[np.ones(len(x)), x], np.zeros(x.shape[1] + 1)
    penalty = np.diag([1e-3] + [pull] * x.shape[1])
    for _ in range(25):
        p = 1 / (1 + np.exp(-np.clip(full @ weights, -30, 30)))
        step = np.linalg.solve(full.T @ (full * (p * (1 - p))[:, None]) + penalty, full.T @ (y - p) - penalty @ weights)
        weights = weights + step
        if abs(step).max() < 1e-6:
            break
    return mean, scale, weights
