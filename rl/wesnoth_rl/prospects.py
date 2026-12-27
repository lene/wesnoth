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
from collections import defaultdict

import numpy as np

LATER = 0.5
MOST = 2.0  # one lucky victory must not count for everything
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


def _inputs(game):
    return [*(game["carried"][k] for k in CARRIED), game["ease"], 100.0 * game["lower_difficulty"], 100.0 * game["buy_well"]]


class Prospects:
    """Judges starts, from {scenario: games}. A game is {"carried", "ease", "lower_difficulty", "buy_well", "success"}."""

    def __init__(self, games):
        self.models, self.starts = {}, {}
        for scenario, played in games.items():
            played = played[-MEMORY:]
            if len(played) >= ENOUGH:
                self.models[scenario] = _fit(np.array([_inputs(g) for g in played], float), np.array([g["success"] for g in played]))
                self.starts[scenario] = [(g["carried"], g["lower_difficulty"]) for g in played]

    def worth(self, scenario, start, ease=0, lower_difficulty=False):
        """Between 0 and 1, or None if too few games are known. `ease` is the level at which the scenario is practised now:
        where the real start is always lost, only easier ones can show what helps."""
        if scenario not in self.models:
            return None
        mean, scale, weights = self.models[scenario]
        game = {"carried": start, "ease": 0 if lower_difficulty else ease, "lower_difficulty": lower_difficulty, "buy_well": False}
        return float(_chance((np.array(_inputs(game)) - mean) / scale, weights))

    def ratio(self, scenario, start, ease=0, lower_difficulty=False):
        """The worth of a start compared with the average one of the same difficulty, or None if too little is known."""
        usual = [self.worth(scenario, s, ease, lower_difficulty) for s, lower in self.starts.get(scenario, []) if lower == lower_difficulty]
        if len(usual) < ENOUGH / 2:
            return None
        return self.worth(scenario, start, ease, lower_difficulty) / max(float(np.mean(usual)), 1e-6)


def _chance(x, weights):
    return 1 / (1 + np.exp(-np.clip(x @ weights[1:] + weights[0], -30, 30)))


def _fit(x, y, pull=3.0):
    """Logistic regression by Newton's method. `pull` keeps the weights small when there are few games."""
    mean, scale = x.mean(0), np.maximum(x.std(0), 1e-6)
    x = (x - mean) / scale
    x[:, scale <= 1e-6] = 0
    scale = np.where(scale <= 1e-6, np.inf, scale)
    full, weights = np.c_[np.ones(len(x)), x], np.zeros(x.shape[1] + 1)
    penalty = np.diag([1e-3] + [pull] * x.shape[1])
    for _ in range(25):
        p = 1 / (1 + np.exp(-np.clip(full @ weights, -30, 30)))
        step = np.linalg.solve(full.T @ (full * (p * (1 - p))[:, None]) + penalty, full.T @ (y - p) - penalty @ weights)
        weights = weights + step
        if abs(step).max() < 1e-6:
            break
    return mean, scale, weights


def by_scenario(rows):
    out = defaultdict(list)
    for row in rows:
        out[row["scenario"]].append(row)
    return dict(out)
