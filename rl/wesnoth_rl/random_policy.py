"""Plays legal random actions. Useful for testing the connection, not for winning."""
import random


class RandomPolicy:
    def __init__(self, seed=None, max_actions_per_turn=60):
        self.rng = random.Random(seed)
        self.max_actions = max_actions_per_turn
        self.turn, self.actions = None, 0

    def __call__(self, request, game):
        rng = self.rng
        if request["t"] == "choice":
            return rng.randint(1, len(request["options"]))
        if request["turn"] != self.turn:
            self.turn, self.actions = request["turn"], 0
        self.actions += 1
        if self.actions > self.max_actions:
            return ("end",)
        hexes = request["recruit_hexes"]
        if hexes and rng.random() < 0.5:
            recruits = [r for r in request["recruits"] if game.recruit_stats[r]["cost"] <= request["gold"]]
            recalls = [r["id"] for r in request["recall"] if r["cost"] <= request["gold"]]
            if recruits or recalls:
                kind, what = rng.choice([("recruit", r) for r in recruits] + [("recall", r) for r in recalls])
                return (kind, what, *rng.choice(hexes))
        if request["attacks"] and rng.random() < 0.9:
            x1, y1, x2, y2 = rng.choice(request["attacks"])
            unit = next(u for u in request["units"] if (u["x"], u["y"]) == (x1, y1))
            return ("attack", x1, y1, x2, y2, rng.randint(1, len(game.unit_stats[unit["id"]]["attacks"])))
        movers = [u for u in request["units"] if u.get("reach")]
        if movers and rng.random() < 0.97:
            unit = rng.choice(movers)
            return ("move", unit["x"], unit["y"], *rng.choice(unit["reach"]))
        return ("end",)
