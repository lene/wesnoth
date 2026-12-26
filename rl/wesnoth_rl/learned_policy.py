"""Plays with a trained network."""
import random

import torch

from .encode import encode
from .network import collate, load


def waiting(request, game):
    """The actions that would leave a leader waiting on a keep without the money for a new unit."""
    prices = [game.recruit_stats[name]["cost"] for name in request["recruits"]] + [r["cost"] for r in request["recall"]]
    if prices and request["gold"] >= min(prices):
        return set()
    types, terrain = game.map["types"], game.map["terrain"]
    idle = {("stop", u["x"], u["y"]) for u in request["units"]
            if u["side"] == request["side"] and u["leader"] and u["moves"] > 0 and u["reach"]
            and types[terrain[u["y"] - 1][u["x"] - 1]].get("keep")}
    return idle | {("end",)} if idle else idle


class LearnedPolicy:
    """`best`: always take the action the network likes most, instead of drawing by probability.
    `record`: if given a list, every decision is appended as (request, position, index of the action, log-probability,
    value).
    `leader_out`: a leader who cannot recruit has to leave the keep."""

    def __init__(self, network, seed=None, best=False, max_actions_per_turn=100, record=None, leader_out=False):
        self.network = load(network)[0] if isinstance(network, str) else network
        self.network.eval()
        self.rng = random.Random(seed)
        self.random = torch.Generator()
        self.random.manual_seed(self.rng.getrandbits(60))
        self.best, self.max_actions, self.record, self.leader_out = best, max_actions_per_turn, record, leader_out
        self.turn, self.actions, self.refused, self.last = None, 0, set(), None

    @torch.inference_mode()
    def __call__(self, request, game):
        if request["t"] == "choice":
            return self._pick(*encode(request, game), request)[1]
        if request["turn"] != self.turn:
            self.turn, self.actions, self.refused, self.last = request["turn"], 0, set(), None
        if self.last and game.last_result and not game.last_result["ok"]:
            self.refused.add(self.last)
        self.actions += 1
        if self.actions > self.max_actions:
            self.last = None
            return ("end",)
        banned = self.refused | waiting(request, game) if self.leader_out else self.refused
        self.last = self._pick(*encode(request, game, banned), request)
        return self.last

    def _pick(self, position, actions, request):
        logp, value = self.network(collate([position]))
        if self.best:  # options it knows nothing about are all equally likely: do not always take the first
            index = self.rng.choice(torch.nonzero(logp >= logp.max() - 1e-6).flatten().tolist())
        else:
            index = int(torch.multinomial(logp.exp(), 1, generator=self.random))
        if self.record is not None:
            self.record.append((request, position, index, float(logp[index]), float(value)))
        return actions[index]
