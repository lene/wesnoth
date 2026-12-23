"""Plays with a trained network."""
import random

import torch

from .encode import encode
from .network import collate, load


class LearnedPolicy:
    """`best`: always take the action the network likes most, instead of drawing by probability.
    `record`: if given a list, every decision is appended as (request, position, index of the action, log-probability,
    value)."""

    def __init__(self, network, seed=None, best=False, max_actions_per_turn=100, record=None):
        self.network = load(network)[0] if isinstance(network, str) else network
        self.network.eval()
        self.rng = random.Random(seed)
        self.random = torch.Generator()
        self.random.manual_seed(self.rng.getrandbits(60))
        self.best, self.max_actions, self.record = best, max_actions_per_turn, record
        self.turn, self.actions, self.refused, self.last = None, 0, set(), None

    @torch.inference_mode()
    def __call__(self, request, game):
        if request["t"] == "choice":
            return self.rng.randint(1, len(request["options"]))  # not learned yet
        if request["turn"] != self.turn:
            self.turn, self.actions, self.refused, self.last = request["turn"], 0, set(), None
        if self.last and game.last_result and not game.last_result["ok"]:
            self.refused.add(self.last)
        self.actions += 1
        if self.actions > self.max_actions:
            self.last = None
            return ("end",)
        position, actions = encode(request, game, self.refused)
        logp, value = self.network(collate([position]))
        index = int(logp.argmax() if self.best else torch.multinomial(logp.exp(), 1, generator=self.random))
        if self.record is not None:
            self.record.append((request, position, index, float(logp[index]), float(value)))
        self.last = actions[index]
        return self.last
