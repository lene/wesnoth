"""Plays with a trained network."""
import random
from collections import Counter

import torch

from .encode import Surroundings, _way_to, encode
from .notebook import who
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


def wasteful(request, game):
    """The purchases that cost more than they need to, or give an army of one kind: recalling a unit when a new one of
    its type is cheaper, and recruiting a type that already makes up half of the army, once there are three of them. Also
    the moves of a leader who still has the money to recruit."""
    cost = {name: game.recruit_stats[name]["cost"] for name in request["recruits"]}
    army = Counter(u["type"] for u in request["units"] if u["side"] == request["side"] and not u["leader"])
    common = {name for name in cost if army[name] >= 3 and 2 * army[name] >= army.total()} if len(cost) > 1 else set()
    return ({("recall", r["id"], x, y) for r in request["recall"] if cost.get(r["type"], r["cost"]) < r["cost"]
             for x, y in request["recruit_hexes"]}
            | {("recruit", name, x, y) for name in common for x, y in request["recruit_hexes"]}
            | {("move", u["x"], u["y"], x, y) for u in request["units"] if u["side"] == request["side"] and u["leader"]
               and request["gold"] >= min(cost.values(), default=float("inf")) for x, y in u["reach"] or ()})


def straying(request, game, chosen):
    """For games that explore: the actions that would not bring a unit with something to find out closer to it.
    Characters go where a label names them. One character (`chosen`, a random number) goes to the items that it has not tried
    yet in any game, or that worked for it. The fastest ordinary unit goes to what nobody has ever seen of the map.
    Characters only go where the visible enemies would, on average, take less than a quarter of their hitpoints."""
    own = [u for u in request["units"] if u["side"] == request["side"]]
    characters = sorted((u for u in own if who(u) == u["id"]), key=lambda u: u["id"])
    ordinary = [u for u in own if who(u) != u["id"] and not u["leader"]]
    notes, board = request.get("notebook") or {"items": {}, "terrain": {}}, game.map
    places = {name: list(hexes) for name, hexes in (request.get("named_places") or {}).items()}
    if characters:
        u = characters[int(chosen * len(characters))]
        places.setdefault(u["id"], []).extend(h for h, i in notes["items"].items() if who(u) not in i["tried"] or who(u) in i["worked"])
    unseen = [(x, y) for y, row in enumerate(board["terrain"], 1) for x, code in enumerate(row, 1)
              if not code and (x, y) not in notes["terrain"]]
    if ordinary and unseen:
        places[max(ordinary, key=lambda u: (game.unit_stats[u["id"]]["max_moves"], u["id"]))["id"]] = unseen
    prices = [game.recruit_stats[name]["cost"] for name in request["recruits"]]
    can_buy = bool(prices and request["gold"] >= min(prices))  # a leader first spends the money, wherever he is
    avoid, around = set(), None
    for u in own:
        if u["moves"] <= 0 or not u["reach"] or not places.get(u["id"]) or u["leader"] and can_buy:
            continue
        way, here = _way_to(places[u["id"]], game.unit_stats[u["id"]]["move_cost"], board), (u["x"], u["y"])
        far = {tuple(h): way.get(tuple(h), 999) for h in u["reach"] if tuple(h) != here}
        if u in characters:
            around, defense = around or Surroundings(request, game), game.unit_stats[u["id"]]["defense"]
            look = around.for_unit(u)
            far = {h: d for h, d in far.items()
                   if look(h, 1 - defense.get(board["terrain"][h[1] - 1][h[0] - 1], 0) / 100)[3] < u["hp"] / 4}
        best = min(far.values(), default=999)
        if best < way.get(here, 999):
            avoid |= {("move", *here, *h) for h in map(tuple, u["reach"]) if h != here and far.get(h, 999) > best} | {("stop", *here), ("end",)}
            avoid |= {("attack", *a, n) for a in request["attacks"] if tuple(a[:2]) == here for n in range(1, 10)}
    return avoid


class LearnedPolicy:
    """`best`: always take the action the network likes most, instead of drawing by probability.
    `record`: if given a list, every decision is appended as (request, position, index of the action, log-probability,
    value).
    `leader_out`: a leader who cannot recruit has to leave the keep.
    `buy_well`: no wasteful purchases, and the leader stays until the money is spent.
    `explore`: some units have to look at what is new to the bot (see `straying`).
    They only limit what is picked. The probability recorded is the one among all actions, so that learning compares the
    pick with what the network would have done. `made_to`: the numbers of the recorded decisions that `explore` limited."""

    def __init__(self, network, seed=None, best=False, max_actions_per_turn=100, record=None, leader_out=False,
                 buy_well=False, explore=False):
        self.network = load(network)[0] if isinstance(network, str) else network
        self.network.eval()
        self.rng = random.Random(seed)
        self.random = torch.Generator()
        self.random.manual_seed(self.rng.getrandbits(60))
        self.best, self.max_actions, self.record = best, max_actions_per_turn, record
        self.leader_out, self.buy_well, self.explore = leader_out, buy_well, explore
        self.chosen, self.made_to = self.rng.random() if explore else 0, set()
        self.turn, self.actions, self.refused, self.last, self.army = None, 0, set(), None, None

    @torch.inference_mode()
    def __call__(self, request, game):
        if request["t"] == "choice":
            return self._pick(*encode(request, game), request)[1]
        if request["turn"] != self.turn:
            self.turn, self.actions, self.refused, self.last = request["turn"], 0, set(), None
        army = request["gold"], [(u["id"], u["x"], u["y"], u["hp"]) for u in request["units"]]
        if self.last and game.last_result and (not game.last_result["ok"] or self.last[0] == "menu" and army == self.army):
            self.refused.add(self.last)  # some right-click actions only show a message
        self.army = army
        self.actions += 1
        if self.actions > self.max_actions:
            self.last = None
            return ("end",)
        avoid = (waiting(request, game) if self.leader_out else set()) | (wasteful(request, game) if self.buy_well else set())
        if self.explore:
            away = straying(request, game, self.chosen)
            avoid |= away
            if away and self.record is not None:
                self.made_to.add(len(self.record))
        self.last = self._pick(*encode(request, game, self.refused), request, avoid)
        return self.last

    def _pick(self, position, actions, request, avoid=()):
        logp, value = self.network(collate([position]))
        allowed = torch.tensor([a not in avoid for a in actions]) if avoid else torch.ones(len(actions), dtype=torch.bool)
        liked = logp.masked_fill(~allowed, -torch.inf).log_softmax(0) if allowed.any() else logp
        if self.best:  # options it knows nothing about are all equally likely: do not always take the first
            index = self.rng.choice(torch.nonzero(liked >= liked.max() - 1e-6).flatten().tolist())
        else:
            index = int(torch.multinomial(liked.exp(), 1, generator=self.random))
        if self.record is not None:
            self.record.append((request, position, index, float(logp[index]), float(value)))
        return actions[index]
