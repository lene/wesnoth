"""The network: looks at the map, scores every legal action and estimates how the game will end."""
import os

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .encode import FEATURES, GLOBALS, KINDS, PLANE, PLANES


# The hex itself and its six neighbours on the sheared maps made by encode(). Two corners of the 3x3 square are missing.
NEAR = [(row, column) for row in range(3) for column in range(3) if (row, column) not in ((0, 2), (2, 0))]


class Hexes:
    """Where the hexes of a batch of maps are. The network only computes these, not the empty corners of sheared maps."""

    def __init__(self, on_board):
        maps, rows, columns = on_board.shape
        flat = on_board.flatten(1)
        numbers = flat.cumsum(1) - 1  # of each hex within its map
        self.count = int(flat.sum(1).max())
        # Everything off the map gets the number of an extra hex that is always zero.
        numbers = torch.where(flat, numbers, self.count)
        owner, place = flat.nonzero(as_tuple=True)
        self.at = (owner, numbers[owner, place])
        self.place, self.owner = place, owner
        self.numbers = numbers
        around = F.pad(numbers.view(maps, rows, columns), (1, 1, 1, 1), value=self.count)
        row, column = place // columns, place % columns
        near = torch.stack([around[owner, row + r, column + c] for r, c in NEAR], 1)
        everything = torch.full((maps, self.count, len(NEAR)), self.count, device=on_board.device)
        everything[self.at] = near
        # as numbers in a list of all hexes of all maps
        self.near = (everything + torch.arange(maps, device=on_board.device)[:, None, None] * (self.count + 1)).flatten()
        self.exists = torch.zeros(maps, self.count, 1, device=on_board.device)
        self.exists[self.at] = 1
        self.full = bool(len(owner) == maps * self.count)  # all maps have the same size
        self.sizes = self.exists.sum(1)

    def pick(self, planes):
        """maps x hexes x planes"""
        out = planes.new_zeros(len(planes), self.count, planes.shape[1])
        out[self.at] = planes.flatten(2).transpose(1, 2)[self.owner, self.place]
        return out

    def clear(self, x):
        return x if self.full else x * self.exists


class HexConv(nn.Module):
    """A convolution over a hex and its six neighbours."""

    def __init__(self, inputs, outputs):
        super().__init__()
        start = nn.Conv2d(inputs, outputs, 3)
        self.weight, self.bias = start.weight, start.bias  # outputs x inputs x 3 x 3

    def forward(self, x, hexes):
        maps, count, inputs = x.shape
        # Much faster on processors than nn.Conv2d, whose backward pass is slow, above all on ARM.
        near = F.pad(x, (0, 0, 0, 1)).reshape(-1, inputs).index_select(0, hexes.near).view(maps * count, -1)
        weight = torch.stack([self.weight[:, :, r, c] for r, c in NEAR], 1).flatten(1)
        return F.linear(near, weight, self.bias).view(maps, count, -1)


class Block(nn.Module):
    """Local pattern matching plus a summary of the whole map. No batch or group normalization: their result would
    depend on the other maps in a batch, so that playing and learning would disagree."""

    def __init__(self, channels):
        super().__init__()
        self.first, self.second = HexConv(channels, channels), HexConv(channels, channels)
        self.overview = nn.Linear(2 * channels, channels)
        nn.init.zeros_(self.second.weight)
        nn.init.zeros_(self.second.bias)

    def forward(self, x, hexes):
        y = hexes.clear(F.relu(self.first(F.relu(x), hexes)))
        y = hexes.clear(y + self.overview(summary(y, hexes))[:, None])
        return x + hexes.clear(self.second(F.relu(y), hexes))


def summary(x, hexes):
    """Mean and maximum over the hexes that exist."""
    mean = x.sum(1) / hexes.sizes
    return torch.cat([mean, (x if hexes.full else x.masked_fill(hexes.exists == 0, -1e9)).amax(1)], 1)


class Network(nn.Module):
    def __init__(self, channels=64, blocks=6, sharpness=1.0):
        """`sharpness`: above 1, likely actions become even more likely."""
        super().__init__()
        self.config = {"channels": channels, "blocks": blocks, "sharpness": sharpness}
        self.sharpness = sharpness
        self.whole_maps = False  # faster on graphics cards, slower on processors; the results are the same
        self.half_precision = False  # faster learning on processors and graphics cards that support bfloat16
        self.stem = HexConv(len(PLANES), channels)
        self.general = nn.Linear(len(GLOBALS), channels)
        self.blocks = nn.ModuleList(Block(channels) for _ in range(blocks))
        self.kind = nn.Embedding(len(KINDS), channels)
        self.score = nn.Sequential(nn.Linear(5 * channels + len(FEATURES), 2 * channels), nn.ReLU(),
                                   nn.Linear(2 * channels, 1))
        self.value = nn.Sequential(nn.Linear(2 * channels + len(GLOBALS), channels), nn.ReLU(), nn.Linear(channels, 1))
        for last in (self.score[-1], self.value[-1]):  # start undecided
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def _autocast(self, device):
        """`half_precision`: True for bfloat16, or torch.float16 for older graphics cards."""
        kind = self.half_precision if isinstance(self.half_precision, torch.dtype) else torch.bfloat16
        return torch.autocast(device.type, kind, enabled=bool(self.half_precision))

    def _whole_maps(self, batch):
        """The same calculation as with Hexes, but on whole maps, with their empty corners. Graphics cards do this much
        faster. Returns a function that looks up hexes, and the summary."""
        planes = batch["planes"]
        exists = (planes[:, PLANE["on_board"]] > 0)[:, None]
        mask = exists.to(planes.dtype)
        sizes = mask.sum((2, 3))
        near = planes.new_zeros(3, 3)
        for r, c in NEAR:
            near[r, c] = 1

        def conv(layer, x):
            return F.conv2d(x, layer.weight * near, layer.bias, padding=1)

        def overall(x):
            return torch.cat([x.sum((2, 3), dtype=torch.float32) / sizes, x.masked_fill(~exists, -1e9).amax((2, 3)).float()], 1)

        with self._autocast(planes.device):
            x = (planes * mask).to(memory_format=torch.channels_last)
            x = (conv(self.stem, x) + self.general(batch["globals"])[:, :, None, None]) * mask
            for block in self.blocks:
                y = F.relu(conv(block.first, F.relu(x))) * mask
                y = (y + block.overview(overall(y))[:, :, None, None]) * mask
                x = x + conv(block.second, F.relu(y)) * mask
        x = F.relu(x.float())
        cells = x.permute(0, 2, 3, 1).reshape(len(x), -1, x.shape[1])
        return lambda owner, place: cells[owner, place], overall(x)

    def forward(self, batch):
        """Returns the log-probability of each legal action (all positions one after another) and each position's value."""
        if self.whole_maps:
            look, whole = self._whole_maps(batch)
            owner = batch["owner"]
            sources, targets = (look(owner, batch[name]) for name in ("sources", "targets"))
        else:
            hexes = Hexes(batch["planes"][:, PLANE["on_board"]] > 0)
            with self._autocast(batch["planes"].device):
                x = hexes.clear(self.stem(hexes.pick(batch["planes"]), hexes) + self.general(batch["globals"])[:, None])
                for block in self.blocks:
                    x = block(x, hexes)
            x = F.relu(x.float())
            whole, owner = summary(x, hexes), batch["owner"]
            sources, targets = (x[owner, hexes.numbers[owner, batch[name]]] for name in ("sources", "targets"))
        score = self.score(torch.cat([sources, targets, whole[owner], self.kind(batch["kinds"]), batch["features"]], 1)).squeeze(1)
        # A unit with 40 places to go should not get 40 times the attention of one that can only attack: at first,
        # every (unit, kind of action) is equally likely.
        score = self.sharpness * (score - torch.log(batch["groups"]))
        value = self.value(torch.cat([whole, batch["globals"]], 1)).squeeze(1)
        return log_softmax(score, owner, len(whole)), torch.tanh(value)


def log_softmax(score, owner, count):
    top = torch.full((count,), -torch.inf, device=score.device, dtype=score.dtype).scatter_reduce(
        0, owner, score.detach(), "amax")
    total = torch.zeros(count, device=score.device, dtype=score.dtype).index_add(0, owner, torch.exp(score - top[owner]))
    return score - top[owner] - torch.log(total)[owner]


def collate(positions, device="cpu"):
    """Puts positions, also from maps of different sizes, into one batch."""
    rows = max(p.planes.shape[1] for p in positions)
    columns = max(p.planes.shape[2] for p in positions)
    planes = np.zeros((len(positions), len(PLANES), rows, columns), np.float32)
    sources, targets = [], []
    for i, p in enumerate(positions):
        _, h, w = p.planes.shape
        planes[i, :, :h, :w] = p.planes
        sources.append(p.sources // w * columns + p.sources % w)
        targets.append(p.targets // w * columns + p.targets % w)
    batch = {"planes": planes, "sources": np.concatenate(sources), "targets": np.concatenate(targets),
             "globals": np.stack([p.globals for p in positions]),
             "owner": np.repeat(np.arange(len(positions)), [len(p.kinds) for p in positions])}
    for name in ("kinds", "features", "groups"):
        batch[name] = np.concatenate([getattr(p, name) for p in positions])
    return {k: torch.from_numpy(v).to(device) for k, v in batch.items()}


def save(path, network, **extra):
    """Written under another name first, so that an interruption cannot leave half a file."""
    path = str(path)
    torch.save({"config": network.config, "planes": PLANES, "globals": GLOBALS, "features": FEATURES, "kinds": KINDS,
                "weights": network.state_dict(), **extra}, path + ".new")
    os.replace(path + ".new", path)


def _add_inputs(data):
    """For networks saved before some inputs existed: they play as before if they give the new ones no weight."""
    def widen(name, first, old, new):
        # Inputs `first` and later of this layer are called `old` in the file and `new` in this version.
        weight = data["weights"][name]
        wide = weight.new_zeros(weight.shape[0], first + len(new), *weight.shape[2:])
        wide[:, :first] = weight[:, :first]
        wide[:, [first + new.index(n) for n in old]] = weight[:, first:]
        data["weights"][name] = wide

    channels = data["config"]["channels"]
    for key, now, layers in (("planes", PLANES, [("stem.weight", 0)]),
                             ("globals", GLOBALS, [("general.weight", 0), ("value.0.weight", 2 * channels)]),
                             ("features", FEATURES, [("score.0.weight", 5 * channels)])):
        if set(data.get(key, [])) < set(now):
            for name, first in layers:
                widen(name, first, data[key], now)
            data[key] = now
            data.pop("optimizer", None)  # it belongs to the old size


def load(path, device="cpu"):
    """Returns (network, everything that was saved)."""
    data = torch.load(path, map_location=device, weights_only=True)
    _add_inputs(data)
    if data.get("kinds") != KINDS and data.get("kinds") == KINDS[:len(data.get("kinds", []))]:
        # Saved before some kinds of actions existed. Kinds are only ever added at the end.
        old = data["weights"]["kind.weight"]
        data["weights"]["kind.weight"] = torch.cat([old, old.new_zeros(len(KINDS) - len(old), old.shape[1])])
        data["kinds"] = KINDS
        data.pop("optimizer", None)
    if [data.get(k) for k in ("planes", "globals", "features", "kinds")] != [PLANES, GLOBALS, FEATURES, KINDS]:
        raise ValueError(f"{path} was trained with other inputs than this version of the code uses")
    network = Network(**data["config"]).to(device)
    network.load_state_dict(data["weights"])
    return network, data
