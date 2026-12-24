"""The network: looks at the map, scores every legal action and estimates how the game will end."""
import os

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .encode import FEATURE, FEATURES, GLOBALS, KINDS, PLANE, PLANES


class HexConv(nn.Conv2d):
    """A convolution over a hex and its six neighbours, for the sheared maps made by encode()."""

    def __init__(self, inputs, outputs):
        super().__init__(inputs, outputs, 3, padding=1)
        mask = torch.ones(3, 3)
        mask[0, 2] = mask[2, 0] = 0  # these two corners are not neighbours
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x):
        return F.conv2d(x, self.weight * self.mask, self.bias, padding=1)


class Block(nn.Module):
    """Local pattern matching plus a summary of the whole map. No batch or group normalization: their result would
    depend on the other maps in a batch, so that playing and learning would disagree."""

    def __init__(self, channels):
        super().__init__()
        self.first, self.second = HexConv(channels, channels), HexConv(channels, channels)
        self.overview = nn.Linear(2 * channels, channels)
        nn.init.zeros_(self.second.weight)
        nn.init.zeros_(self.second.bias)

    def forward(self, x, board):
        y = F.relu(self.first(F.relu(x)))
        y = (y + self.overview(summary(y, board))[:, :, None, None]) * board  # hexes off the map must stay zero
        return x + self.second(F.relu(y)) * board


def summary(x, board):
    """Mean and maximum over the hexes that exist."""
    mean = (x * board).sum((2, 3)) / board.sum((2, 3))
    return torch.cat([mean, x.masked_fill(board == 0, -1e9).amax((2, 3))], 1)


class Network(nn.Module):
    def __init__(self, channels=64, blocks=6, sharpness=1.0):
        super().__init__()
        """`sharpness`: above 1, likely actions become even more likely."""
        self.config = {"channels": channels, "blocks": blocks, "sharpness": sharpness}
        self.sharpness = sharpness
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

    def forward(self, batch):
        """Returns the log-probability of each legal action (all positions one after another) and each position's value."""
        board = batch["planes"][:, PLANE["on_board"]:PLANE["on_board"] + 1]
        with torch.autocast(board.device.type, torch.bfloat16, enabled=self.half_precision):
            x = (self.stem(batch["planes"]) + self.general(batch["globals"])[:, :, None, None]) * board
            for block in self.blocks:
                x = block(x, board)
        x = F.relu(x.float())
        whole = summary(x, board)
        hexes, owner = x.flatten(2).transpose(1, 2), batch["owner"]
        score = self.score(torch.cat([hexes[owner, batch["sources"]], hexes[owner, batch["targets"]], whole[owner],
                                      self.kind(batch["kinds"]), batch["features"]], 1)).squeeze(1)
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


def load(path, device="cpu"):
    """Returns (network, everything that was saved)."""
    data = torch.load(path, map_location=device, weights_only=True)
    if data.get("features") != FEATURES and set(data.get("features", [])) < set(FEATURES):
        # Saved before some features existed: it plays as before if it gives the new ones no weight.
        old = data["weights"]["score.0.weight"]
        rest = old.shape[1] - len(data["features"])
        new = old.new_zeros(old.shape[0], rest + len(FEATURES))
        new[:, :rest] = old[:, :rest]
        new[:, [rest + FEATURE[f] for f in data["features"]]] = old[:, rest:]
        data["weights"]["score.0.weight"], data["features"] = new, FEATURES
        data.pop("optimizer", None)  # it belongs to the old size
    if [data.get(k) for k in ("planes", "globals", "features", "kinds")] != [PLANES, GLOBALS, FEATURES, KINDS]:
        raise ValueError(f"{path} was trained with other inputs than this version of the code uses")
    network = Network(**data["config"]).to(device)
    network.load_state_dict(data["weights"])
    return network, data
