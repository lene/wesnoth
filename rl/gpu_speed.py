#!/usr/bin/env python3
"""How fast does this computer learn? Made-up positions with the sizes of real ones, because the speed does not depend on
what is on the map. Prints decisions per second for several group sizes, and the time to prepare them.

  gpu_speed.py --out result.json
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch

from train import pack, size_of, unpack
from wesnoth_rl.encode import FEATURES, GLOBALS, KINDS, PLANE, PLANES, Encoded
from wesnoth_rl.network import Network, collate

# rows x columns x legal actions of 160 positions from the second training on AWS, whose maps are parallelograms
SIZES = """
49x37x167 45x27x372 62x19x877 49x37x919 49x35x386 49x25x1229 49x35x1 48x60x78 29x26x84 49x37x241 37x28x529
45x27x458 49x39x191 49x37x854 37x28x268 42x24x184 49x37x208 44x26x219 49x35x531 62x19x799 49x35x121 44x26x918
37x28x195 48x60x375 49x35x465 33x36x983 49x39x187 45x27x99 49x35x7 49x39x177 49x35x773 49x35x493 49x35x331
48x60x379 49x37x436 62x19x570 49x37x339 44x26x459 46x42x1152 45x27x188 45x27x376 37x28x68 44x26x631 49x44x470
48x60x182 49x39x106 49x37x69 44x26x1001 45x27x241 44x26x369 44x26x644 49x39x340 45x27x91 49x37x897 37x28x172
49x37x607 45x27x351 45x27x278 42x24x355 49x25x48 49x37x224 44x26x814 49x35x152 45x27x133 45x27x106 49x35x677
45x27x368 49x39x426 49x37x904 49x37x355 45x27x441 45x27x162 44x26x248 45x27x382 49x37x1 45x27x177 45x27x312
45x27x81 49x37x998 29x26x55 49x38x919 49x37x1000 45x27x310 44x26x257 49x37x729 45x27x128 49x37x79 45x27x102
46x42x757 45x27x195 49x25x455 44x26x33 62x19x346 48x60x12 48x60x261 49x37x303 29x26x289 37x28x123 49x37x252
45x27x5 49x39x257 62x19x411 49x38x900 49x37x321 45x27x437 37x28x128 45x27x140 49x37x719 45x27x647 49x37x548
44x26x398 62x19x678 49x37x74 44x26x684 45x27x429 49x37x129 49x37x835 45x27x148 45x27x291 49x37x368 49x37x334
49x38x178 49x37x188 33x36x680 45x27x118 49x39x985 44x26x510 45x27x187 45x27x619 49x37x556 45x27x5 48x60x292
45x27x5 49x37x1040 37x28x162 44x26x646 45x27x116 44x26x636 49x37x109 49x39x69 42x24x188 49x37x141 29x26x65
48x60x280 64x33x13 49x37x252 45x27x45 42x24x498 49x35x402 37x28x361 49x39x571 45x27x211 49x37x139 45x27x314
44x26x445 45x27x5 49x38x830 44x26x454 42x24x369 46x42x688
"""
ROUND, PASSES, BATCH = 120_000, 2, 512


def made_up(rows, columns, actions, rng):
    planes = np.where(rng.random((len(PLANES), rows, columns)) < 0.05, rng.random((len(PLANES), rows, columns)), 0)
    on_board = np.zeros((rows, columns), np.float32)
    for column in range(columns):  # hex (x, y) is in row y - 1 + x // 2
        first = (column + 1) // 2
        on_board[first:first + rows - columns // 2, column] = 1
    planes = (planes * on_board).astype(np.float32)
    planes[PLANE["on_board"]] = on_board
    spots = np.flatnonzero(on_board)
    return Encoded(planes=planes, globals=rng.random(len(GLOBALS)).astype(np.float32), kinds=rng.integers(len(KINDS), size=actions),
                   sources=rng.choice(spots, actions), targets=rng.choice(spots, actions),
                   features=(rng.random((actions, len(FEATURES))) < 0.1).astype(np.float32), groups=np.ones(actions, np.float32))


def learn(network, optimizer, batch, count, device):
    batch = {k: v.to(device) for k, v in batch.items()}
    logp, value = network(batch)
    counts = torch.bincount(batch["owner"], minlength=count)
    now = logp[torch.cumsum(counts, 0) - counts]
    (now.sum() + (value ** 2).sum() - 0.0005 * (logp.exp() * logp).sum()).backward()


def measure(network, packed, portion, device, seconds):
    """Decisions per second, and milliseconds per decision that one core needs to prepare them."""
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-6)
    wait = torch.cuda.synchronize if device == "cuda" else lambda: None
    started = time.monotonic()
    ready = [collate([unpack(p) for p in packed[i:i + portion]]) for i in range(0, len(packed) - portion + 1, portion)]
    preparing = 1000 * (time.monotonic() - started) / (len(ready) * portion)
    random.Random(1).shuffle(ready)
    seen = done = 0
    for warm in (True, False):
        started = time.monotonic()
        while time.monotonic() - started < (2 if warm else seconds):
            for batch in ready:
                learn(network, optimizer, batch, portion, device)
                seen, done = seen + portion, done + portion
                if seen >= BATCH:
                    torch.nn.utils.clip_grad_norm_(network.parameters(), 0.5)
                    optimizer.step()
                    optimizer.zero_grad()
                    seen = 0
            wait()
        if warm:
            done = 0
    return done / (time.monotonic() - started), preparing


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out")
    parser.add_argument("--seconds", type=float, default=6)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(0)
    sizes = [tuple(map(int, s.split("x"))) for s in SIZES.split()] * (4 if device == "cuda" else 1)
    packed = sorted((pack(made_up(*s, rng)) for s in sizes), key=size_of)
    result = {"torch": torch.__version__, "cores": os.cpu_count(), "device": device, "speeds": []}
    if device == "cuda":
        gpu = torch.cuda.get_device_properties(0)
        result.update(gpu=gpu.name, gpu_memory_gb=round(gpu.total_memory / 2 ** 30, 1))
        torch.backends.cudnn.benchmark = True
    print(json.dumps(result), flush=True)
    for whole in (False, True):
        for half in (False, torch.bfloat16, torch.float16):
            for portion in (16, 32, 64) if device == "cuda" else (16,):
                if device == "cpu" and half or half and not whole:
                    continue
                network = Network().to(device)
                network.whole_maps, network.half_precision = whole, half
                try:
                    speed, preparing = measure(network, packed, portion, device, args.seconds)
                except torch.OutOfMemoryError:
                    continue
                row = {"whole_maps": whole, "half": str(half), "portion": portion, "per_second": round(speed, 1),
                       "minutes_per_round": round(ROUND * PASSES / speed / 60, 2), "prepare_ms": round(preparing, 2)}
                result["speeds"].append(row)
                print(json.dumps(row), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f)


if __name__ == "__main__":
    main()
