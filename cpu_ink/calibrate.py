"""Measure INT8 ranges for a new checkpoint: `python -m cpu_ink.calibrate <checkpoint> <surface volume> [more volumes]`.

It reads random tiles of CT, without labels, and stores two numbers for each INT8 layer. Use segments that you do not use to judge the result.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def sample_tiles(volume, patch: int, count: int, rng) -> list[np.ndarray]:
    """Random tiles with papyrus in at least half of the area; every second one is reversed in depth."""

    tiles = []
    for _ in range(count * 20):
        if len(tiles) == count:
            break
        y = int(rng.integers(0, max(1, volume.height - patch + 1)))
        x = int(rng.integers(0, max(1, volume.width - patch + 1)))
        z0, z1 = int(volume.layers[0]), int(volume.layers[-1]) + 1
        region = np.s_[z0:z1, y:y + patch, x:x + patch] if volume.depth_first else np.s_[y:y + patch, x:x + patch, z0:z1]
        tile = np.asarray(volume.array[region])
        tile = tile if volume.depth_first else np.moveaxis(tile, -1, 0)
        if tile.shape == (volume.depth, patch, patch) and (tile.max(axis=0) > 0).mean() >= 0.5:
            tiles.append(tile[::-1].copy() if len(tiles) % 2 else tile)
    return tiles


def main(argv=None) -> int:
    from .cli import Volume
    from .engine import RANGES_DIR, InkEngine, ranges_path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("volumes", nargs="+")
    parser.add_argument("--tiles", type=int, default=64, help="tiles in total")
    parser.add_argument("--resolution", default="0")
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args(argv)
    exact = InkEngine(args.checkpoint, threads=args.threads)
    patch, depth = exact.patch, exact.depth
    del exact
    rng = np.random.default_rng(0)
    share = -(-args.tiles // len(args.volumes))
    tiles = [tile for path in args.volumes for tile in sample_tiles(
        Volume(path, args.resolution, layer_start=None, layer_end=None, depth=depth), patch, share, rng)]
    if len(tiles) < 16:
        raise SystemExit(f"found only {len(tiles)} tiles with papyrus; 16 or more are needed")
    engine = InkEngine(args.checkpoint, mode="fast", threads=args.threads, calibration=tiles)
    print(f"measured on {len(tiles)} tiles: {ranges_path(engine.key)}")
    if (RANGES_DIR / f"{engine.key}.json").exists():
        print("This package has its own, tested ranges for this checkpoint. Yours are used from now on; delete your file to go back.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
