"""Flat ink inference on a CPU: `python -m cpu_ink <input_zarr> <checkpoint> <output_tiff> --mode exact|fast`."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import time
from pathlib import Path

import numpy as np

LOGGER = logging.getLogger("cpu_ink")


class Volume:
    """One pyramid level of a surface volume (local path, s3:// or https://), read as [Z,Y,X] rows in model depth order."""

    def __init__(self, path: str, resolution: str, *, layer_start, layer_end, depth: int) -> None:
        from vesuvius.ink_detection.inference.infer import _volume_axes, select_layer_indices
        from vesuvius.ink_detection.volume_io import open_volume_root, select_volume_level

        self.root = open_volume_root(path)
        self.array = select_volume_level(self.root, "0" if hasattr(self.root, "shape") else resolution, source=path)
        self.depth_first, source_depth, self.height, self.width, *self.chunks = _volume_axes(self.array)
        if np.dtype(self.array.dtype) != np.uint8:
            raise ValueError(f"expected a uint8 surface volume, got {self.array.dtype}")
        self.depth = depth
        self.layers = select_layer_indices(source_depth, layer_start=layer_start, layer_end=layer_end, output_depth=depth, direction="forward")

    def rows(self, y0: int, y1: int, x0: int, x1: int, *, reverse: bool) -> np.ndarray:
        z0, z1 = int(self.layers[0]), int(self.layers[-1]) + 1
        if self.depth_first:
            data = np.asarray(self.array[z0:z1, y0:y1, x0:x1])
        else:
            data = np.moveaxis(np.asarray(self.array[y0:y1, x0:x1, z0:z1]), -1, 0)
        if reverse:
            data = data[::-1]
        before = (self.depth - len(self.layers)) // 2  # villa centres a volume that has too few layers
        if len(self.layers) == self.depth:
            return data
        padded = np.zeros((self.depth, *data.shape[1:]), np.uint8)
        padded[before:before + len(self.layers)] = data
        return padded

    def fingerprint(self, path: str, bounds: tuple[int, int, int, int]) -> str:
        """Tells if the volume changed since an interrupted run. Local: name, size and time of every file. Online: the values of 16 small places."""
        digest = hashlib.sha256(repr((self.array.shape, str(self.array.dtype), self.chunks)).encode())
        folder = Path(path)
        if folder.is_dir():
            for file in sorted(p for p in folder.rglob("*") if p.is_file()):
                status = file.stat()
                digest.update(f"{file.relative_to(folder)} {status.st_size} {status.st_mtime_ns}\n".encode())
        else:
            r0, r1, c0, c1 = bounds
            for y in np.linspace(r0, max(r0, r1 - 32), 4).astype(int):
                for x in np.linspace(c0, max(c0, c1 - 32), 4).astype(int):
                    digest.update(self.rows(int(y), int(min(y + 32, r1)), int(x), int(min(x + 32, c1)), reverse=False).tobytes())
        return digest.hexdigest()


def parse_args(argv=None) -> argparse.Namespace:
    from vesuvius.utils.cli import HyphenUnderscoreParser

    parser = HyphenUnderscoreParser(prog="cpu_ink", description=__doc__)
    parser.add_argument("input_zarr", help="surface volume: local path, s3:// or https:// OME-Zarr")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output_tiff", type=Path)
    parser.add_argument("--mode", choices=("exact", "fast"), default="fast",
                        help="exact: FP32, equal to the villa CLI within 1/255. fast: INT8 convolutions, an approximation (default)")
    parser.add_argument("--ensemble-checkpoint", type=Path, action="append", default=[], help="average more checkpoints; repeatable")
    parser.add_argument("--threads", type=int, default=0, help="default: all cores")
    parser.add_argument("--resolution", default="0")
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--stride", type=int)
    parser.add_argument("--blend-mode", choices=("auto", "constant", "gaussian", "hann"), default="auto")
    parser.add_argument("--layer-start", type=int)
    parser.add_argument("--layer-end", type=int)
    parser.add_argument("--direction", choices=("forward", "reverse", "both"), default="forward")
    parser.add_argument("--roi", nargs=4, type=int, metavar=("ROW_START", "ROW_STOP", "COL_START", "COL_STOP"))
    parser.add_argument("--restart", action="store_true", help="ignore the saved state of an interrupted run")
    return parser.parse_args(argv)


def write_tiff(values: np.ndarray, path: Path, tile: int) -> None:
    """Same container as villa: tiled, LZW, uint8. Written beside the target and then renamed."""

    from vc_reader import images

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{os.getpid()}_{path.name}")
    height, width = values.shape
    with images.TiffWriter(temporary, (height, width), np.uint8, compression="lzw", tile=(tile, tile)) as writer:
        for y in range(0, height, tile):
            for x in range(0, width, tile):
                writer.write_tile(y, x, np.ascontiguousarray(values[y:y + tile, x:x + tile]))
    os.replace(temporary, path)


def main(argv=None) -> int:
    from vesuvius.ink_detection.inference.infer import (
        build_lowres_block_mask, compute_importance_map_2d, iter_blocks, resolve_patch_stride, resolve_roi_bounds,
        resolve_run_directions, resolve_single_output_path,
    )
    from .engine import InkEngine
    from .stream import clear, run

    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")
    engines = [InkEngine(path, mode=args.mode, threads=args.threads) for path in (args.checkpoint, *args.ensemble_checkpoint)]
    patch, depth = engines[0].patch, engines[0].depth
    if any((e.patch, e.depth) != (patch, depth) for e in engines):
        raise SystemExit("all checkpoints of an ensemble must have the same patch size and depth")
    volume = Volume(args.input_zarr, args.resolution, layer_start=args.layer_start, layer_end=args.layer_end, depth=depth)
    shape = (volume.height, volume.width)
    bounds = resolve_roi_bounds(args.roi, height=shape[0], width=shape[1])
    stride = resolve_patch_stride(patch_size=patch, overlap=args.overlap, explicit_stride=args.stride)
    blend = ("constant" if stride >= patch else "hann") if args.blend_mode == "auto" else args.blend_mode
    window = compute_importance_map_2d(patch_size=(patch, patch), mode=blend).numpy()
    occupancy, scale, _ = build_lowres_block_mask(volume.root, height=shape[0], width=shape[1], user_mask=None)
    blocks = iter_blocks(shape, patch, stride, occupancy, scale, roi_bounds=None if args.roi is None else bounds)
    LOGGER.info("shape=%s patch=%d stride=%d tiles=%d mode=%s threads=%d layers=%s", shape, patch, stride, len(blocks), args.mode,
                engines[0].threads, volume.layers.tolist())
    content = volume.fingerprint(args.input_zarr, bounds)
    ranges = [e.ranges and hashlib.sha256(json.dumps(e.ranges, sort_keys=True).encode()).hexdigest() for e in engines]
    for direction in resolve_run_directions(args.direction):
        target = resolve_single_output_path(args.output_tiff, direction=direction, requested_direction=args.direction)
        state = target.with_name(target.name + ".partial")
        signature = dict(input=str(args.input_zarr), content=content, ranges=ranges, resolution=args.resolution, shape=list(shape), checkpoints=[e.key for e in engines],
                         mode=args.mode, stride=stride, blend=blend, layers=volume.layers.tolist(), direction=direction, bounds=list(bounds))
        if args.restart:
            clear(state)
        start = time.perf_counter()
        values = run(lambda *box: volume.rows(*box, reverse=direction == "reverse"), blocks, engines, shape=shape, window=window,
                     state=state, signature=signature, bounds=bounds, log=LOGGER.info)
        write_tiff(values, target, patch if patch % 16 == 0 else 256)
        del values
        clear(state)
        LOGGER.info("wrote %s in %.0f s", target, time.perf_counter() - start)
    return 0
