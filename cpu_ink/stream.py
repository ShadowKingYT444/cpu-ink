"""Row-by-row sliding window with villa's tile schedule. RAM grows with the width of the volume, not with its area; it can resume."""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Sequence

import numpy as np


def clear(state: Path) -> None:
    """Remove the saved state of a run, and its folder if nothing else is in it."""
    for name in ("map.npy", "carry.npz", "carry.tmp.npz", "job.json"):
        (state / name).unlink(missing_ok=True)
    if state.is_dir() and not any(state.iterdir()):
        state.rmdir()


def run(read_rows: Callable[[int, int, int, int], np.ndarray], blocks: Sequence, engines: Sequence, *, shape: tuple[int, int], window: np.ndarray,
        state: Path, signature: dict, bounds: tuple[int, int, int, int] | None = None, log=print) -> np.ndarray:
    """Return the uint8 map of `bounds` (a disk-backed array in `state`).

    read_rows(y0, y1, x0, x1) returns uint8 [Z, y1-y0, x1-x0] in model depth order. `blocks` come from villa's iter_blocks (row major).
    After each tile row the finished pixels and the carried-over sums are saved, so an interrupted run continues with the next row.
    """

    height, width = shape
    r0, r1, c0, c1 = bounds or (0, height, 0, width)
    patch, depth = engines[0].patch, engines[0].depth
    state.mkdir(parents=True, exist_ok=True)
    rows: dict[int, list] = {}
    for block in blocks:
        rows.setdefault(block.y0, []).append(block)
    starts = sorted(rows)
    out_path, carry_path, info_path = state / "map.npy", state / "carry.npz", state / "job.json"
    todo = 0
    probability = np.zeros((patch, width), np.float32)
    weight = np.zeros((patch, width), np.float32)
    if info_path.exists() and json.loads(info_path.read_text()) == signature and out_path.exists():
        output = np.load(out_path, mmap_mode="r+")
        if carry_path.exists():
            with np.load(carry_path) as saved:
                todo, probability, weight = int(saved["next"]), saved["probability"], saved["weight"]
            log(f"resuming at tile row {todo + 1} of {len(starts)}")
    else:
        carry_path.unlink(missing_ok=True)
        output = np.lib.format.open_memmap(out_path, "w+", np.uint8, (r1 - r0, c1 - c0))
        info_path.write_text(json.dumps(signature))

    def emit(y: int, count: int) -> None:
        """Encode `count` finished image rows that start at y, like villa: divide, clip, x255, truncate."""

        top, bottom = max(y, r0), min(y + count, r1, height)
        if top >= bottom:
            return
        p, w = probability[top - y:bottom - y, c0:c1], weight[top - y:bottom - y, c0:c1]
        value = np.divide(p, w, out=np.zeros_like(p), where=w > 1e-6)
        output[top - r0:bottom - r0] = (np.clip(value, 0, 1) * 255).astype(np.uint8)

    def fetch(index: int) -> np.ndarray:
        y0 = starts[index]
        x0, x1 = rows[y0][0].x0, min(width, rows[y0][-1].x0 + patch)
        band = np.zeros((depth, patch, max(width, patch)), np.uint8)
        band[:, :min(patch, height - y0), x0:x1] = read_rows(y0, min(height, y0 + patch), x0, x1)
        return band

    with ThreadPoolExecutor(1) as reader:
        pending = reader.submit(fetch, todo) if todo < len(starts) else None
        for index in range(todo, len(starts)):
            band = pending.result()
            pending = reader.submit(fetch, index + 1) if index + 1 < len(starts) else None
            used = [b for b in rows[starts[index]] if band[:, :, b.x0:b.x0 + patch].any()]
            tiles = [band[:, :, b.x0:b.x0 + patch] for b in used]
            for block, *maps in zip(used, *(engine.probabilities(tiles) for engine in engines)):
                value = maps[0] if len(maps) == 1 else np.mean(maps, axis=0)
                area = np.s_[:block.valid_h, block.x0:block.x0 + block.valid_w]
                gain = window[:block.valid_h, :block.valid_w]
                probability[area] += value[:block.valid_h, :block.valid_w] * gain
                weight[area] += gain
            following = starts[index + 1] if index + 1 < len(starts) else height + patch
            done = min(patch, following - starts[index])
            emit(starts[index], done)
            for total in (probability, weight):
                total[:patch - done] = total[done:].copy()
                total[patch - done:] = 0
            output.flush()
            partial = state / "carry.tmp.npz"
            np.savez(partial, next=index + 1, probability=probability, weight=weight)
            os.replace(partial, carry_path)
            log(f"tile row {index + 1}/{len(starts)}: {len(used)} tiles")
    return output
