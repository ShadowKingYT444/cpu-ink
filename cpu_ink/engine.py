"""Checkpoint -> OpenVINO graph -> per-tile probabilities, for the villa flat ink models."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
from collections import deque
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

# OpenVINO's converter otherwise starts a telemetry subprocess.
sys.modules.setdefault("openvino_telemetry", None)

RANGES_DIR = Path(__file__).with_name("ranges")
MODES = ("exact", "fast")


def cache_dir() -> Path:
    return Path(os.environ.get("CPU_INK_CACHE", Path.home() / ".cache" / "cpu_ink"))


def graph_path(name: str) -> Path:
    """Place of a converted FP32 network. Raise the number when `convert` here or in reader_v5.py changes, so that no old file is used."""
    return cache_dir() / f"{name}_fp32_v1.xml"


def ranges_path(key: str) -> Path | None:
    """INT8 ranges of a checkpoint: your own (made by cpu_ink.calibrate) before the ones of this package."""
    return next((path for path in (cache_dir() / f"{key}_ranges.json", RANGES_DIR / f"{key}.json") if path.exists()), None)


def cpu_options(threads: int, streams: int) -> dict:
    """OpenVINO normally ties its threads to fixed cores. Then one other busy program on one of these cores makes everything wait, so it is off."""
    return {"INFERENCE_PRECISION_HINT": "f32", "NUM_STREAMS": streams, "INFERENCE_NUM_THREADS": threads, "ENABLE_CPU_PINNING": False}


def load_checkpoint(checkpoint: Path):
    """villa's loader. Reader V4 names a training loss that villa main does not know; inference does not use the loss, so in that
    case only this entry is replaced, in a temporary copy."""

    import torch
    from vesuvius.ink_detection.inference.infer import configure_single_model

    with contextlib.redirect_stdout(io.StringIO()):
        try:
            return configure_single_model(checkpoint, amp_dtype="default")
        except ValueError as error:
            if "loss" not in str(error).lower():
                raise
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        payload["config"]["loss"] = {"bce_label_smoothing": 0.5, "dice_label_smoothing": 0.0}
        with tempfile.TemporaryDirectory() as folder:
            patched = Path(folder) / checkpoint.name
            torch.save(payload, patched)
            return configure_single_model(patched, amp_dtype="default")


def convert(checkpoint: Path, target: Path) -> None:
    """Write the FP32 graph. torch.export works on current torch, where torch.jit.trace is gone."""

    import openvino as ov
    import torch

    configured = load_checkpoint(checkpoint)
    if configured.preprocessing != "tifxyz_robust":
        raise ValueError(f"only robust_mad checkpoints are supported, got {configured.preprocessing!r}")
    shape = (1, configured.input_depth, configured.patch_size, configured.patch_size)
    with torch.no_grad():
        program = torch.export.export(
            configured.model.cpu().eval(), (torch.zeros(2, *shape),),
            dynamic_shapes=({0: torch.export.Dim("batch", min=1, max=64)},), strict=False,
        )
    model = ov.convert_model(program)
    model.set_rt_info(configured.patch_size, "cpu_ink_patch")
    model.set_rt_info(configured.input_depth, "cpu_ink_depth")
    save(model, target)


def save(model, target: Path) -> None:
    import openvino as ov

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{os.getpid()}_{target.name}")
    ov.save_model(model, temporary, compress_to_fp16=False)
    os.replace(temporary.with_suffix(".bin"), target.with_suffix(".bin"))
    os.replace(temporary, target)


def normalize(tile: np.ndarray) -> np.ndarray:
    """villa's per-tile robust-MAD normalisation of one uint8 [Z,Y,X] tile."""

    from vesuvius.ink_detection.inference.infer import normalize_flat_patch

    return normalize_flat_patch(tile.astype(np.float32), "tifxyz_robust")


class InkEngine:
    """One checkpoint, compiled for the CPU.

    mode="exact": FP32, equal to villa within 1/255. mode="fast": INT8 convolutions, an approximation (see README).
    """

    def __init__(self, checkpoint: str | Path, *, mode: str = "exact", threads: int = 0,
                 calibration: Iterable[np.ndarray] | None = None) -> None:
        import openvino as ov

        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        checkpoint = Path(checkpoint)
        digest = hashlib.sha256()
        with open(checkpoint, "rb") as stream:
            while block := stream.read(1 << 24):
                digest.update(block)
        self.key = digest.hexdigest()[:16]
        self.mode = mode
        self.threads = int(threads) or os.cpu_count() or 1
        graph = graph_path(self.key)
        if not graph.exists():
            convert(checkpoint, graph)
        core = ov.Core()
        model = core.read_model(graph)
        self.patch = int(model.get_rt_info("cpu_ink_patch").value)
        self.depth = int(model.get_rt_info("cpu_ink_depth").value)
        model.reshape([1, 1, self.depth, self.patch, self.patch])
        self.ranges = None
        if mode == "fast":
            from .int8 import apply_int8

            self.ranges = self._ranges(model, calibration)
            model = apply_int8(model, self.ranges)
        # One tile per stream: small tiles fit the cache better than one large batch split over threads.
        self.compiled = core.compile_model(model, "CPU", cpu_options(self.threads, self.threads))

    def _ranges(self, model, calibration) -> dict[str, list[float]]:
        """New ranges from the given CT tiles, which replace older ones of this user; without tiles the stored ranges."""

        if calibration is None:
            if path := ranges_path(self.key):
                return json.loads(path.read_text())
            raise ValueError(
                "no INT8 ranges for this checkpoint; run `python -m cpu_ink.calibrate <checkpoint> <surface volume>` first, or use --mode exact"
            )
        from .int8 import collect_ranges

        ranges = collect_ranges(model, (normalize(tile)[None, None] for tile in calibration), threads=self.threads)
        local = cache_dir() / f"{self.key}_ranges.json"
        partial = local.with_suffix(f".{os.getpid()}")
        partial.write_text(json.dumps(ranges))
        os.replace(partial, local)
        return ranges

    def probabilities(self, tiles: Iterable[np.ndarray]) -> Iterator[np.ndarray]:
        """Yield one [Y,X] float32 probability map per uint8 [Z,Y,X] tile, in input order."""

        free = [self.compiled.create_infer_request() for _ in range(self.threads + 1)]
        running: deque = deque()

        def finish():
            request = running.popleft()
            request.wait()
            logits = request.get_output_tensor(0).data[0, 0].astype(np.float32)
            free.append(request)
            return 1.0 / (1.0 + np.exp(-logits))

        for tile in tiles:
            if not free:
                yield finish()
            request = free.pop()
            request.start_async({0: normalize(tile)[None, None]})
            running.append(request)
        while running:
            yield finish()
