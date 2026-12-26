"""Reader V5 on a CPU: its author's own command line, only the network runs in OpenVINO.

    python -m cpu_ink.reader_v5 read-sv --sv segment.zarr --ckpt reader-v5.pt --out ink.png [--mode exact|fast] [--threads N] [--restart]
    python -m cpu_ink.reader_v5 read-tifxyz --tifxyz mesh/ --zarr https://.../scan.zarr --ckpt ... --out ink.png [the same options]

The options of this program can stand anywhere. All others (--passes, --direction, --scale, --view, ...) go to Reader V5 unchanged; `read-sv --help` shows them. The code of Reader V5
(github.com/DomRusso2/reader-v5, MIT) must be installed, and the weights (CC BY-NC 4.0) come from its author's page; neither is in this package.
Finished tiles are kept in `<out>.partial/`. After an interruption the same command continues; the tiles are removed at the end.
Another number of threads or streams changes the rounding of the map a little (at most 3 of 255 grey levels in our tests).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .engine import MODES, RANGES_DIR, cache_dir, cpu_options, graph_path, save

TILE_FILE = re.compile(r"[0-9a-f]{32}\.(npy|\d+)")  # finished tiles, and half-written ones (process number)


def focus_along_depth(self, x):
    """The author's AutoFocus.forward without the 5D grid_sample, which OpenVINO does not have.

    The focus only shifts samples in depth, so the same result is a linear interpolation between two layers.
    """

    import torch

    offset, side = self.offset_and_side(x)
    depth = x.shape[2]
    z = (self.z_out.view(1, -1, 1, 1) + offset.float() + 0.5 * (depth - 1)).clamp(0, depth - 1)
    below = z.floor().clamp(0, depth - 2)
    share = (z - below).unsqueeze(1)
    index = below.long().unsqueeze(1)
    x = x.float()
    return torch.gather(x, 2, index) * (1 - share) + torch.gather(x, 2, index + 1) * share, offset, side


def convert(checkpoint: Path, target: Path, tile: int) -> None:
    import openvino as ov
    import torch
    from reader_v5.network import LAYERS, AutoFocus, load_reader

    model, original = load_reader(checkpoint, "cpu"), AutoFocus.forward
    AutoFocus.forward = focus_along_depth
    try:
        with torch.no_grad():
            program = torch.export.export(model, (torch.zeros(1, 1, LAYERS, tile, tile),), strict=False)
    finally:
        AutoFocus.forward = original
    graph = ov.convert_model(program)
    graph.reshape([1, 1, LAYERS, tile, tile])
    save(graph, target)


class CpuReader:
    """Stands in for the torch model: `reader(x)` gives (ink logits, focus offset), `reader.side(x)` the layer-order score."""

    def __init__(self, checkpoint: str | Path, *, mode: str = "fast", threads: int = 0, streams: int = 1, state: Path | None = None) -> None:
        import openvino as ov
        from reader_v5 import infer

        self.checkpoint, self.state, self.torch_model, self.reused = Path(checkpoint), state, None, 0
        self.threads = threads = threads or os.cpu_count() or 1
        streams = min(streams, threads)
        with open(checkpoint, "rb") as stream:
            self.key = hashlib.file_digest(stream, "sha256").hexdigest()[:16]
        self.signature = f"{self.key} {mode}"
        graph = graph_path(f"{self.key}_{infer.TILE}")
        if not graph.exists():
            print("first start with these weights: converting them once")
            with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as worker:  # a process of its own gives all its memory back
                worker.submit(convert, self.checkpoint, graph, infer.TILE).result()
        core = ov.Core()
        model = core.read_model(graph)
        if mode == "fast":
            from .int8 import apply_int8

            ranges = RANGES_DIR / f"{self.key}.json"
            if not ranges.exists():
                raise SystemExit("no INT8 ranges for this checkpoint; use --mode exact")
            self.signature += " " + hashlib.sha256(ranges.read_bytes()).hexdigest()
            model = apply_int8(model, json.loads(ranges.read_text()))
        prepared = {"CACHE_DIR": str(cache_dir() / "openvino")}  # saves about 8 s of computing time at each start
        compiled = core.compile_model(model, "CPU", cpu_options(threads, streams) | prepared)
        self.requests = [compiled.create_infer_request() for _ in range(streams)]
        self.shape = (2, *compiled.output(0).shape[1:])  # ink and focus offset of one tile
        if state:
            state.mkdir(parents=True, exist_ok=True)

    def _saved(self, tile: np.ndarray) -> Path | None:
        """The name comes from weights, mode, INT8 ranges and all input values, so a tile of another scan or of other settings is never used."""
        return self.state / f"{hashlib.sha256(self.signature.encode() + tile.tobytes()).hexdigest()[:32]}.npy" if self.state else None

    def _load(self, path: Path | None):
        """A finished tile of an interrupted run, or None. A damaged file counts as not finished."""
        try:
            value = np.load(path) if path and path.exists() else None
        except (ValueError, EOFError, OSError):
            return None
        if value is None or value.shape != self.shape:
            return None
        if not self.reused:
            print("continuing: finished tiles of the interrupted run are used")
        self.reused += 1
        return value

    def __call__(self, x):
        import torch

        self.torch_model = None  # only needed for the layer order, before the first tile
        batch = x.numpy()
        result: list = [None] * len(batch)
        running: list = []

        def finish():
            index, path, request = running.pop(0)
            request.wait()
            result[index] = np.stack([request.get_output_tensor(k).data[0].copy() for k in (0, 1)])
            if path:
                partial = path.with_suffix(f".{os.getpid()}")
                with open(partial, "wb") as stream:
                    np.save(stream, result[index])
                os.replace(partial, path)
            return request

        free = list(self.requests)
        for index in range(len(batch)):
            path = self._saved(batch[index])
            result[index] = self._load(path)
            if result[index] is not None:
                continue
            request = free.pop() if free else finish()
            request.start_async({0: batch[index:index + 1]})
            running.append((index, path, request))
        while running:
            finish()
        both = np.stack(result)
        return torch.from_numpy(both[:, 0]), torch.from_numpy(both[:, 1])

    def side(self, x):
        """Only a few tiles per sheet, so the author's torch code does it, one tile at a time to save memory."""

        import torch

        if self.torch_model is None:
            from reader_v5.network import load_reader

            torch.set_num_threads(self.threads)
            self.torch_model = load_reader(self.checkpoint, "cpu")
        return torch.cat([self.torch_model.side(tile) for tile in x.split(1)])


def clear(state: Path) -> None:
    """Remove the tiles that this program wrote, and the folder if nothing else is in it."""
    if state.is_dir():
        for file in state.iterdir():
            if TILE_FILE.fullmatch(file.name):
                file.unlink()
        if not any(state.iterdir()):
            state.rmdir()


def main(argv=None) -> int:
    from reader_v5 import cli

    argv = sys.argv[1:] if argv is None else list(argv)
    parser = argparse.ArgumentParser(prog="cpu_ink.reader_v5", usage="python -m cpu_ink.reader_v5 read-sv|read-tifxyz [options of Reader V5] [options]", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter, add_help=False, allow_abbrev=False)
    parser.add_argument("--mode", choices=MODES, default="fast", help="exact: FP32, same map as Reader V5 within rounding. fast: INT8 (default)")
    parser.add_argument("--threads", type=int, default=0, help="default: all cores")
    parser.add_argument("--streams", type=int, default=1, help="tiles at the same time; a little faster, but each one needs about 1 GB more memory (default: 1)")
    parser.add_argument("--restart", action="store_true", help="forget the finished tiles of an interrupted run")
    if argv[:1] in (["-h"], ["--help"]):
        parser.print_help()
        return 0
    args, rest = parser.parse_known_args(argv)
    if not rest or rest[0] not in ("read-sv", "read-tifxyz"):
        parser.error("give read-sv or read-tifxyz with its options, for example: read-sv --sv segment.zarr --ckpt reader-v5.pt --out ink.png")
    command, *rest = rest
    original_read, original_load = cli.read, cli.load_reader

    def read(options, stacks, ok):
        """The author's `read` gets the options after his own parser has read them, so every way to write them works."""
        out = Path(options.out)
        state = out.with_name(out.name + ".partial")
        if args.restart:
            clear(state)
        readers = []

        def load(checkpoint, device):
            readers.append(CpuReader(checkpoint, mode=args.mode, threads=args.threads, streams=args.streams, state=state))
            return readers[-1]

        cli.load_reader = load
        result = original_read(options, stacks, ok)
        if readers[-1].reused:
            print(f"{readers[-1].reused} tiles came from the interrupted run")
        clear(state)
        return result

    cli.read = read
    try:
        cli.main([command, "--batch-size", str(args.streams), *rest, "--device", "cpu"])
    finally:
        cli.read, cli.load_reader = original_read, original_load
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
