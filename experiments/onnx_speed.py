"""Speed of four versions of ink_9um on one CPU, tile by tile:

    python onnx_speed.py <surface volume.zarr> <ink_9um checkpoint.pth> <ink-9um-int8.onnx> <threads> <tiles> <repeats>

- the INT8 file that vesuvius-lite publishes (huggingface.co/archie-fox/vesuvius-lite-onnx, `ink-9um-int8.onnx`), in ONNX Runtime;
- an FP32 ONNX file, exported here from the checkpoint, in ONNX Runtime;
- the same network in OpenVINO, FP32 and INT8, as cpu_ink uses it.
Tiles of 256 px, the fixed size of the published file. The program vesuvius-lite itself does not run here.
Needs villa's `vesuvius` package, onnx, onnxscript and onnxruntime.
"""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cpu_ink.calibrate import sample_tiles  # noqa: E402
from cpu_ink.cli import Volume  # noqa: E402
from cpu_ink.engine import RANGES_DIR, InkEngine, cpu_options, graph_path, load_checkpoint, normalize  # noqa: E402
from cpu_ink.int8 import apply_int8  # noqa: E402

SHAPE = (1, 1, 17, 256, 256)


def onnx_session(file, threads):
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = threads, 1
    session = onnxruntime.InferenceSession(str(file), options, providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    return lambda x: session.run(None, {name: x})[0]


def openvino_session(graph, ranges, threads):
    import openvino as ov

    core = ov.Core()
    model = core.read_model(graph)
    model.reshape(list(SHAPE))
    model = apply_int8(model, ranges) if ranges else model
    compiled = core.compile_model(model, "CPU", cpu_options(threads, 1))
    return lambda x: compiled(x)[0].copy()


def main():
    import torch

    volume, checkpoint, published, *numbers = sys.argv[1:]
    threads, count, repeats = map(int, numbers)
    rng = np.random.default_rng(0)
    tiles = [normalize(t)[None, None] for t in sample_tiles(Volume(volume, "0", layer_start=None, layer_end=None, depth=17), 256, count, rng)]
    key = InkEngine(checkpoint, threads=threads).key  # converts the weights at the first start
    graph, ranges = graph_path(key), json.loads((RANGES_DIR / f"{key}.json").read_text())
    with tempfile.TemporaryDirectory() as folder, torch.no_grad():
        file = Path(folder) / "fp32.onnx"
        torch.onnx.export(load_checkpoint(Path(checkpoint)).model.cpu().eval(), (torch.zeros(SHAPE),), str(file), dynamo=True, opset_version=18)
        run = {"published INT8, ONNX Runtime": onnx_session(published, threads), "FP32, ONNX Runtime": onnx_session(file, threads),
               "FP32, OpenVINO": openvino_session(graph, None, threads), "INT8, OpenVINO": openvino_session(graph, ranges, threads)}
    maps = {name: np.stack([1 / (1 + np.exp(-f(x).astype(np.float64))) for x in tiles]) for name, f in run.items()}  # also the warm-up
    wall, cpu = {name: [] for name in run}, {name: [] for name in run}
    for _ in range(repeats):
        for name in rng.permutation(list(run)):
            a, b = time.perf_counter(), time.process_time()
            for x in tiles:
                run[name](x)
            wall[name].append(1e3 * (time.perf_counter() - a) / len(tiles))
            cpu[name].append(1e3 * (time.process_time() - b) / len(tiles))
    for name in run:
        change = np.abs(maps[name] - maps["FP32, OpenVINO"])
        print(f"{name:29s} CPU ms per tile {np.median(cpu[name]):5.0f} ({min(cpu[name]):.0f} to {max(cpu[name]):.0f}), wall {np.median(wall[name]):5.0f}, "
              f"change of the probability: mean {change.mean():.4f}, largest {change.max():.3f}; load {os.getloadavg()[0]:.1f}")


if __name__ == "__main__":
    main()
