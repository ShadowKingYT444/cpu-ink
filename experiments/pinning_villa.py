"""The same question as pinning.py, for the OpenVINO backend of villa PR #2453: `python pinning_villa.py <ink_9um checkpoint> <threads> <rounds> <out.jsonl>`.

It uses the options of that backend (LATENCY hint, limited number of threads), with and without ENABLE_CPU_PINNING = False, on random input, 4 tiles per batch, FP32 and INT8.
Needs villa's vesuvius package. The sum of the output shows that both settings give the same values.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cpu_ink.engine import InkEngine, graph_path, ranges_path  # noqa: E402
from cpu_ink.int8 import apply_int8  # noqa: E402

BATCH, CALLS = 4, 6

if __name__ == "__main__":
    import openvino as ov

    checkpoint, threads, rounds, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    engine, core, compiled = InkEngine(checkpoint, threads=1), ov.Core(), {}
    x = np.random.default_rng(0).normal(size=(BATCH, 1, engine.depth, engine.patch, engine.patch)).astype(np.float32)
    for network in ("fp32", "int8"):
        for pinned in (True, False):
            model = core.read_model(graph_path(engine.key))
            model.reshape(list(x.shape))
            if network == "int8":
                model = apply_int8(model, json.loads(ranges_path(engine.key).read_text()))
            options = {"INFERENCE_PRECISION_HINT": "f32", "PERFORMANCE_HINT": "LATENCY", "INFERENCE_NUM_THREADS": threads}
            compiled[network, pinned] = core.compile_model(model, "CPU", options | ({} if pinned else {"ENABLE_CPU_PINNING": False}))
            compiled[network, pinned](x)
    for number in range(1, rounds + 1):
        for busy in (False, True):
            other = subprocess.Popen(["taskset", "-c", "0", sys.executable, "-c", "while True: pass"]) if busy else None
            time.sleep(0.5)
            load = os.getloadavg()[0]
            for (network, pinned), run in list(compiled.items())[:: 1 if number % 2 else -1]:
                start = time.perf_counter()
                for _ in range(CALLS):
                    result = run(x)[0]
                row = dict(round=number, threads=threads, network=network, core0_busy=busy, pinned=pinned, load=round(load, 2),
                           ms_per_tile=round(1e3 * (time.perf_counter() - start) / CALLS / BATCH, 1), output_sum=float(np.abs(result).sum()))
                print(row, flush=True)
                with open(out, "a") as stream:
                    stream.write(json.dumps(row) + "\n")
            if other:
                other.kill()
                other.wait()
