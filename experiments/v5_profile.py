"""Where does the time of one tile go? OpenVINO's own profiler, one thread, one tile of random numbers.

  python v5_profile.py OUT.json NAME [graph.xml ranges.json]      adds one entry; graph and ranges of an older version can be given
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np
import openvino as ov

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cpu_ink import int8  # noqa: E402
from cpu_ink.engine import RANGES_DIR, cpu_options, graph_path  # noqa: E402

KEY = "f0b95b10be83ffdf"
KINDS = {"Reorder": "copies between memory orders", "Split": "copies between memory orders", "VariadicSplit": "copies between memory orders", "Convolution": "convolutions",
         "MVN": "normalisation, activations, sums", "Subgraph": "normalisation, activations, sums", "ReduceMean": "normalisation, activations, sums", "ReduceL2": "normalisation, activations, sums"}

out, name, *old = sys.argv[1:]
if old:  # version 87b1f9f also had the convolutions along the depth in its list
    source = Path(int8.__file__).read_text().replace("looks_along_depth, reads_pooled_depth)", "reads_pooled_depth)")
    exec(compile(source, int8.__file__, "exec"), int8.__dict__)
model = ov.Core().read_model(old[0] if old else graph_path(f"{KEY}_384"))
model = int8.apply_int8(model, json.loads(Path(old[1] if old else RANGES_DIR / f"{KEY}.json").read_text()))
request = ov.Core().compile_model(model, "CPU", cpu_options(1, 1) | {"PERF_COUNT": True}).create_infer_request()
x = np.random.default_rng(0).normal(size=(1, 1, 21, 384, 384)).astype(np.float32)
runs = []
for _ in range(4):
    request.infer({0: x})
    seconds = collections.Counter()
    for step in request.get_profiling_info():
        kind = "INT8 convolutions" if step.node_type == "Convolution" and step.exec_type.endswith("I8") else "FP32 convolutions" if step.node_type == "Convolution" else KINDS.get(step.node_type, "other")
        seconds[kind] += step.cpu_time.total_seconds()
    runs.append(seconds)
table = {kind: round(float(np.median([r[kind] for r in runs[1:]])), 3) for kind in runs[0]}
result = json.loads(Path(out).read_text()) if Path(out).exists() else {}
result[name] = table
Path(out).write_text(json.dumps(result, indent=1))
print(name, table, "sum", round(sum(table.values()), 2))
