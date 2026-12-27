"""Rule 7: does the network without memory-layout changes give the same map? One network at a time, to save memory.

  python v5_same_map.py PACK OUT.npz [released graph.xml old_ranges.json]      6 tiles of tuning pages; prints CPU seconds for one tile with one thread
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import openvino as ov

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cpu_ink import int8  # noqa: E402
from cpu_ink.engine import RANGES_DIR, cpu_options, graph_path  # noqa: E402
from reader_v5.infer import TILE, normalise  # noqa: E402
from v5_tiles import layers_of, names_of  # noqa: E402

KEY = "f0b95b10be83ffdf"
pack, out, *old = sys.argv[1:]
tiles = []
for names in names_of(Path(pack), "tune").values():
    for name in names[2:4]:
        s = layers_of(Path(pack), name)
        tiles.append(normalise(s[:, 384 : 384 + TILE, 576 : 576 + TILE])[None, None])
ranges = json.loads(Path(old[1] if old else RANGES_DIR / f"{KEY}.json").read_text())
if old:  # the released network also had the convolutions along the depth in its list
    source = Path(int8.__file__).read_text().replace("looks_along_depth, reads_pooled_depth)", "reads_pooled_depth)")
    exec(compile(source, int8.__file__, "exec"), int8.__dict__)
result = {}
for mode in ("exact", "fast"):
    model = ov.Core().read_model(old[0] if old else graph_path(f"{KEY}_384"))
    if mode == "fast":
        model = int8.apply_int8(model, ranges)
    request = ov.Core().compile_model(model, "CPU", cpu_options(1, 1)).create_infer_request()
    request.infer({0: tiles[0]})
    maps, start = [], time.process_time()
    for tile in tiles:
        request.infer({0: tile})
        maps.append(1 / (1 + np.exp(-request.get_output_tensor(0).data[0, 0].astype(np.float64))))
    print(mode, f"{(time.process_time() - start) / len(tiles):.2f} CPU s for a tile", flush=True)
    result[mode] = np.stack(maps).astype(np.float32)
    del request, model
np.savez(out, **result)
