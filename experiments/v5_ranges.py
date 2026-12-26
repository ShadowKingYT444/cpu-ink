"""Makes the INT8 ranges of Reader V5 again (cpu_ink/ranges/f0b95b10be83ffdf.json): `python v5_ranges.py <folder with page files> <reader-v5.pt> <out.json>`.

The page files are the KALAMOS training pages of PHerc0139, PHerc0343P and PHerc0009B, first volume (`*_old.npz`, 21 layers). 64 random tiles with papyrus in at least half of
the area; 16 in the given layer order, then 16 reversed, and so on. Labels are not read. About 20 minutes of computing time, 2 threads.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cpu_ink.engine import graph_path  # noqa: E402
from cpu_ink.int8 import collect_ranges  # noqa: E402
from cpu_ink.reader_v5 import CpuReader  # noqa: E402
from reader_v5.infer import TILE, normalise  # noqa: E402

SCROLLS, COUNT = ("PHerc0139", "PHerc0343P", "PHerc0009B"), 64


def tiles(files, rng):
    made = 0
    while made < COUNT:
        with np.load(files[rng.integers(len(files))]) as page:
            ct = page["ct"]
        assert ct.shape[0] == 21
        y, x = (int(rng.integers(0, size - TILE + 1)) for size in ct.shape[1:])
        tile = ct[:, y:y + TILE, x:x + TILE]
        if (tile.max(0) > 0).mean() < 0.5:
            continue
        yield normalise(tile[::-1].copy() if (made // 16) % 2 else tile)[None, None]
        made += 1


if __name__ == "__main__":
    import openvino as ov

    folder, checkpoint, out = sys.argv[1:]
    files = [file for scroll in SCROLLS for file in sorted(Path(folder).glob(f"{scroll}_*_old.npz"))]
    print(len(files), "pages")
    key = CpuReader(checkpoint, mode="exact", threads=2).key  # converts the network if that was not done before
    ranges = collect_ranges(ov.Core().read_model(graph_path(f"{key}_{TILE}")), tiles(files, np.random.default_rng(0)), threads=2)
    Path(out).write_text(json.dumps(ranges))
    print("wrote", out, len(ranges), "layers")
