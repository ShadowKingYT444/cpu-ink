"""INT8 maps of Reader V5 for the KALAMOS test pages: `python v5_maps.py <pack folder> <reader-v5.pt> <output folder> [page name ...]`.

Without page names: all 33 pages of the test. One file for each page (logit x 1000, int16); a page that already has its file is left out.
Uses 2 threads and 2 tiles at the same time, like the run in results/v5_int8_pages.jsonl. Then run v5_score.py.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cpu_ink.reader_v5 import CpuReader  # noqa: E402
from reader_v5.infer import read_slab  # noqa: E402

SCROLLS = ("PHerc0846B", "PHerc0306B", "PHerc1447", "PHerc0841")

if __name__ == "__main__":
    pack, checkpoint, out, *names = sys.argv[1:]
    pack, out = Path(pack), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    names = names or [p["name"] for p in json.loads((pack / "pages.json").read_text()) if p["scroll"] in SCROLLS and p["volume"] == "first"]
    reader = CpuReader(checkpoint, mode="fast", threads=2, streams=2)
    for name in names:
        if (out / f"{name}.npy").exists():
            continue
        start = time.time()
        with np.load(pack / "pages" / f"{name}.npz") as page:
            ink, _ = read_slab(reader, page["ct"], reverse=True, batch_size=2, device="cpu")  # the text side is at the higher layers
        ink = np.clip(ink, 1e-6, 1 - 1e-6)
        with open(out / f"{name}.part", "wb") as stream:
            np.save(stream, (1000 * np.log(ink / (1 - ink))).round().astype(np.int16))
        os.replace(out / f"{name}.part", out / f"{name}.npy")
        print(name, f"{time.time() - start:.0f} s", flush=True)
