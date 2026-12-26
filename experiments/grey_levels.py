"""Largest and mean difference of two ink maps, in grey levels from 0 to 255. One JSON line for each pair.

    python grey_levels.py pages <pack folder> <folder with my maps>      # INT8 maps of v5_maps.py against the published Reader V5 maps, on the papyrus
    python grey_levels.py files <reference.png> <map.png> [map.png ...]  # maps of the command lines
"""
import json
import sys
from pathlib import Path

import numpy as np


def row(name, reference, value):
    change = np.abs(reference.astype(int) - value.astype(int))
    return dict(name=name, largest=int(change.max()), mean=round(float(change.mean()), 3), p99=int(np.percentile(change, 99)), equal_share=round(float((change == 0).mean()), 4))


def grey(path):
    return np.clip(np.round(255 / (1 + np.exp(-np.load(path) / 1000.0))), 0, 255)


def main(kind, first, *others):
    if kind == "files":
        import cv2

        reference = cv2.imread(first, cv2.IMREAD_UNCHANGED)
        rows = [row(f"{Path(first).name} {Path(other).name}", reference, cv2.imread(other, cv2.IMREAD_UNCHANGED)) for other in others]
    else:
        pack, rows = Path(first), []
        for file in sorted(Path(others[0]).glob("*.npy")):
            with np.load(pack / "pages" / file.name.replace(".npy", ".npz")) as page:
                valid = page["valid"] > 0
            rows.append(row(file.stem, grey(pack / "maps" / "reader_v5" / file.name)[valid], grey(file)[valid]))
    for r in rows:
        print(json.dumps(r))


if __name__ == "__main__":
    main(*sys.argv[1:])
