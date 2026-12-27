"""Reader V5 (INT8) on single tiles, kept on the disk, so that many ways to lay the tiles can be compared without a new calculation.

  python v5_tiles.py PACK reader-v5.pt OUT tune|test STEP [STEP ...] [--threads 4]

PACK holds pages.json and pages/ of the KALAMOS test pages. A STEP is the distance of two tiles in pixels (192 = the 50% overlap of Reader V5). One file for each page: places of the
tiles and their logits. After a stop the same command continues; tiles that exist are not calculated again."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cpu_ink.reader_v5 import CpuReader  # noqa: E402
from reader_v5.infer import TILE, _starts, centre_layers, normalise  # noqa: E402

TUNE, TEST = ("PHerc0139", "PHerc0343P", "PHerc0009B"), ("PHerc0846B", "PHerc1447", "PHerc0841", "PHerc0306B")


def names_of(pack, part):
    pages = [p for p in json.loads((pack / "pages.json").read_text()) if p["volume"] == "first"]
    names = {s: [p["name"] for p in pages if p["scroll"] == s] for s in (TUNE if part == "tune" else TEST)}
    if part == "tune":
        names["PHerc0009B"] = names["PHerc0009B"][::2]
    return names


def layers_of(pack, name):
    with np.load(pack / "pages" / f"{name}.npz") as page:
        s = centre_layers(page["ct"][::-1])  # the text side is at the higher layers
    return np.pad(s, ((0, 0), (0, max(0, TILE - s.shape[1])), (0, max(0, TILE - s.shape[2]))), mode="reflect")


def places(shape, step):
    return [(y, x) for y in _starts(shape[0], step) for x in _starts(shape[1], step)]


def main():
    args = argparse.ArgumentParser()
    args.add_argument("pack", type=Path)
    args.add_argument("checkpoint")
    args.add_argument("out", type=Path)
    args.add_argument("part", choices=("tune", "test"))
    args.add_argument("steps", type=int, nargs="+")
    args.add_argument("--threads", type=int, default=4)
    args = args.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    reader = CpuReader(args.checkpoint, mode="fast", threads=args.threads, streams=2)
    for scroll, names in names_of(args.pack, args.part).items():
        for name in names:
            s, file, start = layers_of(args.pack, name), args.out / f"{name}.npz", time.time()
            have = {}
            if file.exists():
                with np.load(file) as old:
                    have = {tuple(p): v for p, v in zip(old["place"].tolist(), old["logit"])}
            todo = [p for p in dict.fromkeys(p for step in args.steps for p in places(s.shape[1:], step)) if p not in have]
            todo = [(y, x) for y, x in todo if s[:, y : y + TILE, x : x + TILE].any()]
            for i in range(0, len(todo), 8):
                group = todo[i : i + 8]
                x_in = np.stack([normalise(s[:, y : y + TILE, x : x + TILE]) for y, x in group])[:, None]
                logit = reader(torch.from_numpy(x_in))[0].numpy().reshape(len(group), TILE, TILE)
                have.update(zip(group, logit.astype(np.float16)))
            if todo:
                part = file.with_suffix(".part")
                with open(part, "wb") as stream:
                    np.savez(stream, place=np.array(list(have)), logit=np.stack(list(have.values())))
                os.replace(part, file)
                print(scroll, name, len(todo), "new tiles", f"{(time.time() - start) / len(todo):.2f} s for a tile", flush=True)


if __name__ == "__main__":
    main()
