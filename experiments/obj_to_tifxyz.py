"""Makes a tifxyz mesh (x.tif, y.tif, z.tif, meta.json) from a flattened .obj of the open data, so that Reader V5 can read it.

  python experiments/obj_to_tifxyz.py URL_OR_FILE.obj OUT_FOLDER [--step 80]

The texture coordinates of these files are in voxels of the scan. One mesh point of the output stands for `step` voxels; places without a triangle get -1.
We used it for the 11 sheets of PHercMANBp (DETAILS.md, section 9)."""
import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np
import tifffile


def read_obj(source):
    points, flat, faces = [], [], []
    handle = urllib.request.urlopen(source) if source.startswith("https://") else open(source, "rb")
    with handle:
        for line in handle:
            word = line.split()
            if not word:
                continue
            if word[0] == b"v":
                points.append(word[1:4])
            elif word[0] == b"vt":
                flat.append(word[1:3])
            elif word[0] == b"f":
                if len(word) != 4:
                    raise SystemExit("only triangles are supported")
                faces.append([corner.split(b"/")[:2] for corner in word[1:4]])
    if not flat or not faces:
        raise SystemExit("this .obj has no texture coordinates or no faces")
    return np.array(points, float), np.array(flat, float), np.array(faces, int) - 1


def to_grid(points, flat, faces, step):
    corner, place = points[faces[:, :, 0]], flat[faces[:, :, 1]] / step
    width, height = (flat.max(0) / step).astype(int) + 2
    grid = np.full((height, width, 3), -1.0)
    a, b = place[:, 1] - place[:, 0], place[:, 2] - place[:, 0]
    det = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    low, high = np.ceil(place.min(1) - 1e-9).astype(int), np.floor(place.max(1) + 1e-9).astype(int)
    for i in np.where((high >= low).all(1) & (det != 0))[0]:
        for y in range(max(low[i, 1], 0), high[i, 1] + 1):
            for x in range(max(low[i, 0], 0), high[i, 0] + 1):
                q = np.array([x, y]) - place[i, 0]
                u, v = (q[0] * b[i, 1] - q[1] * b[i, 0]) / det[i], (a[i, 0] * q[1] - a[i, 1] * q[0]) / det[i]
                if u >= -1e-6 and v >= -1e-6 and u + v <= 1 + 1e-6:
                    grid[y, x] = corner[i, 0] + u * (corner[i, 1] - corner[i, 0]) + v * (corner[i, 2] - corner[i, 0])
    return grid


def main():
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("source")
    args.add_argument("folder", type=Path)
    args.add_argument("--step", type=float, default=80)
    args = args.parse_args()
    grid = to_grid(*read_obj(args.source), args.step)
    ok = grid[..., 0] > 0
    args.folder.mkdir(parents=True, exist_ok=True)
    for k, axis in enumerate("xyz"):
        tifffile.imwrite(args.folder / f"{axis}.tif", grid[..., k].astype(np.float32))
    box = [grid[ok].min(0).tolist(), grid[ok].max(0).tolist()]
    (args.folder / "meta.json").write_text(json.dumps({"format": "tifxyz", "scale": [1 / args.step] * 2, "bbox": box, "type": "seg", "uuid": args.folder.name}))
    print(f"{args.folder}: {grid.shape[0]} x {grid.shape[1]} points, {ok.mean():.0%} with papyrus")


if __name__ == "__main__":
    main()
