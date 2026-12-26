"""Makes a small example: the piece of sheet w058 of PHerc. 1447 that shows a few clear letters (5.5 x 9.7 mm), as a mesh in example_letters/.

The mesh is public (Vesuvius Challenge open data, CC BY-NC 4.0, 1.1 MB). Only this piece is cut out; the CT is read online by the ink command.
"""
import io
import json
import urllib.request
from pathlib import Path

import tifffile

BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/"
MESH = BUCKET + "segments/20260928183143-w058/mesh/20260928183143-on-20250521151220-8.64um.tifxyz/"
SCAN = BUCKET + "volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr"
ROWS, COLUMNS = slice(150, 182), slice(97, 153)  # mesh points; one point stands for 20 pixels

folder = Path("example_letters")
folder.mkdir(exist_ok=True)
low, high = [], []
for axis in "xyz":
    with urllib.request.urlopen(f"{MESH}{axis}.tif") as answer:
        part = tifffile.imread(io.BytesIO(answer.read()))[ROWS, COLUMNS]
    tifffile.imwrite(folder / f"{axis}.tif", part)
    low.append(float(part[part > 0].min()))
    high.append(float(part.max()))
with urllib.request.urlopen(MESH + "meta.json") as answer:
    meta = json.load(answer)
(folder / "meta.json").write_text(json.dumps(meta | {"bbox": [low, high]}))
print(f"{folder}/ is ready: 640 x 1120 px. Now read it:\n")
print(f"python -m cpu_ink.reader_v5 read-tifxyz --tifxyz {folder} --zarr {SCAN} --ckpt reader-v5.pt --out letters.png")
