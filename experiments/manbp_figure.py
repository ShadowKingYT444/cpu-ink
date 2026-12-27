"""figures/manbp_maps.png: the Reader V5 maps (INT8) of the 11 flat sheets of PHercMANBp at one scale.  python manbp_figure.py FOLDER_WITH_MAPS OUT.png"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

Image.MAX_IMAGE_PIXELS = None
ORDER = "20251217234605-w2 20251217233843-w1 20251218010446-w0 20251218211706-w3 20251218212128-w4 20251218212713-w5 20251220015639-w6 20251220012955-w7 20251222204911-w6 20251222223312-w7 20251219211451-w8".split()
SHRINK, WIDTH, GAP, TOP = 5, 2400, 40, 34  # one pixel of the figure is 48 µm

font = ImageFont.load_default(24)
items = []
for name in ORDER:
    a = np.array(Image.open(Path(sys.argv[1]) / f"{name}.tif"))
    rows, cols = np.where((a > 0).any(1))[0], np.where((a > 0).any(0))[0]
    a = a[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
    items.append((name, Image.fromarray(a).resize((a.shape[1] // SHRINK, a.shape[0] // SHRINK), Image.LANCZOS)))
x = y = GAP
height, place = 0, []
for name, im in items:
    if x + max(im.width, 190) > WIDTH - GAP:
        x, y, height = GAP, y + height + TOP + GAP, 0
    place.append((name, im, x, y))
    x, height = x + max(im.width, 190) + GAP, max(height, im.height)
page = Image.new("L", (WIDTH, y + height + TOP + GAP), 0)
draw = ImageDraw.Draw(page)
for name, im, x, y in place:
    draw.text((x, y), name[-2:] + (" (22 Dec)" if name.startswith("20251222") else ""), fill=255, font=font)
    page.paste(im, (x, y + TOP))
bar = round(10 / (0.0096 * SHRINK))
draw.rectangle((WIDTH - GAP - bar, page.height - 30, WIDTH - GAP, page.height - 24), fill=255)
draw.text((WIDTH - GAP - bar, page.height - 62), "1 cm", fill=255, font=font)
page.save(sys.argv[2], optimize=True)
print(page.size, Path(sys.argv[2]).stat().st_size // 1000, "kB")
