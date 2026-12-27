"""Figure: where the time of one tile goes, from results/v5_profile.json. `python profile_figure.py v5_profile.json out.png`"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, SOFT = "#191919", "#666666"
PARTS = {"copies between memory orders": "#f47230", "INT8 convolutions": "#257de0", "normalisation, activations, sums": "#00b894", "other": "#c2c2c2"}
data = json.load(open(sys.argv[1]))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK})
figure, axis = plt.subplots(figsize=(8.2, 2.35), dpi=200)
for y, (key, label) in enumerate((("released version, AVX512 + VNNI", "before"), ("this version, AVX512 + VNNI", "now"))):
    row = data[key]
    row = {part: row.get(part, 0) + (row["FP32 convolutions"] if part == "other" else 0) for part in PARTS}
    left = 0
    for part, color in PARTS.items():
        axis.barh(y, row[part], left=left, height=0.46, color=color, edgecolor="white", linewidth=1.5, label=part.replace("other", "FP32 convolutions and other") if y == 0 else None)
        if row[part] > 0.25:
            axis.text(left + row[part] / 2, y, f"{row[part]:.1f}", ha="center", va="center", color="white" if part == "INT8 convolutions" else INK)
        left += row[part]
    axis.text(left + 0.08, y, f"{left:.1f} s", va="center", fontweight="bold")
    axis.text(-0.08, y, label, va="center", ha="right")
axis.set(xlim=(0, 8.8), ylim=(1.5, -0.5), yticks=[], xticks=[])
for side in axis.spines.values():
    side.set_visible(False)
axis.set_title("Computing time for one tile of Reader V5 in INT8 (seconds, 1 thread, AVX512 + VNNI)", loc="left", fontsize=10, x=-0.115)
axis.legend(loc="upper left", bbox_to_anchor=(-0.125, 0.02), ncols=4, frameon=False, fontsize=8, handlelength=0.9, handleheight=0.9, columnspacing=1.2, labelcolor=SOFT)
figure.subplots_adjust(left=0.115, right=0.99, top=0.88, bottom=0.14)
figure.savefig(sys.argv[2])
