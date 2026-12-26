"""Figures from the stored maps and results.

    python figures.py ink9 <maps folder> <crops folder> <output folder>       two pictures for ink_9um
    python figures.py v5 <KALAMOS pack> <my V5 maps> <output folder>          one picture for Reader V5
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(Path(__file__).parent))
from accept import load  # noqa: E402

INK, SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DIVERGING = LinearSegmentedColormap.from_list("d", ["#257de0", "#efefef", "#dc3c3d"])
WINDOWS = {"1447_w058_2944_1472": "PHerc 1447, w058 (1)", "1447_w058_3008_2240": "PHerc 1447, w058 (2)", "1447_w058_2944_3008": "PHerc 1447, w058 (3)",
           "1447_w060_768_3008": "PHerc 1447, w060 (1)", "1447_w060_2816_2240": "PHerc 1447, w060 (2)", "1447_w060_2816_1472": "PHerc 1447, w060 (3)"}
SEEN = {"0841_w00": "PHerc 0841, w00", "0841_ag1": "PHerc 0841, ag1", "0841_ag2": "PHerc 0841, ag2", "0009b": "PHerc 0009B", "0500p2_-1": "PHerc 0500P2"}
CREDIT = "CT: Vesuvius Challenge open data, CC BY-NC 4.0"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.edgecolor": AXIS, "xtick.color": SOFT, "ytick.color": INK})


def shrink(a, step):
    h, w = (s // step * step for s in a.shape)
    return a[:h, :w].reshape(h // step, step, w // step, step).mean((1, 3))


def panel(axis, picture, title=None, **style):
    shown = axis.imshow(picture, **style)
    axis.set(xticks=[], yticks=[])
    for side in axis.spines.values():
        side.set_visible(False)
    if title:
        axis.set_title(title, fontsize=10)
    return shown


def note(axis, change):
    axis.text(0.98, 0.02, f"mean |change| {np.abs(change).mean():.3f}\n99% below {np.percentile(np.abs(change), 99):.3f}", transform=axis.transAxes,
              ha="right", va="bottom", fontsize=7.5, bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2))


def ct_style(ct):
    seen = ct[ct > 0]
    return dict(cmap="gray", vmin=np.percentile(seen, 1), vmax=np.percentile(seen, 99))


def ink9_maps(folder, crops, out, segs=("1447_w058_3008_2240", "1447_w058_2944_1472", "1447_w060_2816_1472", "1447_w060_768_3008")):
    figure, axes = plt.subplots(len(segs), 4, figsize=(11, 2.75 * len(segs) + 0.7), gridspec_kw=dict(wspace=0.03, hspace=0.06))
    for number, (row, seg) in enumerate(zip(axes, segs)):
        with np.load(crops / f"crop_{seg}.npz") as crop:
            ct = crop["ct"][8].astype(np.float32)
        base, fast = (np.load(folder / f"{tag}_{seg}_0.npy").astype(np.float32) / 65535 for tag in ("fp32", "int8d"))
        titles = ("CT, middle layer", "baseline: FP32", "fast mode: INT8", "fast - baseline") if number == 0 else [None] * 4
        panel(row[0], shrink(ct, 2), titles[0], **ct_style(ct))
        panel(row[1], shrink(base, 2), titles[1], cmap="gray", vmin=0, vmax=1)
        panel(row[2], shrink(fast, 2), titles[2], cmap="gray", vmin=0, vmax=1)
        shown = panel(row[3], shrink(fast - base, 2), titles[3], cmap=DIVERGING, vmin=-0.2, vmax=0.2)
        row[0].set_ylabel(WINDOWS[seg], fontsize=9)
        note(row[3], fast - base)
    figure.colorbar(shown, ax=axes, fraction=0.02, pad=0.015, aspect=30, ticks=[-0.2, -0.1, 0, 0.1, 0.2]).outline.set_visible(False)
    figure.text(0.125, 0.075, "ink_9um seed42. Windows of 768 x 768 px (6.6 mm). Both probability columns use the same scale, 0 to 1.\n" + CREDIT,
                fontsize=7.5, color=SOFT, va="top")
    figure.savefig(out / "ink9_maps.png", dpi=110, bbox_inches="tight")


def ink9_change(folder, out):
    table = load(folder / "acc.jsonl")
    figure, axis = plt.subplots(figsize=(8.2, 5.0))
    rows = [*WINDOWS, None, *SEEN]
    y = {seg: -i for i, seg in enumerate(rows) if seg}
    axis.axvline(0, color=AXIS, lw=1)
    axis.axvline(-0.03, color=SOFT, lw=1, ls=(0, (4, 3)))
    axis.text(-0.03, 0.75, " limit for one window", color=SOFT, fontsize=8, ha="left")
    for tag, label, color, marker, offset in (("int8d", "INT8, shipped version", "#257de0", "o", 0.14), ("int8c", "INT8, first try", "#f47230", "s", -0.14)):
        points = [(table[tag, s, r]["ap"] - table["fp32", s, r]["ap"], y[s] + offset) for s in y for r in (0, 1) if (tag, s, r) in table and ("fp32", s, r) in table]
        axis.scatter(*zip(*points), s=58, color=color, marker=marker, edgecolor="white", linewidth=1.5, label=label, zorder=3)
    axis.set_yticks(list(y.values()), [(WINDOWS | SEEN)[s] for s in y])
    axis.set_ylim(-len(rows) + 0.4, 1.3)
    for group, name in ((WINDOWS, "the test"), (SEEN, "seen before int8d")):
        axis.text(1.01, np.mean([y[s] for s in group]), name, transform=axis.get_yaxis_transform(), rotation=270, va="center", color=SOFT, fontsize=8.5)
    axis.grid(axis="x", color=GRID, lw=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(length=0)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.set_xlabel("change of average precision against FP32 (ink_9um seed42)", color=SOFT)
    axis.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, frameon=False, fontsize=8.5, handletextpad=0.2)
    figure.savefig(out / "ink9_ap_change.png", dpi=150, bbox_inches="tight")


def v5(pack, mine, out):
    """For each scroll the page with the most labelled ink pixels (a fixed rule, not a choice by eye). The mirrored pages are not turned back."""
    probability = lambda file: 1 / (1 + np.exp(-np.load(file).astype(np.float32) / 1000))
    pages = [p for p in json.loads((pack / "pages.json").read_text()) if p["volume"] == "first"]
    chosen = [max((p for p in pages if p["scroll"] == s), key=lambda p: p["ink"]) for s in ("PHerc0841", "PHerc1447", "PHerc0306B", "PHerc0846B")]
    size = 1024
    heights = [min(size, p["shape"][0]) / size for p in chosen]
    figure, axes = plt.subplots(4, 5, figsize=(13.5, 2.72 * sum(heights) + 0.9), gridspec_kw=dict(wspace=0.03, hspace=0.06, height_ratios=heights))
    for number, (row, page) in enumerate(zip(axes, chosen)):
        with np.load(pack / "pages" / f"{page['name']}.npz") as data:
            ct, label, valid = data["ct"][10].astype(np.float32), data["label"], data["valid"] > 0
        ink = np.pad((label == 2).astype(np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))  # the window of 1024 px with the most labelled ink
        h, w = (min(size, s) for s in ct.shape)
        total = ink[h::32, w::32] - ink[:-h:32, w::32] - ink[h::32, :-w:32] + ink[:-h:32, :-w:32]
        y, x = (32 * int(i) for i in np.unravel_index(total.argmax(), total.shape))
        cut = np.s_[y:y + h, x:x + w]
        base, fast = (np.where(valid, probability(f), 0)[cut] for f in (pack / "maps/reader_v5" / f"{page['name']}.npy", mine / f"{page['name']}.npy"))
        titles = ("CT, middle layer", "label", "Reader V5, published (FP32)", "Reader V5, INT8 on a CPU", "INT8 - published") if number == 0 else [None] * 5
        square = lambda a, fill: np.pad(shrink(a, 2), ((0, 0), (0, (size - w) // 2)), constant_values=fill)
        panel(row[0], square(ct[cut], np.nan), titles[0], **ct_style(ct[cut]))
        panel(row[1], square(np.choose(label[cut], (0.5, 0.0, 1.0)), np.nan), titles[1], cmap="gray", vmin=0, vmax=1)
        panel(row[2], square(base, np.nan), titles[2], cmap="gray", vmin=0, vmax=1)
        panel(row[3], square(fast, np.nan), titles[3], cmap="gray", vmin=0, vmax=1)
        shown = panel(row[4], square(fast - base, np.nan), titles[4], cmap=DIVERGING, vmin=-0.2, vmax=0.2)
        row[0].set_ylabel(page["scroll"].replace("PHerc", "PHerc "), fontsize=9)
        note(row[4], (fast - base)[valid[cut]])
    figure.colorbar(shown, ax=axes, fraction=0.016, pad=0.012, aspect=36, ticks=[-0.2, -0.1, 0, 0.1, 0.2]).outline.set_visible(False)
    figure.text(0.125, 0.09, "For each scroll: the page with the most labelled ink, and there the 1024 x 1024 px with the most ink. Label: white = ink, black = blank, grey = no label. "
                "Both maps use the same scale, 0 to 1.\nPages and published maps: AndreasHad (KALAMOS). Labels: Youssef Nader (1447), Jeff Chen (0306B, 0846B); for 0841 the ink map of a finer scan. "
                "Model: Domenico Russo.\n" + CREDIT,
                fontsize=7.5, color=SOFT, va="top")
    figure.savefig(out / "v5_maps.png", dpi=110, bbox_inches="tight")


if __name__ == "__main__":
    kind, *folders = sys.argv[1:]
    folders = [Path(f) for f in folders]
    if kind == "ink9":
        ink9_maps(*folders)
        ink9_change(folders[0], folders[2])
    else:
        v5(*folders)
