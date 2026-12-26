"""Reader V5, INT8 against the published FP32 maps, on the KALAMOS test pages: `python v5_score.py <pack folder> <folder with my maps> [out.json]`.

Rule, fixed before the run: mean AP change over the four scrolls >= -0.005, no scroll below -0.01, blank papyrus called ink at 80% recall at
most +0.5 points on the mean. For each scroll all labelled pixels of its pages count together; the mean counts each scroll once.
The 95% intervals draw pages again (2,000 times, the same draw for both maps). PHerc1447 has only two pages, there it is blocks of 640 px.
Many pages come from the same sheet (PHerc0306B: 14 pages from 1 segment), so they are not independent and these intervals are too narrow.
"""
import json
import sys
from pathlib import Path

import numpy as np

SCROLLS = ("PHerc0841", "PHerc1447", "PHerc0306B", "PHerc0846B")
NOTE = ("fp32 = the published Reader V5 maps, int8 = this work. Layer order: the plan said 'forward'. The equality check of our FP32 map with the published map "
        "of one page, before any INT8 map and without labels, showed that these pages need 'reverse'. All INT8 maps use 'reverse'.")
KEYS, DRAWS, TOP, BLOCK = ("ap", "auc", "blank80"), 2000, 9999, 640


def scores(ink, blank):
    """AP, AUC and blank called ink at 80% recall for each row of counts per value (highest value first)."""
    tp, fp = np.cumsum(ink, 1), np.cumsum(blank, 1)
    total, empty = tp[:, -1:], fp[:, -1:]
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=tp + fp > 0)
    ap = (ink * precision).sum(1) / total[:, 0]
    auc = 1 - (ink * (fp - blank / 2)).sum(1) / total[:, 0] / empty[:, 0]
    at = (tp >= 0.8 * total).argmax(1)
    return np.stack([ap, auc, fp[np.arange(len(fp)), at] / empty[:, 0]])


def counts(value, ink, unit):
    """Counts per unit and logit (stored as whole thousandths), highest logit first."""
    index = TOP - np.clip(value.astype(np.int64), -TOP, TOP)
    size = 2 * TOP + 1
    return [np.bincount(unit[m] * size + index[m], minlength=(unit.max() + 1) * size).reshape(-1, size).astype(np.float64) for m in (ink, ~ink)]


def main():
    pack, mine = Path(sys.argv[1]), Path(sys.argv[2])
    pages = [p for p in json.loads((pack / "pages.json").read_text()) if p["scroll"] in SCROLLS and p["volume"] == "first"]
    result, drawn, rng = {}, [], np.random.default_rng(0)
    for scroll in SCROLLS:
        names = [p["name"] for p in pages if p["scroll"] == scroll]
        ready = [n for n in names if (mine / f"{n}.npy").exists()]
        if not ready:
            continue
        ink, unit, value = [], [], ([], [])
        for number, name in enumerate(ready):
            with np.load(pack / "pages" / f"{name}.npz") as page:
                label, valid = page["label"], page["valid"] > 0
            y, x = np.nonzero(label)
            ink.append(label[y, x] == 2)
            unit.append(number * 1000 + (y // BLOCK * 30 + x // BLOCK if len(names) < 3 else np.zeros_like(y)))
            value[0].append(np.load(pack / "maps" / "reader_v5" / f"{name}.npy")[y, x])
            value[1].append(np.where(valid, np.load(mine / f"{name}.npy"), -TOP)[y, x])  # the published maps are empty outside the papyrus too
        page_of = np.concatenate([np.full(len(i), n) for n, i in enumerate(ink)])
        ink, unit = np.concatenate(ink), np.unique(np.concatenate(unit), return_inverse=True)[1]
        units = int(unit.max()) + 1
        weight = np.concatenate([np.ones((1, units)), rng.multinomial(units, np.full(units, 1 / units), DRAWS)])
        both = []
        for v in value:
            table = counts(np.concatenate(v), ink, unit)
            both.append(np.concatenate([scores(*(part @ t for t in table)) for part in np.array_split(weight, 41)], 1))
        old, new = both
        drawn.append(new - old)
        low, high = np.nanpercentile(drawn[-1][:, 1:], (2.5, 97.5), axis=1)
        single = {}
        for number, name in enumerate(ready):  # information only: single pages, if they have both kinds of label
            at = page_of == number
            if 0 < ink[at].sum() < at.sum():
                a, b = (scores(*counts(np.concatenate(v)[at], ink[at], np.zeros(at.sum(), int)))[:, 0] for v in value)
                single[name] = dict(ink_share=float(ink[at].mean())) | {k: [float(a[i]), float(b[i])] for i, k in enumerate(KEYS)}
        r = result[scroll] = dict(pages=len(ready), of=len(names), units=units, megapixel=len(ink) / 1e6, ink_share=float(ink.mean()), single_pages=single) | {
            k: dict(fp32=float(old[i, 0]), int8=float(new[i, 0]), change=float(new[i, 0] - old[i, 0]), ci=[float(low[i]), float(high[i])])
            for i, k in enumerate(KEYS)}
        print(f"{scroll:11s} {len(ready)}/{len(names)} pages  " + "  ".join(
            f"{k} {r[k]['fp32']:.4f} -> {r[k]['int8']:.4f} ({r[k]['change']:+.4f}, {r[k]['ci'][0]:+.4f} to {r[k]['ci'][1]:+.4f})" for k in KEYS))
    mean = np.mean(drawn, axis=0)
    low, high = np.nanpercentile(mean[:, 1:], (2.5, 97.5), axis=1)
    complete = len(result) == len(SCROLLS) and all(r["pages"] == r["of"] for r in result.values())
    passed = bool(mean[0, 0] >= -0.005 and min(d[0, 0] for d in drawn) >= -0.01 and mean[2, 0] <= 0.005)
    result["mean over scrolls"] = {k: dict(change=float(mean[i, 0]), ci=[float(low[i]), float(high[i])]) for i, k in enumerate(KEYS)}
    changes = [v["ap"][1] - v["ap"][0] for s in SCROLLS if s in result for v in result[s]["single_pages"].values()]
    print(f"single pages with ink: {len(changes)}, AP change {min(changes):+.4f} to {max(changes):+.4f}, mean {np.mean(changes):+.4f}")
    result["note"] = NOTE
    result["rule"] = ("PASS" if passed else "FAIL") if complete else "incomplete"
    print("mean over scrolls  " + "  ".join(f"{k} {mean[i, 0]:+.4f} ({low[i]:+.4f} to {high[i]:+.4f})" for i, k in enumerate(KEYS)), " rule:", result["rule"])
    if len(sys.argv) > 3:
        Path(sys.argv[3]).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
