"""Non-inferiority test for `fast` variants: `python accept.py acc.jsonl seed|1447|unseen <reference tag> <variant tag> [more variant tags]`.

Rule (fixed before the results): mean AP change over windows >= -0.005, lower limit of the paired 95% t interval >= -0.01, and no
window loses more than 0.03 AP. The unit is the window. `0841_w00` and `0841_ag1` show partly the same sheet, so a second line
counts them as one unit (their mean).
"""
import json
import sys

import numpy as np
from scipy import stats

PAIR = ("0841_w00", "0841_ag1")
HELD_OUT = (*PAIR, "0841_ag2", "0009b", "0500p2_-1")
TRAINING = ("0139_w016", "1667_w029", "0814_46527", "paris4_w00", "n0139_w035", "n0139_w044")
WINDOWS = HELD_OUT + TRAINING
# Windows of the two scrolls that no tested model trained on.
W1447 = tuple(f"1447_{w}" for w in ("w058_2944_1472", "w058_3008_2240", "w058_2944_3008", "w060_768_3008", "w060_2816_2240", "w060_2816_1472"))
W0841 = (*PAIR, "0841_ag2")
SHEETS = (PAIR, ("0841_ag2",), W1447[:3], W1447[3:])
GROUPS = {
    "seed": (("held out", HELD_OUT, (PAIR, *((s,) for s in HELD_OUT[2:]))), ("training scrolls", TRAINING, ()),
             ("all windows", WINDOWS, (PAIR, *((s,) for s in WINDOWS[2:])))),
    "1447": (("PHerc1447", W1447, SHEETS[2:]),),
    "unseen": (("PHerc0841", W0841, ()), ("PHerc1447", W1447, ()), ("all unseen windows", W0841 + W1447, SHEETS)),
}


def load(path):
    rows = (json.loads(line) for line in open(path))
    return {(r["tag"], r["seg"], r["rev"]): r for r in rows}


def interval(d):
    d = np.asarray(d, float)
    if len(d) < 2:
        return float("nan"), float("nan")
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean() - half, d.mean() + half


def verdict(d):
    return "PASS" if np.mean(d) >= -0.005 and interval(d)[0] >= -0.01 and min(d) >= -0.03 else "FAIL"


def line(name, d, complete, extra=""):
    low, high = interval(d)
    print(f"  {name:28s} n={len(d):2d} dAP mean {np.mean(d):+.4f} CI [{low:+.4f}, {high:+.4f}] worst {min(d):+.4f} "
          f"{verdict(d) if complete else '(incomplete)'}{extra}")


def main():
    path, rule, reference, *variants = sys.argv[1:]
    table, groups = load(path), GROUPS[rule]
    windows = groups[-1][1]
    for tag in variants:
        change = {}
        for seg in windows:
            for rev in (0, 1):  # one stored depth direction for each window; both runs must use it
                a, b = table.get((reference, seg, rev)), table.get((tag, seg, rev))
                if a and b:
                    change[seg] = {k: b[k] - a[k] for k in ("ap", "auc", "dice", "fp80")} | {"fp_from": a["fp80"], "cpu": a["cpu"] / b["cpu"], "from": a["ap"]}
        missing = [s for s in windows if s not in change]
        print(f"\n{tag} against {reference}: {len(change)} of {len(windows)} windows" + (f", missing {missing}" if missing else ""))
        for name, group, units in groups:
            segs = [s for s in group if s in change]
            if not segs:
                continue
            complete = len(segs) == len(group)
            mean = {k: np.mean([change[s][k] for s in segs]) for k in ("auc", "dice", "fp80", "fp_from")}
            line(name, [change[s]["ap"] for s in segs], complete,
                 f" | dAUC {mean['auc']:+.4f} dDice {mean['dice']:+.4f} | blank called ink at 80% recall {100 * mean['fp_from']:.2f}% {100 * mean['fp80']:+.2f} points | CPU ratio {np.median([change[s]['cpu'] for s in segs]):.2f}")
            if units and complete:
                line("  one value for each sheet", [np.mean([change[s]["ap"] for s in unit]) for unit in units], complete)
        for seg in change:
            print(f"    {seg:20s} AP {change[seg]['from']:.4f} -> {change[seg]['from'] + change[seg]['ap']:.4f} ({change[seg]['ap']:+.4f})"
                  f"  blank called ink {100 * change[seg]['fp_from']:.2f}% ({100 * change[seg]['fp80']:+.2f} points)")


if __name__ == "__main__":
    main()
