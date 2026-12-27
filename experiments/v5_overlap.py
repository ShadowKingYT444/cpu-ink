"""How much accuracy does less overlap of the tiles cost? Uses the tiles of v5_tiles.py. Rule 6 in RULES.md.

  python v5_overlap.py tune PACK TILES [OUT.json]                 all candidates against the 50% grid, both INT8
  python v5_overlap.py test PACK TILES CANDIDATE [OUT.json]       one candidate against the published FP32 maps; CANDIDATE is a name of the first table, for example step288 or adaptive0.3
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from v5_score import BLOCK, DRAWS, TOP, counts, scores  # noqa: E402
from v5_tiles import layers_of, names_of, places  # noqa: E402
from reader_v5.infer import LAYERS, TILE, _window  # noqa: E402

FIXED, LEVELS, SHARE = (256, 288, 336, 384), (0.2, 0.3, 0.5), 0.001
WINDOW = _window()


class Page:
    def __init__(self, pack, tiles, name):
        s = layers_of(pack, name)
        self.shape, self.papyrus = s.shape[1:], s[LAYERS // 2] > 0
        self.some = lambda p: s[:, p[0] : p[0] + TILE, p[1] : p[1] + TILE].any()
        with np.load(tiles / f"{name}.npz") as file:
            self.p = {tuple(k): 1 / (1 + np.exp(-v.astype(np.float32))) for k, v in zip(file["place"].tolist(), file["logit"])}
        with np.load(pack / "pages" / f"{name}.npz") as page:
            self.label, self.valid = page["label"], page["valid"] > 0

    def grid(self, step):
        return [p for p in places(self.shape, step) if self.some(p)]

    def map(self, chosen):
        """The author's way to put tiles together: mean of the probabilities, weighted with his window."""
        ink, weight = np.zeros(self.shape, np.float32), np.zeros(self.shape, np.float32)
        for y, x in chosen:
            ink[y : y + TILE, x : x + TILE] += self.p[y, x] * WINDOW
            weight[y : y + TILE, x : x + TILE] += WINDOW
        return ink / np.maximum(weight, 1e-6)

    def tiles(self, candidate):
        if candidate.startswith("step"):
            return self.grid(int(candidate[4:]))
        level, first = float(candidate[8:]), self.grid(384)
        ink = (self.map(first) > level) & self.papyrus

        def busy(p):
            at = np.s_[p[0] : p[0] + TILE, p[1] : p[1] + TILE]
            return ink[at].sum() > SHARE * max(1, self.papyrus[at].sum())

        return first + [p for p in self.grid(192) if p not in set(first) and busy(p)]


def stored(p, shape):
    p = np.clip(p[: shape[0], : shape[1]], 1e-6, 1 - 1e-6)
    return (1000 * np.log(p / (1 - p))).round().astype(np.int16)


def compare(pages, old, new, units):
    """Change of AP, AUC and blank called ink at 80% recall over all labelled pixels, with an interval from new draws of the units"""
    rng = np.random.default_rng(0)
    ink = np.concatenate([page.label[page.label > 0] == 2 for page in pages])
    unit = np.unique(np.concatenate(units), return_inverse=True)[1]
    n = int(unit.max()) + 1
    weight = np.concatenate([np.ones((1, n)), rng.multinomial(n, np.full(n, 1 / n), DRAWS)])
    both = []
    for maps in (old, new):
        value = np.concatenate([np.where(page.valid, m, -TOP)[page.label > 0] for page, m in zip(pages, maps)])
        table = counts(value, ink, unit)
        both.append(np.concatenate([scores(*(part @ t for t in table)) for part in np.array_split(weight, 41)], 1))
    return both


def main():
    part, pack, tiles = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    rest = sys.argv[4:]
    candidates = [f"step{s}" for s in FIXED] + [f"adaptive{t}" for t in LEVELS] if part == "tune" else [rest.pop(0)]
    result, changes = {c: {} for c in candidates}, {c: [] for c in candidates}
    for scroll, names in names_of(pack, part).items():
        pages = [Page(pack, tiles, name) for name in names]
        units = [i * 1000 + (y // BLOCK * 30 + x // BLOCK if len(names) < 3 else np.zeros_like(y)) for i, page in enumerate(pages) for y, x in [np.nonzero(page.label)]]
        full = [len(page.grid(192)) for page in pages]
        if part == "tune":
            old = [stored(page.map(page.grid(192)), page.label.shape) for page in pages]
        else:
            old = [np.load(pack / "maps" / "reader_v5" / f"{name}.npy") for name in names]
        for c in candidates:
            chosen = [page.tiles(c) for page in pages]
            new = [stored(page.map(t), page.label.shape) for page, t in zip(pages, chosen)]
            a, b = compare(pages, old, new, units)
            changes[c].append(b - a)
            low, high = np.nanpercentile((b - a)[:, 1:], (2.5, 97.5), axis=1)
            used = [len(t) for t in chosen]
            r = result[c][scroll] = dict(pages=len(pages), tiles=sum(used), tiles_50=sum(full)) | {
                k: dict(old=float(a[i, 0]), new=float(b[i, 0]), change=float(b[i, 0] - a[i, 0]), ci=[float(low[i]), float(high[i])]) for i, k in enumerate(("ap", "auc", "blank80"))}
            print(f"{c:12s} {scroll:11s} tiles {r['tiles']}/{r['tiles_50']} ({r['tiles_50'] / r['tiles']:.2f}x fewer)  " + "  ".join(
                f"{k} {r[k]['old']:.4f} -> {r[k]['new']:.4f} ({r[k]['change']:+.4f}, {r[k]['ci'][0]:+.4f} to {r[k]['ci'][1]:+.4f})" for k in ("ap", "auc", "blank80")), flush=True)
    for c in candidates:
        mean = np.mean(changes[c], axis=0)
        low, high = np.nanpercentile(mean[:, 1:], (2.5, 97.5), axis=1)
        used, full = (sum(r[k] for r in result[c].values()) for k in ("tiles", "tiles_50"))
        worst = min(d[0, 0] for d in changes[c])
        ok = mean[0, 0] >= -0.002 and worst >= -0.005 if part == "tune" else mean[0, 0] >= -0.005 and worst >= -0.01 and mean[2, 0] <= 0.005
        result[c]["mean over scrolls"] = dict(tiles=used, tiles_50=full, worst_ap=float(worst), rule="PASS" if ok else "FAIL") | {
            k: dict(change=float(mean[i, 0]), ci=[float(low[i]), float(high[i])]) for i, k in enumerate(("ap", "auc", "blank80"))}
        print(f"{c:12s} MEAN  {full / used:.2f}x fewer tiles  AP {mean[0, 0]:+.4f} ({low[0]:+.4f} to {high[0]:+.4f}), worst scroll {worst:+.4f}  AUC {mean[1, 0]:+.4f}  blank80 {mean[2, 0]:+.4f}  {'PASS' if ok else 'FAIL'}")
    if rest:
        Path(rest[0]).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
