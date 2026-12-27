"""Tables from v5_wall.jsonl, by the rule in RULES.md: `python v5_wall_table.py <v5_wall.jsonl>`. One table for each page, instruction set and number of busy programs."""
import json
import statistics
import sys
from collections import defaultdict

NAMES = {"author": "author's command as it is (6 tiles per batch)", "torch1": "PyTorch, 1 tile per batch", "torch4": "PyTorch, 4 tiles per batch",
         "exact": "cpu-ink `--mode exact` (FP32)", "int8_old": "cpu-ink, INT8, first version", "int8": "**cpu-ink, INT8**"}
AREA = {"PHerc0846B_HL-20261118030001-0_old": 0.632, "PHerc0841_20260220213127-w00__0_old": 2.069}  # cm2
QUIET = 0.25  # more computing time of other programs than this (in cores) means: the run does not count as quiet

every = [{"table": "", "page": next(iter(AREA)), "instructions": "all"} | r for r in map(json.loads, open(sys.argv[1])) if r["ok"]]
key = lambda r: (r["table"], r["busy_programs"], r["page"] != next(iter(AREA)), r["instructions"], r["page"])  # noqa: E731
for table, busy, _, instructions, page in sorted(set(map(key, every))):
    rows = [r for r in every if (r["table"], r["busy_programs"], r["instructions"], r["page"]) == (table, busy, instructions, page)]
    area = AREA[page]
    cells = defaultdict(dict)
    for r in rows:
        if busy or r["other_busy_cores"] <= QUIET:
            cells[r["threads"], r["command"]][r["round"]] = r
    print(f"\n{table + ': ' if table else ''}{page}, instructions: {instructions}, {busy} other busy programs\n\n| threads | command | runs | wall time, median (range) | s for 1 cm² | CPU s | peak memory | INT8 is faster by (single rounds) |\n|---|---|---|---|---|---|---|---|")
    for threads in sorted({t for t, _ in cells}, reverse=True):
        int8 = cells[threads, "int8"]
        for name, text in NAMES.items():
            runs = cells.get((threads, name))
            if not runs:
                continue
            wall = [r["wall_s"] for r in runs.values()]
            middle = statistics.median(wall)
            gain = ""
            if name != "int8":
                pairs = [runs[n]["wall_s"] / int8[n]["wall_s"] for n in runs if n in int8]
                gain = f"{middle / statistics.median(r['wall_s'] for r in int8.values()):.2f}x ({min(pairs):.2f} to {max(pairs):.2f})"
            print(f"| {threads} | {text} | {len(runs)} | {middle:.0f} s ({min(wall):.0f} to {max(wall):.0f}) | {middle / area:.0f} "
                  f"| {statistics.median(r['cpu_s'] for r in runs.values()):.0f} | {max(r['peak_gb'] for r in runs.values()):.1f} GB | {gain} |")
    left_out = 0 if busy else sum(r["other_busy_cores"] > QUIET for r in rows)
    print(f"\nOther programs used {min(r['other_busy_cores'] for r in rows):.2f} to {max(r['other_busy_cores'] for r in rows):.2f} cores"
          + (f"; {left_out} runs left out" if left_out else ""))
