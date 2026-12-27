"""Wall time of whole Reader V5 commands on one page. The rule for the table is in RULES.md.

    python v5_wall.py <page.npz> <reader-v5.pt> <work folder> <out.jsonl> --rounds 3 --cells 4:author,torch1,torch4,exact,int8 2:author,torch1,exact,int8 [--busy 2]

Commands: author = the author's command as it is (6 tiles per batch); torch1 and torch4 = the same with 1 or 4 tiles per batch and the memory setting of villa PR #2452 (freed memory is kept);
exact and int8 = cpu_ink; int8_old = another version of cpu_ink, whose folder and cache folder are in the variables OLD_CPU_INK and OLD_CPU_INK_CACHE. Every run is a new process. The converted network and OpenVINO's cache are already there. Rounds 1, 3, ... go through the cells in the given order,
rounds 2, 4, ... in the reverse order. --busy N: N other programs that only count run at the same time, without a fixed core.
One JSON line for each run. The same command again only makes the runs that are missing or do not count. Peak memory is the largest resident memory of the process.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
TICKS = os.sysconf("SC_CLK_TCK")
QUIET = 0.25  # cores that other programs may use on average; other runs do not count


def author(command, rest):
    """The author's command line in this process, on a CPU."""
    if command != "author":
        import ctypes

        libc = ctypes.CDLL(None)
        libc.mallopt(-4, 0)
        libc.mallopt(-1, 2**31 - 1)
    import torch
    from reader_v5 import cli

    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    cli.main([*rest, "--device", "cpu", *([] if command == "author" else ["--batch-size", command[-1]])])


def machine_seconds():
    """Computing time of the whole machine since its start."""
    values = [int(v) for v in open("/proc/stat").readline().split()[1:9]]
    return (sum(values) - values[3] - values[4]) / TICKS


def main():
    import zarr

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("page", "checkpoint", "work", "out"):
        parser.add_argument(name, type=lambda path: Path(path).resolve())
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--cells", nargs="+", required=True, metavar="THREADS:COMMAND,...")
    parser.add_argument("--busy", type=int, default=0)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    volume = args.work / f"{args.page.stem}.zarr"
    if not volume.exists():
        zarr.save_array(str(volume), np.load(args.page)["ct"])
    instructions = os.environ.get("ONEDNN_MAX_CPU_ISA", "all")
    rows = [json.loads(line) for line in open(args.out)] if args.out.exists() else []
    done = {(r["round"], r["threads"], r["command"], r["busy_programs"]) for r in rows
            if r["ok"] and (r["page"], r["instructions"]) == (args.page.stem, instructions) and (r["busy_programs"] or r["other_busy_cores"] <= QUIET)}
    plan = [(int(cell.split(":")[0]), command) for cell in args.cells for command in cell.split(":")[1].split(",")]
    for number in range(1, args.rounds + 1):
        for threads, name in plan if number % 2 else plan[::-1]:
            if (number, threads, name, args.busy) in done:
                continue
            rest = ["read-sv", "--sv", str(volume), "--ckpt", str(args.checkpoint), "--out", str(args.work / f"{name}_{threads}.png"), "--direction", "reverse"]
            if name in ("exact", "int8", "int8_old"):
                command = [sys.executable, "-m", "cpu_ink.reader_v5", "--mode", "exact" if name == "exact" else "fast", "--threads", str(threads), *rest]
            else:
                command = [sys.executable, str(HERE), "author", name, *rest]
            env = {k: v for k, v in os.environ.items() if not k.endswith("_NUM_THREADS") and k != "MALLOC_ARENA_MAX"}
            package = os.environ["OLD_CPU_INK"] if name == "int8_old" else str(HERE.parents[1])
            env |= dict(OMP_NUM_THREADS=str(threads), PYTHONPATH=os.pathsep.join([package, os.environ.get("PYTHONPATH", "")]))
            if name == "int8_old":
                env["CPU_INK_CACHE"] = os.environ["OLD_CPU_INK_CACHE"]
            others = [subprocess.Popen([sys.executable, "-c", "while True: pass"]) for _ in range(args.busy)]
            try:
                time.sleep(1)
                load, start, machine = os.getloadavg()[0], time.perf_counter(), machine_seconds()
                with open(args.work / "last.log", "w") as log:
                    child = subprocess.Popen(command, env=env, stdout=log, stderr=log, cwd=args.work)
                    _, status, usage = os.wait4(child.pid, 0)
                wall, cpu = time.perf_counter() - start, usage.ru_utime + usage.ru_stime
                other = (machine_seconds() - machine - cpu) / wall
            finally:
                for process in others:
                    process.kill()
                    process.wait()
            row = dict(page=args.page.stem, instructions=instructions, round=number, threads=threads, command=name, busy_programs=args.busy, ok=status == 0, wall_s=round(wall, 2), cpu_s=round(cpu, 2), peak_gb=round(usage.ru_maxrss / 1e6, 3),
                       load_before=round(load, 2), other_busy_cores=round(other, 2), time=time.strftime("%FT%TZ", time.gmtime()))
            with open(args.out, "a") as stream:
                stream.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
            if status:
                print((args.work / "last.log").read_text()[-1500:])


if __name__ == "__main__":
    if sys.argv[1] == "author":
        author(sys.argv[2], sys.argv[3:])
    else:
        main()
