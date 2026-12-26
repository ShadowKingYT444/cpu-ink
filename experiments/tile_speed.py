"""Computing time for one tile: `python tile_speed.py <page.npz> <model file> <threads> <rounds> <out.jsonl> <engine> [engine ...]`.

<page.npz> is a KALAMOS test page (21 layers). Model: reader-v5.pt, or a flat model in villa's format (ink_9um, Argus V3; the middle layers of the page are used).
Engines: int8, fp32 (both cpu_ink); for Reader V5 also torch (as it is), torch_keep (memory setting of villa PR #2452) and torch_keep_cl (the same and channels-last weights).
One new process for each measurement, order reversed in every second round, one warm-up tile, then 2 tiles. AVX2 only: start it with
`ONEDNN_MAX_CPU_ISA=AVX2 ATEN_CPU_CAPABILITY=avx2`. This is a cleaned version of the scripts behind results/v5_tile_speed.jsonl and results/ink9_tile_speed.txt; those used other tiles.
"""
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))


def tiles(page, size, layers):
    with np.load(page) as data:
        ct = data["ct"]
    first = (ct.shape[0] - layers) // 2
    ct = ct[first:first + layers]
    return [ct[:, 100:100 + size, x:x + size] for x in (0, size // 2, size)]


def reader_v5(page, checkpoint, engine, threads):
    import torch
    from reader_v5.infer import normalise

    if engine in ("int8", "fp32"):
        from cpu_ink.reader_v5 import CpuReader

        model = CpuReader(checkpoint, mode="fast" if engine == "int8" else "exact", threads=threads)
        prepare = torch.from_numpy
    else:
        if engine != "torch":
            import ctypes

            libc = ctypes.CDLL(None)
            libc.mallopt(-4, 0)
            libc.mallopt(-1, 2**31 - 1)
        from reader_v5.network import load_reader

        torch.set_num_threads(threads)
        model, prepare = load_reader(checkpoint, "cpu"), torch.from_numpy
        if engine == "torch_keep_cl":
            for weight in model.parameters():
                if weight.dim() in (4, 5):
                    weight.data = weight.data.to(memory_format=torch.channels_last if weight.dim() == 4 else torch.channels_last_3d)

            def prepare(tile):
                return torch.from_numpy(tile).to(memory_format=torch.channels_last_3d)

    def run(tile):
        with torch.inference_mode():
            model(prepare(normalise(tile)[None, None]))

    return run, tiles(page, 384, 21)


def flat(page, checkpoint, engine, threads):
    from cpu_ink.engine import InkEngine

    model = InkEngine(checkpoint, mode="fast" if engine == "int8" else "exact", threads=threads)
    return (lambda tile: next(iter(model.probabilities([tile])))), tiles(page, model.patch, model.depth)


def worker(page, checkpoint, engine, threads):
    import torch

    v5 = torch.load(checkpoint, map_location="cpu", weights_only=True).get("format") == "reader-v5"
    run, (first, *rest) = (reader_v5 if v5 else flat)(page, checkpoint, engine, threads)
    run(first)
    wall, cpu = time.perf_counter(), time.process_time()
    for tile in rest:
        run(tile)
    wall, cpu = time.perf_counter() - wall, time.process_time() - cpu
    print(json.dumps(dict(cpu_per_tile=cpu / len(rest), wall_per_tile=wall / len(rest), peak_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)))


def main(page, checkpoint, threads, rounds, out, *engines):
    for number in range(1, int(rounds) + 1):
        for engine in engines if number % 2 else engines[::-1]:
            load = os.getloadavg()[0]
            text = subprocess.run([sys.executable, str(HERE), "worker", page, checkpoint, engine, threads], stdout=subprocess.PIPE, text=True, check=True).stdout
            row = dict(model=Path(checkpoint).name, engine=engine, isa=os.environ.get("ONEDNN_MAX_CPU_ISA", "all"), threads=int(threads), round=number, load=round(load, 1),
                       **json.loads(text.splitlines()[-1]), time=time.strftime("%FT%TZ", time.gmtime()))
            print(json.dumps(row), flush=True)
            with open(out, "a") as stream:
                stream.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]))
    else:
        main(*sys.argv[1:])
