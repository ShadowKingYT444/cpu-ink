"""Does it help if OpenVINO ties its threads to fixed processor cores? `python pinning.py <page.npz> <reader-v5.pt> <out.jsonl> <rounds>`.

One process for each measurement: Reader V5 INT8, one tile at a time, 3 tiles of a real page after one warm-up tile. With "busy" a second program keeps core 0 busy.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))


def worker(page, checkpoint, threads, pinned):
    import hashlib

    import numpy as np
    import openvino as ov
    import torch
    from reader_v5.infer import normalise

    from cpu_ink.reader_v5 import CpuReader

    original = ov.Core.compile_model
    ov.Core.compile_model = lambda self, model, device, options: original(self, model, device, options | {"ENABLE_CPU_PINNING": pinned})
    reader = CpuReader(checkpoint, mode="fast", threads=threads)
    ct = np.load(page)["ct"]
    tiles = [torch.from_numpy(normalise(ct[:, 100:484, x:x + 384])[None, None]) for x in (0, 192, 384, 576)]
    reader(tiles[0])
    wall, cpu = time.perf_counter(), time.process_time()
    out = [reader(tile)[0].numpy() for tile in tiles[1:]]
    wall, cpu = time.perf_counter() - wall, time.process_time() - cpu
    print(json.dumps(dict(wall_s_per_tile=round(wall / 3, 2), cpu_s_per_tile=round(cpu / 3, 2), maps=hashlib.sha256(np.stack(out).tobytes()).hexdigest()[:16])))


def main(page, checkpoint, out, rounds):
    plan = [(threads, busy, pinned) for threads in (4, 2, 1) for busy in (False, True) for pinned in (True, False)]
    for number in range(int(rounds)):
        for threads, busy, pinned in plan if number % 2 == 0 else plan[::-1]:
            other = subprocess.Popen(["taskset", "-c", "0", sys.executable, "-c", "while True: pass"]) if busy else None
            try:
                load = os.getloadavg()[0]
                text = subprocess.run([sys.executable, str(HERE), "worker", page, checkpoint, str(threads), str(int(pinned))], capture_output=True, text=True, check=True).stdout
            finally:
                if other:
                    other.kill()
                    other.wait()
            row = dict(round=number + 1, threads=threads, core0_busy=busy, pinned=pinned, load_before=round(load, 2), **json.loads(text.splitlines()[-1]))
            with open(out, "a") as stream:
                stream.write(json.dumps(row) + "\n")
            print(row, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5] == "1")
    else:
        main(*sys.argv[1:])
