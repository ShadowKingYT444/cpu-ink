# Details

The rules and the history are in `RULES.md`, the raw numbers in `results/` (list in section 10). Our cloud machine was replaced during the work, so there are two machines:

| name in this text | processor | used for |
|---|---|---|
| **new machine** | Intel Xeon 2.10 GHz, 4 cores, AVX512, VNNI and AMX, 260 MB of cache | where the text says so, in sections 1, 2, 3, 6 and 7 |
| **old machine** | Intel Xeon 2.80 GHz, 4 cores, AVX512 and VNNI | everything else |

Both have 16 GB of memory, torch 2.16.0 and OpenVINO 2026.5.1, with Python 3.12 or 3.14. PyTorch is 1.9 times faster on the new machine with 2 and 4 threads, and 1.3 times with 1 thread. So times of the two machines must not be mixed.

There are three versions of the converted network of Reader V5:

| name in this text | what is different | name in the raw files |
|---|---|---|
| **first version** | has the copies between memory orders that section 6 explains | `int8_old` in the files of the new machine, `int8` or `fast` in those of the old machine |
| **version in between** | no copies, but the largest layers used only one thread | `int8` in `v5_wall_superseded.jsonl` |
| **version of today** | no copies, all threads; this package | `int8` in `v5_wall.jsonl` |

## 1. Whole command, quiet machine

One full page, PHerc0846B, 704 x 1024 px, 15 tiles, 0.63 cm². The rule for this table is in `RULES.md`. New machine, but with AMX turned off for all programs (`ONEDNN_MAX_CPU_ISA=AVX512_CORE_VNNI`),
because normal computers do not have it. Other programs used at most 0.03 cores during each run.

| threads | command | runs | wall time, median (range) | s for 1 cm² | CPU s | peak memory | INT8 is faster by (single rounds) |
|---|---|---|---|---|---|---|---|
| 4 | author's command as it is (6 tiles per batch) | 3 | 86 s (81 to 92) | 137 | 306 | 6.3 GB | 3.06x (2.99 to 3.20) |
| 4 | PyTorch, 1 tile per batch | 3 | 73 s (55 to 75) | 115 | 256 | 2.2 GB | 2.58x (2.05 to 2.67) |
| 4 | PyTorch, 4 tiles per batch | 3 | 67 s (59 to 86) | 105 | 239 | 6.5 GB | 2.37x (2.20 to 3.05) |
| 4 | cpu-ink `--mode exact` (FP32) | 3 | 51 s (49 to 55) | 81 | 176 | 2.0 GB | 1.82x (1.78 to 1.94) |
| 4 | cpu-ink, INT8, first version | 3 | 37 s (34 to 41) | 58 | 128 | 1.9 GB | 1.31x (1.28 to 1.45) |
| 4 | **cpu-ink, INT8** | 3 | 28 s (27 to 29) | 45 | 93 | 1.9 GB |  |
| 2 | PyTorch, 1 tile per batch | 3 | 104 s (103 to 106) | 165 | 203 | 2.3 GB | 2.36x (2.32 to 2.39) |
| 2 | PyTorch, 4 tiles per batch | 3 | 103 s (98 to 116) | 163 | 202 | 6.5 GB | 2.33x (2.25 to 2.60) |
| 2 | cpu-ink `--mode exact` (FP32) | 3 | 86 s (84 to 88) | 136 | 165 | 2.0 GB | 1.94x (1.90 to 1.96) |
| 2 | cpu-ink, INT8, first version | 3 | 64 s (64 to 64) | 101 | 122 | 1.9 GB | 1.45x (1.43 to 1.47) |
| 2 | **cpu-ink, INT8** | 3 | 44 s (44 to 45) | 70 | 83 | 1.8 GB |  |
| 1 | PyTorch, 1 tile per batch | 2 | 202 s (190 to 215) | 320 | 203 | 2.3 GB | 2.47x (2.31 to 2.62) |
| 1 | PyTorch, 4 tiles per batch | 2 | 207 s (206 to 209) | 328 | 207 | 6.7 GB | 2.53x (2.51 to 2.54) |
| 1 | **cpu-ink, INT8** | 2 | 82 s (82 to 82) | 130 | 83 | 1.8 GB |  |

- **PyTorch varied much with 4 threads** (55 to 86 s), and it became slower from round to round; cpu-ink stayed at 27 to 29 s. We had made two other tables on the same machine 1 to 3 hours before, with the same PyTorch commands
  (`results/v5_wall_superseded.jsonl`; one of them was stopped after 15 runs, `RULES.md` tells why). There PyTorch needed 53 to 62 s. **With the PyTorch runs of all three tables, INT8 is 2.0, 2.3 and 2.3 times faster** with 4, 2 and 1
  threads (1.97, 2.32 and 2.31). These are the numbers of the README. The fastest single PyTorch run of all against the slowest INT8 run: 1.8 times.
- "s for 1 cm²" is for this small page, with 24 tiles for 1 cm². A large sheet needs more, because its tiles overlap on all sides (a new tile every 192 px): up to 31 tiles for
  1 cm² with 9.36 µm for a pixel, and up to 36 with 8.64 µm. So it takes up to 1.5 times as long, for all programs. Areas without papyrus need no time.
- "PyTorch, 1 tile per batch" and "4 tiles per batch" use the memory setting of villa PR #2452: freed memory is kept, not given back after each layer. A normal user of the author's command
  does not have it.
- All commands got the layer order (`--direction reverse`). Without it, Reader V5 first tests both orders on a few tiles. cpu-ink does this step with the author's PyTorch code too,
  so INT8 does not make this part faster.
- The weights were already converted. The page was on the disk: no download and no sampling along a mesh is in these times.
- `exact` (FP32) is 1.3 times (4 threads) and 1.2 times (2 threads) faster than a well-set PyTorch in this table, and 1.1 and 1.2 times with the PyTorch runs of all three tables. It is there for checks.

**A larger page.** PHerc0841, 1536 x 1536 px, 49 tiles, 2.07 cm², the same machine and instructions:

| threads | command | runs | wall time, median (range) | s for 1 cm² | CPU s | peak memory | INT8 is faster by (single rounds) |
|---|---|---|---|---|---|---|---|
| 4 | PyTorch, 1 tile per batch | 2 | 190 s (181 to 200) | 92 | 706 | 2.4 GB | 2.32x (2.26 to 2.37) |
| 4 | PyTorch, 4 tiles per batch | 2 | 194 s (186 to 202) | 94 | 728 | 7.1 GB | 2.36x (2.32 to 2.40) |
| 4 | **cpu-ink, INT8** | 2 | 82 s (80 to 84) | 40 | 292 | 1.9 GB |  |

**With AMX.** The page of the first table, all instructions of the new machine:

| threads | command | runs | wall time, median (range) | s for 1 cm² | CPU s | peak memory | INT8 is faster by (single rounds) |
|---|---|---|---|---|---|---|---|
| 4 | PyTorch, 4 tiles per batch | 2 | 65 s (62 to 67) | 102 | 234 | 6.3 GB | 2.73x (2.63 to 2.84) |
| 4 | cpu-ink, INT8, first version | 2 | 35 s (35 to 35) | 56 | 118 | 1.9 GB | 1.49x (1.47 to 1.50) |
| 4 | **cpu-ink, INT8** | 2 | 24 s (24 to 24) | 37 | 76 | 1.9 GB |  |

**The first version on the old machine**, the same page and commands (31 quiet runs, `results/v5_wall_old_machine.jsonl`). We could not time the version of today there.

| threads | command | runs | wall time, median (range) | s for 1 cm² | CPU s | peak memory | INT8 is faster by (single rounds) |
|---|---|---|---|---|---|---|---|
| 4 | author's command as it is (6 tiles per batch) | 3 | 148 s (139 to 149) | 234 | 515 | 6.2 GB | 2.21x (2.09 to 2.35) |
| 4 | PyTorch, 1 tile per batch | 3 | 130 s (130 to 131) | 206 | 456 | 2.3 GB | 1.95x (1.88 to 2.05) |
| 4 | PyTorch, 4 tiles per batch | 3 | 126 s (119 to 127) | 199 | 447 | 6.8 GB | 1.89x (1.78 to 1.99) |
| 4 | cpu-ink `--mode exact` (FP32) | 3 | 111 s (105 to 115) | 175 | 380 | 2.1 GB | 1.66x (1.65 to 1.67) |
| 4 | **cpu-ink, INT8** | 3 | 67 s (63 to 69) | 106 | 226 | 1.9 GB |  |
| 2 | author's command as it is (6 tiles per batch) | 3 | 225 s (205 to 233) | 356 | 436 | 6.3 GB | 2.32x (2.14 to 2.32) |
| 2 | PyTorch, 1 tile per batch | 3 | 197 s (176 to 214) | 311 | 382 | 2.2 GB | 2.02x (1.81 to 2.05) |
| 2 | cpu-ink `--mode exact` (FP32) | 3 | 159 s (157 to 170) | 252 | 307 | 2.1 GB | 1.64x (1.60 to 1.64) |
| 2 | **cpu-ink, INT8** | 3 | 97 s (96 to 106) | 154 | 184 | 1.9 GB |  |
| 1 | PyTorch, 1 tile per batch | 2 | 269 s (266 to 273) | 426 | 270 | 2.3 GB | 1.75x (1.74 to 1.76) |
| 1 | **cpu-ink, INT8** | 2 | 154 s (153 to 155) | 244 | 155 | 1.9 GB |  |

An earlier table on the old machine (`results/v5_wall_first.jsonl`, 24 runs, uneven number of runs) gave 1.96x, 1.61x and 1.93x for 4, 2 and 1 threads. Then OpenVINO still tied its threads to fixed cores, and
the baseline had weights in channels-last layout, which is a little slower.

```bash
export ONEDNN_MAX_CPU_ISA=AVX512_CORE_VNNI          # only if your processor has AMX; reader-v5 is installed as in the README
P=<pack>/pages/PHerc0846B_HL-20261118030001-0_old.npz
python experiments/v5_wall.py $P reader-v5.pt work v5_wall.jsonl --rounds 3 --cells 4:author,torch1,torch4,exact,int8 2:torch1,torch4,exact,int8
python experiments/v5_wall.py $P reader-v5.pt work v5_wall.jsonl --rounds 2 --cells 1:torch1,torch4,int8
python experiments/v5_wall.py $P reader-v5.pt work v5_wall.jsonl --rounds 2 --cells 4:torch1,int8 2:torch1,int8 --busy 2
python experiments/v5_wall_table.py v5_wall.jsonl
```

`<pack>` is the folder with the KALAMOS test pages (github.com/AndreasHad04/kalamos, `exam/get.py`).

## 2. Busy machine

The same page while two other programs that only count were running, new machine without AMX:

| threads | command | runs | wall time, median (range) | s for 1 cm² | CPU s | peak memory | INT8 is faster by (single rounds) |
|---|---|---|---|---|---|---|---|
| 4 | PyTorch, 1 tile per batch | 2 | 295 s (292 to 298) | 467 | 686 | 2.2 GB | 6.05x (5.96 to 6.14) |
| 4 | **cpu-ink, INT8** | 2 | 49 s (48 to 50) | 77 | 93 | 1.9 GB |  |
| 2 | PyTorch, 1 tile per batch | 2 | 103 s (103 to 103) | 163 | 199 | 2.2 GB | 2.26x (2.25 to 2.27) |
| 2 | **cpu-ink, INT8** | 2 | 45 s (45 to 46) | 72 | 85 | 1.8 GB |  |

The first version on the old machine:

| threads | command | runs | wall time, median (range) | s for 1 cm² | CPU s | peak memory | INT8 is faster by (single rounds) |
|---|---|---|---|---|---|---|---|
| 4 | PyTorch, 1 tile per batch | 2 | 351 s (342 to 360) | 555 | 800 | 2.2 GB | 3.90x (3.82 to 3.98) |
| 4 | **cpu-ink, INT8** | 2 | 90 s (86 to 94) | 142 | 171 | 1.9 GB |  |
| 2 | PyTorch, 1 tile per batch | 2 | 190 s (179 to 201) | 300 | 360 | 2.2 GB | 2.10x (2.00 to 2.19) |
| 2 | **cpu-ink, INT8** | 2 | 91 s (89 to 92) | 143 | 167 | 1.9 GB |  |

PyTorch loses most when it uses all cores and must share them: its threads wait for each other. The table on a quiet machine is the fair one for a comparison.

**Threads on fixed cores.** On Linux, OpenVINO normally ties each thread to one core. If another program keeps one of these cores busy, all threads wait for the slow one. The first version
of cpu-ink had this fault. Now the threads are free (`ENABLE_CPU_PINNING: False`). Reader V5 INT8, wall time for one tile, median (range) of 3 runs, with and without a busy program on core 0 (old machine, first version):

| threads | quiet, fixed cores | quiet, free (now) | core 0 busy, fixed cores | core 0 busy, free (now) |
|---|---|---|---|---|
| 4 | 3.2 s (2.5 to 4.2) | 3.3 s (3.2 to 4.2) | 9.2 s (8.7 to 9.4) | 4.8 s (4.6 to 5.4) |
| 2 | 5.7 s (5.5 to 7.4) | 5.7 s (5.2 to 6.4) | 12.4 s (12.0 to 14.7) | 5.7 s (5.1 to 6.3) |
| 1 | 9.4 s (8.8 to 9.6) | 9.1 s (8.6 to 9.3) | 18.5 s (17.5 to 19.2) | 10.8 s (8.5 to 11.0) |

The maps with and without fixed cores are the same, bit for bit. `python experiments/pinning.py <page.npz> reader-v5.pt pinning.jsonl 3`

The OpenVINO options of villa PR #2453 show the same effect. ink_9um on random input, 4 tiles per batch, median of 3 runs, ms for one tile, fixed cores → free, with core 0 busy: FP32
202 → 117 (4 threads) and 332 → 212 (2 threads); INT8 189 → 58 and 208 → 107. On a quiet core 0 we saw no clear difference. The output values are equal. This test uses the options of that
backend, not its whole program, and other work ran on the machine during a part of it. The rows come from an earlier form of `experiments/pinning_villa.py`; a short run of the script as it
is here gave the same output values and the same pattern.

## 3. Accuracy of Reader V5

```bash
python experiments/v5_maps.py <pack> reader-v5.pt maps            # 33 pages, 26 minutes with 4 threads on the new machine
python experiments/v5_score.py <pack> maps score.json             # rule, table, intervals, single pages
python experiments/grey_levels.py pages <pack> maps > grey.jsonl  # difference in grey levels
python experiments/v5_ranges.py <pages> reader-v5.pt ranges.json  # the INT8 ranges, from KALAMOS training pages, without labels
```

- **The 95% intervals are too narrow.** They draw pages, but many pages come from the same sheet: the 12 pages of PHerc0841 from 3 segments, the 14 pages of PHerc0306B from 1, the 5 pages of
  PHerc0846B from 2. PHerc1447 has 2 pages of 2 sheets; there the intervals draw blocks of 640 px.
- Single pages move more than the mean: from -0.019 to +0.020 AP on the 27 pages with ink and blank labels, mean -0.0003. The worst is a page of PHerc0841 with 4.8% ink.
- **Difference in grey levels** (0 to 255) between the INT8 map and the published FP32 map, on the papyrus: the largest difference on a page is between 4 and 38, median 9; the mean on a page is at most 2.0 (0.8 on average) (`results/grey_levels.jsonl`).
- On the example of the README, against the author's program: `exact` at most 1, INT8 at most 13 (mean 1.2).
- On the page of section 1, against the author's program: `exact` at most 1, INT8 at most 15 (mean 1.1).
- Another number of threads changes the rounding a little: on the page of section 1 by at most 2 grey levels. An independent check of this package saw 3.

**Do not use less overlap.** Reader V5 reads a tile of 384 px every 192 px (50% overlap), so inside a large sheet each pixel is calculated four times. It is tempting to take fewer tiles. We tested it, and it failed.
Change against the published FP32 maps, INT8, average precision (95% interval):

| new tile every | tiles | PHerc0846B | PHerc1447 | PHerc0841 | PHerc0306B | mean of the four | blank called ink |
|---|---|---|---|---|---|---|---|
| 192 px (50% overlap, the default) | 1,394 | +0.0018 | -0.0025 | -0.0010 | +0.0004 | **-0.0003** (-0.0017 to +0.0019) | +0.1 points |
| 288 px (25%) | 765 | -0.035 | -0.010 | -0.005 | -0.012 | **-0.016** (-0.023 to -0.006) | +1.7 points |
| 336 px (12.5%) | 601 | -0.093 | -0.026 | -0.006 | -0.011 | **-0.034** (-0.042 to -0.021) | +3.8 points |

The rows for 288 and 336 px come from the first version of the network; its own row for 192 px was -0.0004.

On scrolls that Reader V5 was trained with, the same change cost only 0.009 and 0.001. So a test on known sheets hides the loss. This is also true for the author's own program with `--overlap`. Raw numbers:
`results/v5_overlap_test.json`, `results/v5_overlap_tuning.json`. We did not finish a test with more overlap than 50%, so we do not know if that helps.

```bash
python experiments/v5_tiles.py <pack> reader-v5.pt tiles test 192 288 336             # each tile once, about 2,300 tiles
python experiments/v5_overlap.py test <pack> tiles step288                            # any grid, from the stored tiles
```

## 4. A real sheet, read online

Mesh of PHerc1447 w058 (a part of 800 x 800 px), scan read online, 2 threads, one run each, on the old machine, which also did other work (load 6 to 13), with the first version (threads on fixed cores).
**These times are not a benchmark**; the wall times of cpu-ink suffered from the fixed cores.

| command | wall time | computing time | peak memory |
|---|---|---|---|
| author's program (2 tiles per batch) | 355 s | 415 s | 3.0 GB |
| `--mode exact` (2 tiles at a time) | 435 s | 331 s | 3.4 GB |
| `--mode fast` (2 tiles at a time) | 169 s | 189 s | 3.6 GB |
| `--mode fast` (1 tile at a time, now the default) | 312 s | 220 s | 2.4 GB |

We stopped a run with `kill -9` and started the same command again: the file was equal, byte for byte. This part has almost no ink, so the grey levels differ less than on pages with ink:
exact at most 1, INT8 at most 6.

## 5. ink_9um and Argus V3

**Use.** These two need villa's `vesuvius` package (Python 3.14) in the same environment, in addition to the installation in the README. Its part `vc-reader` is compiled on your computer. Install its
native libraries first (the list for Ubuntu and Debian is under "Installation" in `vesuvius/README.md` of villa); compiling took 12 minutes with 2 threads and 3.4 GB of memory.

```bash
VILLA=git+https://github.com/ScrollPrize/villa.git@54e1f07ad8097953035351f4b1db834ee1d59c99      # the version that we used
pip install "vc-reader @ $VILLA#subdirectory=vc_reader" --config-settings=cmake.define.VC_READER_ENABLE_CUDA=OFF
pip install "vesuvius[volume-only] @ $VILLA#subdirectory=vesuvius"
pip install torchvision --index-url https://download.pytorch.org/whl/cpu
pip install tqdm einops timm

hf download scrollprize/ink_9um hybrid_3d2d-seed42/step-075000.pth --local-dir .                 # Argus V3: hf download ruiconte/argus-v3 argus-v3.pth --local-dir .
python -m cpu_ink segment.zarr hybrid_3d2d-seed42/step-075000.pth ink.tif                        # INT8; --mode exact for FP32; other options as in villa's command

# a small public example, read online (39 s with 2 threads, with the conversion of the weights)
python -m cpu_ink https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0500P2/segments/20250825181859--1/surface-volumes/9.362um-1.2m-113keV-volume-20250820143440.zarr \
  hybrid_3d2d-seed42/step-075000.pth example.tif --roi 2560 3072 1280 1792
```

The input is a rendered surface volume, not a mesh. An interrupted run continues with the next row of tiles if input, ranges and options are still the same; otherwise it starts again.
We ran these steps in a new environment; the map of the small example differs from villa's own command by at most 24 of 255 grey levels (mean 1.6). `tests/test_cpu_ink.py` also needs villa's source
folder: `git clone https://github.com/ScrollPrize/villa && pip install -e villa/vesuvius`.

**Tests on labels.** The windows are not in this package; the raw numbers are in `results/labels_ink9_argus.jsonl`.

| command | what it prints |
|---|---|
| `python experiments/accept.py results/labels_ink9_argus.jsonl 1447 fp32 int8d` | the test of ink_9um |
| `python experiments/accept.py results/labels_ink9_argus.jsonl unseen argus argus_int8d` | the test of Argus V3 |
| `python experiments/accept.py results/labels_ink9_argus.jsonl seed fp32 int8c int8d` | first version and shipped version on the older windows |

- **One line of the first command says "FAIL".** It is the line "one value for each sheet": there are only two sheets, so its interval is very wide (-0.0169 to +0.0180). The rule counts windows,
  not sheets, because two sheets are too few for an interval. The changes of the two sheets are +0.0019 (w058) and -0.0008 (w060).
- The first version (`int8c`) was tested on 8 of 11 planned windows, then we stopped (rule 1 in `RULES.md`).
- **The five older windows** (PHerc0841, 0009B, 0500P2) had been seen before the recipe was improved, so they prove nothing new. The shipped version loses 0.0039 AP there (95% interval -0.0074
  to -0.0005, worst window -0.0077), or 0.0041 with one value for each sheet. The first version lost 0.0044 and 0.0052. So the shipped version is inside the limit, but there is a small real loss,
  and it is only a little better than the first one.
- Argus V3 with `python -m cpu_ink` on one PHerc1447 window (768 x 768 px), against villa's own command: `exact` differs by at most 1 of 255 grey levels, `fast` by at most 27 (mean 2.9; `results/grey_levels.jsonl`).
- PHerc1447: six windows of 768 x 768 px on the canvases of Youssef Nader's label set (huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces), rendered from volume 20250521151220.
  Row and column of the first pixel: w058 (2944, 1472), (3008, 2240), (2944, 3008); w060 (768, 3008), (2816, 2240), (2816, 1472). Layers 9 to 25 of 34. A border of 32 px and labels between 64 and
  127 are not scored.
- PHerc0841, 0009B, 0500P2: windows of 1536 x 1536 px of the public 9 µm segments. The public labels lie on the canvas of the finer scan (2.2 to 2.4 µm). For each 9 µm pixel we took its point in the
  finer scan (both meshes have the same grid), found the nearest point on the older mesh of the labels, and read the label there. We checked this by comparing CT with CT. The scripts for these
  windows and the numbers of that check are not in this package.

**Your own model.** `python -m cpu_ink.calibrate model.pth segment1.zarr segment2.zarr` measures the ranges for another checkpoint of this family on 64 random tiles. Test the result on labels
before you trust it. If you run it again, the new ranges replace the old ones.

**villa_patch/** is the same INT8 option as a patch on villa PR #2453: one more option of villa's own command, `--openvino-int8 RANGES_JSON`, and the free threads of section 2. It also makes that backend work with torch 2.16.

```bash
git clone --filter=blob:none https://github.com/ScrollPrize/villa && cd villa
git fetch origin pull/2453/head && git checkout bb81f3d84d856d79a8edf6ebc699c3ab8f51ac33
git apply ../villa_patch/0002-openvino-int8.patch
cd vesuvius && PYTHONPATH=src python -m pytest tests/ink_detection/test_flat_inference_backend.py
```

## 6. Speed of one tile

### Copies between memory orders

The profiler of OpenVINO showed a surprise in our first INT8 network: the INT8 convolutions needed only a quarter of the time. Almost half went into **copies** (`Reorder` steps).

![Time of one tile, before and now](figures/v5_profile.png)

- OpenVINO runs convolutions with the channels in the last place of the memory. Its GroupNorm (it is split into Reshape, MVN and Reshape) needs them in the first place. Reader V5 has 144 GroupNorm layers, so
  large blocks of numbers were copied into the other order and back, again and again.
- The depth pooling of Reader V5 has the same problem: a reshape to six dimensions, and two channels with depth coordinates that are joined to the data.
- **The change** (`other_forms` in `cpu_ink/reader_v5.py`) calculates the same values in another form. GroupNorm: mean and square sum of each channel, then the mean over the channels of a group. Depth
  coordinates: they are the same at each place of the sheet, so their part of the convolution is one constant for each layer. The weights and the formula stay the same; only rounding differs. FP32 maps move by less than 0.01
  of 255 grey levels (6 tiles).
- **The order of the means matters with more than one thread.** OpenVINO splits the mean of a whole channel between threads only by blocks of 16 channels, so the largest layers of Reader V5, with 16 channels, used one thread.
  We take the mean of each layer in depth first. With 4 threads this needs 1.42 s instead of 1.53 s for a tile (8 runs of each in mixed order, `results/v5_mean_order.txt`).
- Eight small convolutions along the depth stay in FP32 now. In the first network OpenVINO also ran them in FP32, without telling us; in INT8 they move the map more than all other layers together.
- A limit of this form: the variance is a difference of two means. If the mean of a group is much larger than its spread, the rounding error becomes larger than in torch's own code, and in extreme cases (mean 1000, spread 0.1) the result is NaN. For Reader V5 we checked it; check it for your network.
- The other two models have no GroupNorm, so they do not gain. Other networks with GroupNorm in OpenVINO can gain: the change needs only the function `norm_by_channel`.

Computing time for one tile, one thread, new machine, mean of 6 tiles, one run each (`experiments/v5_same_map.py`):

| instructions | FP32: before → now | INT8: before → now |
|---|---|---|
| all, with AMX (new server processors) | 13.5 → 10.2 s | 7.1 → 4.1 s (1.7x) |
| AVX512 + VNNI | 13.3 → 10.3 s | 8.0 → 5.2 s (1.5x) |
| AVX2 + VNNI (many laptops) | 20.7 → 17.4 s | 10.9 → 8.4 s (1.3x) |

"Before" is the first version of cpu-ink. Raw: `results/v5_tile_by_instructions.txt`.

The rows below AMX are the same processor with the newer instructions turned off (`ONEDNN_MAX_CPU_ISA`).

### The first version on the old machine

Reader V5, 384 px, 1 thread, computing time, median (range), on a machine that also did other work (load 5 to 18). Raw: `results/v5_tile_speed.jsonl`.

| engine | AVX512 + VNNI | AVX2 only |
|---|---|---|
| PyTorch with the memory setting | 17.7 s (17.1 to 17.8, 3 runs) | not measured |
| the same with channels-last weights | 18.3 s (17.1 to 20.1, 6 runs) | 28.8 s (25.5 and 32.1) |
| OpenVINO FP32 | 15.9 s (15.0 to 20.0, 9 runs) | not measured |
| INT8 | 9.3 s (8.9 to 9.4, 5 runs) | 19.2 s (18.8 and 19.6) |

ink_9um, 128 px, OpenVINO: FP32 0.21 s, INT8 0.10 s (2.0x); with AVX2 only 0.30 s and 0.22 s (1.4x). Raw: `results/ink9_tile_speed.txt`. "AVX2 only" is the same processor with the newer
instructions turned off. For Reader V5 the gain there is 1.5x (28.8 → 19.2 s, two runs each, which differ much), against channels-last weights, a setting that was a little slower with AVX512. Both files come from scripts that we did not keep in a clean form; `experiments/tile_speed.py` measures the same things on a public page.

**A laptop.** Intel Core i7-12650H (10 cores, 16 threads; AVX2 and VNNI, no AVX512), Linux, OpenVINO 2026.5.1, on mains power. Wall time for one tile, median (range) of 3 runs in mixed order, with nearly no
other programs. 2 tiles in a run for Reader V5. Raw: `results/laptop_tile_speed.jsonl`.

| model | threads | without INT8 | INT8 | gain (single rounds) |
|---|---|---|---|---|
| Reader V5 | 4 | 4.70 s (4.59 to 5.01), PyTorch | 2.33 s (2.27 to 2.43) | 2.02x (2.02 to 2.07) |
| Reader V5 | 8 | 4.88 s (4.77 to 4.92), PyTorch | 2.57 s (2.49 to 2.58) | 1.90x (1.89 to 1.91) |
| ink_9um | 1 | 170 ms (165 to 172), OpenVINO FP32 | 75 ms (73 to 76) | 2.28x (2.24 to 2.30) |
| ink_9um | 4 | 51 ms (48 to 52), OpenVINO FP32 | 23 ms (22 to 24) | 2.23x (2.09 to 2.36) |
| ink_9um | 8 | 43 ms (43 to 43), OpenVINO FP32 | 22 ms (19 to 22) | 1.94x (1.94 to 2.24) |

- "PyTorch" is the memory setting of villa PR #2452 and 1 tile at a time. We did not measure 4 tiles per batch there, which was 3% faster on the old cloud machine.
- The laptop was at its temperature limit (94 to 96 °C) in all runs, also without INT8. More than 4 threads do not help there.
- Two tiles compared with the maps of the cloud machine: the INT8 map of ink_9um is the same bit for bit. For the others we compared about 900 points: the maps without INT8 are the same, and the INT8 map
  of Reader V5 differs by at most 2 of 255 grey levels.
- These single-tile comparisons used the first version. In a [separate laptop run](results/laptop_quick_start.json) on 27 December 2026, the current version took 73.10 s for the full PHerc. 1447 example, including online sampling and first conversion. The checkpoint was already on disk. The 1120 × 640 output was compared with the 560 × 320 README image by averaging each 2 × 2 block and rounding halves up. The mean absolute difference was 0.14 grey levels out of 255 and the largest difference was 3. This checks the example image only.

**INT8 in ONNX files.** vesuvius-lite (archie-fox) published INT8 files for eight ink models before this work. Its INT8 is "dynamic": the ranges are found again for every tile, so it needs no
calibration, and the files are small (36 MB for ink_9um). We compared its public file of ink_9um with our versions of the same network. 20 tiles of 256 px, 1 thread, 5 repeats in mixed order,
ONNX Runtime 1.32, computing time for one tile, median (range), on a machine that also did other work:

| version | computing time | change of the ink probability against FP32: mean, largest |
|---|---|---|
| INT8 file published by vesuvius-lite, ONNX Runtime | 7.0 s (4.6 to 7.8) | 0.0034, 0.070 |
| FP32 ONNX, ONNX Runtime | 1.3 s (1.3 to 1.9) | 0.0000, 0.001 |
| FP32, OpenVINO | 1.0 s (0.7 to 1.1) | 0.0000, 0.000 |
| INT8 of this package, OpenVINO | 0.4 s (0.4 to 1.0) | 0.0053, 0.103 |

- The published INT8 file stays a little closer to FP32 than ours.
- This is one processor. The README of vesuvius-lite reports that its INT8 is faster than FP32 on Apple processors, and slower on an Intel processor without VNNI.
- We did not run the program vesuvius-lite itself, only its published file.

```bash
python experiments/onnx_speed.py segment.zarr ink_9um.pth ink-9um-int8.onnx 1 20 5     # needs villa's vesuvius package, onnx, onnxscript, onnxruntime
```

This script is a cleaned version of the one that made the table. A short run of it (4 tiles, 2 repeats) gave the same order: 6.3, 1.8, 1.0 and 0.4 s.

## 7. The quick start in an empty folder

**Version of today**, new machine, Python 3.12.3, 4 threads, while another program used all cores: installation 27 s, first start 118 s with the conversion of the weights, the same command again 82 s (2.6 GB),
`--mode exact` 128 s, the author's program with 1 tile per batch 369 s. Both starts gave the same file, byte for byte. Against the author's program: `exact` differs by at most 1 of 255 grey levels, INT8 by at most 13 (mean 1.2).

**First version**, old machine. We followed the README in a new folder with a new environment and empty caches: Python 3.14.6, 4 threads, a machine that also did other work (load 3 to 6). The scan is read online. The download
times depend on the connection. Raw: `results/quick_start.jsonl`.

| step | time | peak memory |
|---|---|---|
| install torch, openvino, Reader V5 and huggingface_hub | 24 s | |
| download the weights (129 MB) | 4 s | |
| cut the example | 2 s | |
| first start, with the conversion of the weights | 142 s | 2.4 GB |
| the same command again | 123 s | 2.4 GB |
| the same with `--mode exact` | 174 s | 2.4 GB |
| the author's program, 1 tile per batch | 267 s | 2.4 GB |

These are single runs on a busy machine; section 1 has the measured gain. Both starts gave the same file, byte for byte, and the tests of the package passed in this folder (7 passed, the file for
villa's models was skipped). Disk space: 1.6 GB for the Python packages, 0.4 GB for the converted weights in `~/.cache/cpu_ink`, 0.13 GB for the weights.

## 8. Other projects that make these models easier to run

As their README pages said on 26 December 2026:

- [reader-v5-fast](https://github.com/Ammar-S-Malik/reader-v5-fast) (Ammar-S-Malik): Reader V5 on an NVIDIA GPU (RTX 30 or newer), 1.3 to 1.5 times faster. On a processor the network runs unchanged.
- [sheetstream](https://github.com/ricardokraft11/sheetstream) (ricardokraft11): Reader V5 with a better download. Each piece of the scan is fetched once (6.0 → 1.3 GB in its example), and a
  sweep over many sheets can be stopped and started again; finished sheets are skipped. We think that it goes well together with a faster network, but we did not try it.
- [vesuvius-cpu-reader](https://github.com/jamiejmann/vesuvius-cpu-reader) (jamiejmann): Reader V3 on a processor, 2,096 → 161 s against villa's default settings, mostly by the number of threads.
- [vesuvius-lite](https://github.com/archie-fox/vesuvius-lite) (archie-fox): eight models as ONNX files in FP32 and dynamic INT8, without PyTorch. **It first used static INT8, which is the kind that we
  use, and dropped it**: on a PHerc0841 test it cut off a few very large values before a normalisation layer and gave 4,004 more false positives at 80% recall. We looked for this
  fault in our versions. On PHerc0841, blank papyrus called ink at 80% recall goes from 16.33% to 16.38% for Reader V5 (12 pages), and up by 0.02 to 0.43 points for ink_9um (3 windows), so we do not
  see it there. The recipes are different: ours keeps the most sensitive layers in FP32 and uses ranges that are not symmetric around zero.
- villa PR #2453 (divyadityabhardwaj), the OpenVINO backend for villa's own models, lists INT8 as tried and dropped, because it breaks the equality with PyTorch. That is correct: INT8 is an
  approximation. So `exact` stays available, and we tested on labels what the approximation costs.

What is new here: an INT8 version of Reader V5 for a normal processor, tested on labels of four scrolls, a GroupNorm for OpenVINO without copies between memory orders, and a run that continues inside one sheet.

## 9. An example: a scroll piece without a public ink map

PHercMANBp is a flat piece with a stack of about nine sheets. The open data has 11 flat segments of it (37 cm²), but on 26 December 2026 the data browser showed no ink map for them. We read all 11 with
the first version of cpu-ink on the old machine, from the scan with 2.4 µm voxels (level 2, so 9.6 µm for one pixel). With 4 threads and the scan read online, one map took 6 minutes for sheet w0 (3.9 cm²), 12 minutes for w1
(4.6 cm²) and 20 minutes for w2 (11.5 cm²), one run each.

![Reader V5 maps of 11 sheets of PHercMANBp](figures/manbp_maps.png)

**We read no letter, and we do not say that these marks are ink.** Some marks look like strokes of 2 to 4 mm. We tested if this can be trusted. First we compared maps of the front, and the result looked good:
Reader V5 gives almost the same map from a second scan of the piece (1.1 µm voxels, level 3), and Argus V3 finds a part of the same marks. Then we did the same on the back of the sheets. "Front" is the
layer order that Reader V5 chooses, "back" is the other order. No text is expected on the back. We wrote the rule before we saw these numbers: if models agree on the back as well as on the front
(difference below 0.15), their agreement is no evidence for ink.

| pair of maps, 11 sheets | front: median correlation | back: median correlation |
|---|---|---|
| Argus V3, scan 1 and scan 2 | 0.93 | 0.88 |
| ink_9um, scan 1 and scan 2 | 0.80 | 0.76 |
| Argus V3 and ink_9um, scan 1 | 0.43 | 0.43 |
| Argus V3 and ink_9um, scan 2 | 0.47 | 0.45 |

So **two scans or two models that agree do not show ink**: they agree almost as well on the back. They follow real structure of the papyrus. The second question is how much each side is marked. For Reader V5 we made
the back of three sheets:

| sheet, scan 1 | front, above 0.5 | back, above 0.5 | correlation with Argus V3, front | back |
|---|---|---|---|---|
| w1 | 16.5% | 2.5% | 0.77 | 0.71 |
| w0 | 13.4% | 0.3% | 0.73 | 0.37 |
| w2 | 4.5% | 4.4% | 0.59 | 0.74 |

On w0 and w1 the front has many more marks. Ink can cause this, but also the different fibres of the two sides. The program also chooses the front by its own score on a few tiles, so more marks there
are partly expected. On w2, the largest sheet, both sides are marked equally. A person who reads papyri must look at these maps before anybody calls a mark a letter.

- Correlation: Pearson, on logits, smoothed with 0.15 mm, without 0.6 mm at each edge. When one front map of Reader V5 is moved by 3, 5 and 7 mm in 8 directions, its largest correlation with the second scan is 0.12 to
  0.21 on the seven sheets with more than 1.5 cm².
- We found the points of the second scan with the matrix of the open data catalogue.
- The team's 2 µm model (PyTorch model, OpenVINO in FP32) was also run on w1: correlation 0.51 with Reader V5 on the front. We stopped it after this sheet, because the test above shows that this does not answer the question.
- Raw numbers: `results/manbp.jsonl`. The same for one sheet:

```bash
U=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHercMANBp
python experiments/obj_to_tifxyz.py $U/segments/20251218211706-w3_20251218211706689/mesh/intermediate/20251218211706-w3_20251218211706689_flattened.obj w3
python -m cpu_ink.reader_v5 read-tifxyz --tifxyz w3 --zarr $U/volumes/20251216152116-2.399um-0.2m-78keV-masked.zarr --level 2 --direction reverse --ckpt reader-v5.pt --out w3.png
```

## 10. The files in results/

| file | what it holds |
|---|---|
| `v5_wall.jsonl` | sections 1 and 2, one line for each run. `page`, `instructions` (`all` = with AMX), `round`, `command` (see `experiments/v5_wall.py`; `int8_old` = first version of cpu-ink), `busy_programs`, `other_busy_cores` (what other programs used during the run) |
| `v5_wall_superseded.jsonl` | earlier tables on the new machine, with the version in between. `table`: `stopped` = 15 runs, then stopped; `second ...` = complete. Their PyTorch runs are used for the README, `RULES.md` explains it |
| `v5_tile_by_instructions.txt`, `v5_mean_order.txt` | section 6 |
| `v5_score_between.json` | accuracy of the version in between |
| `v5_wall_old_machine.jsonl` | the first version on the old machine |
| `v5_profile.json` | section 6, time of each kind of step, before and now |
| `v5_score_before.json` | accuracy of the first version |
| `v5_overlap_test.json`, `v5_overlap_tuning.json` | tests with fewer or more tiles, section 3 |
| `v5_wall_first.jsonl` | the first table, not used any more. The field `round` is 0 everywhere, because every call of the old script started with 0. `torch` = author's command as it is, `torch_best` = memory setting and channels-last weights, 1 tile per batch (`_b4`: 4 tiles), `fast` = INT8, `_s1` = 1 tile at a time |
| `pinning.jsonl` | fixed cores against free threads, section 2 |
| `v5_score.json` | accuracy of Reader V5, version of today |
| `v5_int8_pages.jsonl` | time for each page with the first version, old machine (`fp32`, `fp32_rev`: check of one page in both layer orders) |
| `grey_levels.jsonl` | differences in grey levels: `what` = `pages` (INT8 against the published maps, 33 pages), `timed page` (section 1), `example` (README), `Argus V3` |
| `v5_real_sheet.jsonl` | section 4 |
| `v5_tile_speed.jsonl` | section 6. `torch` = as it is, `torch_keep` = memory setting (`_b2`: 2 tiles per batch, `_compile`: torch.compile, `_cl`: channels-last weights), `ov` = OpenVINO FP32, `ovi8` = INT8. No `isa`: all instructions |
| `ink9_tile_speed.txt` | section 6, ink_9um. `vnni_d` = all instructions, `avx2_d` = AVX2 only |
| `ink9_onnx_files_speed.jsonl` | section 6, ONNX files |
| `laptop_tile_speed.jsonl` | section 6, laptop. `torch` = memory setting, 1 tile; `map` = start of the SHA-256 of the first two tiles of the map |
| [`laptop_quick_start.json`](results/laptop_quick_start.json) | Section 6, one run of the README example on a laptop, with the command, full wall time and comparison with the example image |
| `labels_ink9_argus.jsonl` | label scores of the smaller models, one line for each version (`tag`) and window (`seg`). `rev` = 1: layers in reverse order, `fp80` = share of blank papyrus called ink at 80% recall |
| `pinning_villa.jsonl` | the same question for the OpenVINO backend of villa PR #2453 (`experiments/pinning_villa.py`) |
| `quick_start.jsonl` | section 7. `version` = `today`: the first paragraph; without it: the first version |
| `manbp.jsonl` | section 9. `largest_moved` = largest correlation after one map was moved (`moves` = number of moves that were possible), `value_without_ct_brightness` = partial correlation |

Tags in `labels_ink9_argus.jsonl`: `fp32` = ink_9um seed 42, `s43` = seed 43, `zshift` = seed 42 with the layers moved by one, `int8d` = the INT8 version of this package, `int8c` = the first version, `int8`,
`int8nohead`, `int8q` = older tries, `_256` = tiles of 256 px, `_s96` = a new tile every 96 px instead of 64, `argus` and `argus_int8d` = Argus V3 in FP32 and INT8.
