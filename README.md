# cpu-ink: Reader V5 on a normal processor, 1.7 to 2 times faster

[Reader V5](https://github.com/DomRusso2/reader-v5) by Domenico Russo is one of the strongest public ink models for 8 to 9 µm scans. cpu-ink runs it with
8-bit arithmetic (INT8) on a processor: **1.7 to 2 times faster with 1 to 4 threads than the best PyTorch settings that we found, without more memory**. On four scrolls that
the model never saw, the accuracy stays within limits that we fixed before the test.

One command goes from a mesh and an online scan to an ink map. After a stop, it continues inside the sheet.

![Reader V5 maps](figures/v5_maps.png)

## Speed and memory

Whole command, one full page (0.63 cm²), quiet cloud machine with 4 cores (AVX512 + VNNI), median wall time (range):

| threads | runs each | PyTorch, well set | cpu-ink, INT8 | gain (single rounds) | peak memory |
|---|---|---|---|---|---|
| 4 | 3 | 126 s (119 to 127) | 67 s (63 to 69) | **1.89x** (1.78 to 1.99) | 6.8 → 1.9 GB |
| 4 | 3 | 130 s (130 to 131), little memory | 67 s (63 to 69) | **1.95x** (1.88 to 2.05) | 2.3 → 1.9 GB |
| 2 | 3 | 197 s (176 to 214), little memory | 97 s (96 to 106) | **2.02x** (1.81 to 2.05) | 2.2 → 1.9 GB |
| 1 | 2 | 269 s (266 to 273), little memory | 154 s (153 to 155) | **1.75x** (1.74 to 1.76) | 2.3 → 1.9 GB |

- "PyTorch, well set": the memory setting of villa PR #2452 and 4 tiles per batch, or 1 tile ("little memory"). The author's command as it is took 148 s with 4 threads and 225 s with 2, and 6.3 GB.
- Not included: converting the weights at the first start, and the search for the layer order (without `--direction`, both programs do it in PyTorch).
- **On a busy computer** the gain stays: with two other busy programs and 2 threads, 190 s → 91 s.
- **On a laptop** (Intel Core i7-12650H, AVX2 + VNNI, no AVX512), for the network alone: one tile of Reader V5 takes 2.3 s in place of 4.7 s with 4 threads (**2.0x**, 3 runs each).
- Without VNNI instructions (AVX2 only) the gain for one tile was about 1.5x, against a slightly slower PyTorch setting (2 runs each). Details: `DETAILS.md`.

## Accuracy

Rule for Reader V5, written first: mean change of average precision (AP) at least -0.005, no scroll below -0.01, blank papyrus called ink at most +0.5 points. One version, one run: **passed.**

| scroll | pages | AP: FP32 → INT8 | AUC | blank called ink at 80% recall |
|---|---|---|---|---|
| PHerc0841 | 12 | 0.773 → 0.772 (-0.0010) | 0.898 → 0.898 | 16.3% → 16.4% |
| PHerc1447 | 2 | 0.717 → 0.714 (-0.0025) | 0.841 → 0.839 | 30.1% → 30.5% |
| PHerc0306B | 14 | 0.372 → 0.372 (+0.0002) | 0.798 → 0.797 | 41.5% → 41.7% |
| PHerc0846B | 5 | 0.634 → 0.636 (+0.0015) | 0.898 → 0.898 | 15.4% → 15.3% |
| **mean** | 33 | **-0.0004** (95% interval -0.0018 to +0.0017) | -0.0007 | **+0.13 points** |

- FP32 is the published Reader V5 map of the KALAMOS test pages. INT8 maps are within our limits, not identical: single pixels differ by up to 37 of 255 grey levels, pages by at most 2 on
  average.
- PHerc1447 has a very small loss (-0.0042 to -0.0008). Single pages move from -0.018 to +0.019 AP.
- The intervals are too narrow: the 33 pages come from only 8 sheets.
- Our plan named the layer order "forward"; a check without labels, before the first INT8 map, showed "reverse".

The same recipe for two smaller models:

| model | test | mean AP | worst window |
|---|---|---|---|
| Argus V3 | 9 windows, PHerc0841 and 1447 | -0.0004 (-0.0018 to +0.0009) | -0.0024 |
| ink_9um | 6 windows, PHerc1447 | +0.0006 (-0.0021 to +0.0032) | -0.0027 |
| ink_9um | 5 older windows, PHerc0841, 0009B, 0500P2, seen before | **-0.0039** (-0.0074 to -0.0005) | -0.0077 |

**A failed first version** lost 0.0044 AP on the five older windows, and 0.0052 if two windows of one sheet count once; our limit was 0.005. We improved the recipe with unlabelled CT after we had
seen those results, so the test was on a new scroll. On the older windows the new version is only a little better: a small real loss stays.

## Use it

```bash
# Python 3.11 or newer; start everything in the folder cpu-ink
git clone https://github.com/ShadowKingYT444/cpu-ink && cd cpu-ink
pip install torch --index-url https://download.pytorch.org/whl/cpu   # without the GPU parts
pip install openvino
git clone https://github.com/DomRusso2/reader-v5 && pip install ./reader-v5 huggingface_hub
hf download domenicor046/reader-v5 reader-v5.pt --local-dir .

# try it: cuts a small public piece of PHerc. 1447 and prints the command that reads it
python examples/get_letters.py
python -m cpu_ink.reader_v5 read-tifxyz --tifxyz example_letters --ckpt reader-v5.pt --out letters.png \
  --zarr https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr
```

This is the result, `letters.png` (5.5 x 9.7 mm). It took 2 minutes and 2.4 GB with 4 threads on a busy cloud machine:

<img src="figures/example_letters.png" width="420" alt="Two large Greek letters in the ink map">

Your own data, from a mesh or from a rendered surface volume:

```bash
python -m cpu_ink.reader_v5 read-tifxyz --tifxyz my_segment/ --zarr https://.../scan.zarr --ckpt reader-v5.pt --out ink.png
python -m cpu_ink.reader_v5 read-sv --sv segment.zarr --ckpt reader-v5.pt --out ink.png --threads 2   # default: all cores
```

This is the author's own command line; only the network runs in another engine.

- `--mode exact` is FP32: at most 1 of 255 grey levels from the author's program, 1.1 to 1.2 times faster than a well-set PyTorch.
- **Resume:** after `kill -9` on a real sheet, the same command gave the same file, byte for byte.
- ink_9um, Argus V3, your own model, a patch for villa's program: `DETAILS.md`, section 5.
- Tests: `pip install pytest`, `python -m pytest tests` (some are skipped without villa's package).

**An example.** We read 11 sheets (37 cm²) of PHercMANBp that had no ink map in the data browser. No letter is read. A test on the back of the papyrus showed that models which agree do not prove ink:
`DETAILS.md`, section 9.

**How it works.** Convolutions run in INT8 (98.7% of the multiplications of Reader V5), except those that read raw CT or depth-pooled features or give the output. The value ranges come from 64
unlabelled CT tiles.

## The four questions

1. **Which scroll data?** Tests: PHerc0841, 1447, 0306B, 0846B; ink_9um also 0009B, 0500P2. Ranges, without labels: PHerc0139, 0343P, 0009B, 1667, Paris 4.
2. **How does it increase the probability that somebody reads the scrolls?** It does not find more ink. People without a GPU can check more papyrus, for example sheets that
   have no ink map yet (`DETAILS.md`, section 9).
3. **What does it enable that was not possible before?** Reader V5 already ran on a CPU, but slowly. New: an INT8 version of it for a normal processor, tested on labels, and a run that continues
   inside one sheet.
4. **What evidence?** The tables above, the rules and their history (`RULES.md`; times from our own log), `DETAILS.md`, and raw numbers in `results/`.

## Limits

- Whole commands were timed on one cloud processor only, single tiles also on one Intel laptop. Not tested: AMD, Windows, Apple chips.
- Without VNNI the INT8 map differs slightly; that map was not tested on labels.

## Earlier work and credits

- Reader V5: Domenico Russo (code MIT, weights CC BY-NC 4.0). Before us, [reader-v5-fast](https://github.com/Ammar-S-Malik/reader-v5-fast) (Ammar-S-Malik) made it faster on NVIDIA GPUs, and
  [sheetstream](https://github.com/ricardokraft11/sheetstream) (ricardokraft11) made its download much smaller and can continue a sweep over many sheets.
  [vesuvius-cpu-reader](https://github.com/jamiejmann/vesuvius-cpu-reader) (jamiejmann) runs Reader V3 on a processor.
- [vesuvius-lite](https://github.com/archie-fox/vesuvius-lite) (archie-fox) had INT8 versions of eight other public ink models, with label tests, before us. It first used our kind of INT8 (static),
  found many false positives on PHerc0841, and changed to another kind; villa PR #2453 tried INT8 and dropped it. We did not see this fault in our version: `DETAILS.md`, section 8.
- villa PR #2453 (OpenVINO backend) and #2452: divyadityabhardwaj. Argus V3: ruiconte (MIT). ink_9um: Vesuvius Challenge team.
- Test pages and published Reader V5 maps: AndreasHad, KALAMOS. Labels: Youssef Nader (1447), Jeff Chen (0306B, 0846B, MIT); for PHerc0841 the ink map of a finer scan, not drawn by hand. The
  rest is CC BY-NC 4.0.
- CT: Vesuvius Challenge open data, CC BY-NC 4.0; the figures have the same licence. Our code is MIT (`LICENSE`).
- This work was made with the help of AI.
