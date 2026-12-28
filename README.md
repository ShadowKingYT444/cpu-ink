# cpu-ink: Reader V5 without a graphics card, 2 to 2.3 times faster

[Reader V5](https://github.com/DomRusso2/reader-v5) by Domenico Russo is one of the strongest public ink models for 8 to 9 µm scans. cpu-ink runs it on a processor:
**2 to 2.3 times faster with 1 to 4 threads than the best PyTorch settings that we found, without more memory**. We measured this on a cloud processor. On four scrolls that the model never saw, the
accuracy stays within limits that we fixed before the test.

One command goes from a mesh and an online scan to an ink map. After a stop, it continues inside the sheet.

![Reader V5 maps](figures/v5_maps.png)

## Speed and memory

Time of the whole command for one test page (0.63 cm², 15 tiles of 384 x 384 px, already on the disk), median (range), on a quiet cloud machine with 4 cores:

| threads | PyTorch, 1 tile at a time | PyTorch, 4 tiles at a time | cpu-ink, INT8 | faster than the better PyTorch |
|---|---|---|---|---|
| 4 | 55 s (53 to 75) | 59 s (54 to 86) | **28 s** (27 to 29) | **2.0x** |
| 2 | 102 s (98 to 106) | 107 s (96 to 116) | **44 s** (44 to 45) | **2.3x** |
| 1 | 190 s (185 to 215) | 205 s (202 to 209) | **82 s** (82 to 82) | **2.3x** |
| memory | 2.3 GB | 6.9 GB | **1.9 GB** | |

- PyTorch: all 4 to 8 runs of that day. cpu-ink: the runs of the last table, 3 for each number (2 with 1 thread). In that last table alone the gain was 2.3 to 2.5x, because PyTorch was slower there (`DETAILS.md`, section 1).
- PyTorch has the memory setting of villa PR #2452 here, which makes it faster. The author's command as it is needs 81 s with 4 threads, and 6.3 GB.
- The processor is an Intel Xeon with the instructions AVX512 and VNNI. It also has AMX, for new servers only. We turned AMX off for this table. With AMX and 4 threads: 61 → 24 s, 2.6x (PyTorch in FP32; bfloat16 was not tested).
- A larger page (2.1 cm², 49 tiles, 4 threads): 192 → 82 s, 2.3x.
- With two other busy programs on the 4 cores and 2 threads: 103 → 45 s, 2.3x (against 1 tile at a time).
- **On a laptop** (Intel Core i7-12650H, no AVX512) the first version ran single tiles 2.0x faster than PyTorch with 4 threads. On the cloud machine using this laptop's instructions (AVX2 + VNNI), the current version ran one tile about 1.3 times faster than the first version with 1 thread. The [laptop example](results/laptop_quick_start.json) below measures a full run of the current version without a PyTorch comparison.
- **The gain depends on the processor.** Our first version was 1.9 to 2.0 times faster than PyTorch on an older cloud machine (2 and 4 threads), but only 1.5 to 1.8 times on this one, where PyTorch itself is much faster.
- Not in these times: the download of the scan, the sampling along the mesh, the conversion of the weights at the first start, and the search for the layer order (is the front of the sheet the first or the last layer?).

## Where the time was lost

![Time of one tile, before and now](figures/v5_profile.png)

Two steps make cpu-ink fast:

1. **INT8 convolutions**: 8-bit numbers in place of 32-bit ones (FP32), for 97.6% of the multiplications of Reader V5. The value ranges come from 64 unlabelled CT tiles. Layers that read raw CT or depth-pooled features, look along the
   depth, or give the output stay in FP32.
2. **No copies between memory orders.** In our first version, OpenVINO spent almost half of the time on copies (about a third with AVX2): its convolutions want the channels in the last place of the memory, its GroupNorm wants
   them in the first place. We calculate the same GroupNorm and depth pooling in another form that needs no copies. This helps FP32 too, and the FP32 map stays the same (at most 1 of 255 grey levels).

Other networks with GroupNorm can use the same form: function `norm_by_channel` in `cpu_ink/reader_v5.py`. Test it first: if the mean of a group is much larger than its spread, the rounding error becomes large.

## Accuracy

Rule for Reader V5, written first: mean change of average precision (AP) at least -0.005, no scroll below -0.01, blank papyrus called ink at most +0.5 points: **passed.**

| scroll | pages | AP: FP32 → INT8 | AUC | blank called ink at 80% recall |
|---|---|---|---|---|
| PHerc0841 | 12 | 0.773 → 0.772 (-0.0010) | 0.898 → 0.898 | 16.3% → 16.4% |
| PHerc1447 | 2 | 0.717 → 0.714 (-0.0025) | 0.841 → 0.839 | 30.1% → 30.5% |
| PHerc0306B | 14 | 0.372 → 0.372 (+0.0004) | 0.798 → 0.797 | 41.5% → 41.7% |
| PHerc0846B | 5 | 0.634 → 0.636 (+0.0018) | 0.898 → 0.898 | 15.4% → 15.3% |
| **mean** | 33 | **-0.0003** (95% interval -0.0017 to +0.0019) | -0.0006 | **+0.13 points** |

- FP32 is the published Reader V5 map of the KALAMOS test pages. INT8 maps are within our limits, not identical: single pixels differ by up to 38 of 255 grey levels, pages by at most 2 on
  average.
- PHerc1447 has a very small loss (95% interval -0.0042 to -0.0008). Single pages move from -0.019 to +0.020 AP.
- The intervals are too narrow: the 33 pages come from only 8 sheets.
- We made the same test for each of three versions of the network. All three passed, with -0.0004, -0.0006 and -0.0003. We chose nothing by these results (`RULES.md`, rule 7).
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

This is the result, `letters.png` (5.5 x 9.7 mm). With 4 threads on a busy cloud machine it took 2 minutes at the first start, 80 seconds after that, and 2.6 GB:

<img src="figures/example_letters.png" width="420" alt="Two large Greek letters in the ink map">

**Laptop check, 27 December 2026.** Codex ran the command above on Linux with an Intel Core i7-12650H limited to four logical CPUs. The first run took **73.10 s** including online sampling and model conversion. Reader V5 printed 46 s because its timer starts after sampling. The output showed the same two large Greek letter shapes as the example. [Commands and image comparison](results/laptop_quick_start.json)

Your own data, from a mesh or from a rendered surface volume:

```bash
python -m cpu_ink.reader_v5 read-tifxyz --tifxyz my_segment/ --zarr https://.../scan.zarr --ckpt reader-v5.pt --out ink.png
python -m cpu_ink.reader_v5 read-sv --sv segment.zarr --ckpt reader-v5.pt --out ink.png --threads 2   # default: all cores
```

This is the author's own command line; only the network runs in another engine.

- `--mode exact` is FP32: at most 1 of 255 grey levels from the author's program, 1.1 to 1.2 times faster than a well-set PyTorch.
- **Resume:** after `kill -9` on a real sheet, the same command gave the same file, byte for byte (first version; `tests/test_reader_v5.py` checks the same for the version of today).
- ink_9um, Argus V3, your own model, a patch for villa's program: `DETAILS.md`, section 5.
- Tests: `pip install pytest`, `python -m pytest tests` (some are skipped without villa's package).

**An example.** We read 11 sheets (37 cm²) of PHercMANBp that had no ink map in the data browser. No letter is read. A test on the back of the papyrus showed that models which agree do not prove ink:
`DETAILS.md`, section 9.

## The four questions

1. **Which scroll data?** Tests: PHerc0841, 1447, 0306B, 0846B; ink_9um also 0009B, 0500P2. Ranges, without labels: PHerc0139, 0343P, 0009B, 1667, Paris 4.
2. **How does it increase the probability that somebody reads the scrolls?** It does not find more ink. People without a GPU can check more papyrus, for example sheets that
   have no ink map yet (`DETAILS.md`, section 9).
3. **What does it enable that was not possible before?** Reader V5 already ran on a CPU, but slowly. New: an INT8 version of it for a normal processor, tested on labels, and a run that continues
   inside one sheet.
4. **What evidence?** The tables above, the rules and their history (`RULES.md`; times from our own log), `DETAILS.md`, and raw numbers in `results/`.

## Limits

- **Do not lower `--overlap`.** Fewer tiles would save half of the time, but on the four unseen scrolls it lost 0.016 to 0.034 AP (first version). On scrolls that the model knows, the loss was much smaller, so it is easy to miss (`DETAILS.md`, section 3).
- The full-command speed comparison with PyTorch covers one cloud processor. The laptop example gives a single runtime. AMD, Windows and Apple chips remain untested.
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
- CT: Vesuvius Challenge open data, CC BY-NC 4.0; the figures have the same licence. Our code is MIT ([LICENSE](LICENSE); parts of other people: [NOTICE.md](NOTICE.md)).
- This work was made with the help of AI.
