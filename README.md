# cpu-ink

Use [Reader V5](https://github.com/DomRusso2/reader-v5) to find likely ink on Herculaneum papyrus without a GPU. Give it a surface mesh and a CT scan, or a stack of layers you've already rendered. If a run stops halfway through a sheet, you can pick up where it left off.

[Quick start](#quick-start) · [Your own data](#your-own-data) · [Benchmarks](#speed-and-memory) · [Accuracy](#accuracy) · [How it works](#how-it-works)

<p align="center">
  <img src="figures/example_letters.png" width="420" alt="Two bright Greek letter shapes on a dark ink map from PHerc. 1447">
  <br>
  <em>PHerc. 1447, sheet w058. The example below covers just 5.5 × 9.7 mm.</em>
</p>

On a cloud Xeon with four threads, a [test page from PHerc. 846B](#speed-and-memory) took **55 seconds in PyTorch and 28 seconds in cpu-ink**. Across one, two and four threads, the speedup was **2.0–2.3×**. On 33 test pages from four scrolls, average precision changed by −0.0003.

## Quick start

You'll need **Python 3.11+** and an internet connection. These Linux commands install the CPU build of PyTorch, OpenVINO and Reader V5 in a fresh environment.

```bash
git clone https://github.com/ShadowKingYT444/cpu-ink
cd cpu-ink
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install openvino
git clone https://github.com/DomRusso2/reader-v5
python -m pip install ./reader-v5 huggingface_hub
hf download domenicor046/reader-v5 reader-v5.pt --local-dir .
```

Cut a small patch from the public mesh, then read the scan online. Open **`letters.png`** to check for the two letters pictured above.

```bash
python examples/get_letters.py
python -m cpu_ink.reader_v5 read-tifxyz \
  --tifxyz example_letters --ckpt reader-v5.pt --out letters.png \
  --zarr https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr
```

The first run converts the weights and caches them. On a [busy cloud machine](DETAILS.md#7-the-quick-start-in-an-empty-folder) the example took about two minutes the first time and 80 seconds on repeat runs, with 2.6 GB of peak memory.

On 27 December 2026, Codex ran the same example on a Linux laptop with an Intel Core i7-12650H limited to four logical CPUs. The [full first run](results/laptop_quick_start.json) took **73.10 seconds**. Reader V5 printed 46 seconds because its own timer starts after it samples the scan.

## Your own data

For a **surface mesh**, point `--tifxyz` at the mesh directory and `--zarr` at the matching scan. A local path or a URL works.

```bash
python -m cpu_ink.reader_v5 read-tifxyz --tifxyz my_segment/ \
  --zarr scan.zarr --ckpt reader-v5.pt --out ink.png
```

For a **rendered surface volume**, use `read-sv` instead.

```bash
python -m cpu_ink.reader_v5 read-sv --sv segment.zarr \
  --ckpt reader-v5.pt --out ink.png --threads 2
```

| Task | How |
|---|---|
| Resume after an interruption | Rerun the same command. Keep the `.partial` folder next to your output. |
| Start over | Add `--restart` to discard saved tiles. |
| Leave CPU time for other work | Set `--threads 2`. By default the reader uses all available cores. |
| Compare with the original Reader V5 | Use `--mode exact` for 32-bit inference. In our checks it differed by at most one grey level out of 255. |

**Keep the default 50% tile overlap.** Reducing it saved time but cost 0.016–0.034 average precision on unseen scrolls in the [first round of tests](DETAILS.md#3-accuracy-of-reader-v5). That loss was easy to miss on familiar scrolls.

For other models, see [ink_9um, Argus V3 and the Villa patch](DETAILS.md#5-ink_9um-and-argus-v3).

## Speed and memory

We timed a 0.63 cm² page of PHerc. 846B, split into 15 tiles of 384 × 384 pixels. The page was already on disk, the weights were converted and the layer order was known. These timings exclude downloads and sampling along the mesh.

| CPU threads | PyTorch, batch of 1 | PyTorch, batch of 4 | cpu-ink, INT8 | Speedup |
|---:|---:|---:|---:|---:|
| 4 | 55 s | 59 s | **28 s** | **2.0×** |
| 2 | 102 s | 107 s | **44 s** | **2.3×** |
| 1 | 190 s | 205 s | **82 s** | **2.3×** |
| Peak memory | 2.3 GB | 6.9 GB | **1.9 GB** | |

Each time is a median. We compared against the faster PyTorch batch size at each thread count. The test machine was an Intel Xeon with AVX-512 and VNNI, with AMX disabled.

<details>
<summary>How we chose the baseline and what changed on other hardware</summary>

PyTorch used the memory setting from [Villa PR #2452](https://github.com/ScrollPrize/villa/pull/2452). Its timings varied across runs, so we included all 4–8 runs per setting from that day. For the current INT8 model we had three runs each at four and two threads, and two at one thread. Using only the final round of PyTorch timings would give a larger speedup of 2.3–2.5×.

| Threads | PyTorch, batch of 1 | PyTorch, batch of 4 | cpu-ink, INT8 |
|---:|---:|---:|---:|
| 4 | 53–75 s | 54–86 s | 27–29 s |
| 2 | 98–106 s | 96–116 s | 44–45 s |
| 1 | 185–215 s | 202–209 s | 81.8–82.3 s |

A larger page of 49 tiles took 192 s in PyTorch and 82 s in cpu-ink with four threads. With two other programs keeping the CPU busy, the smaller page took 103 s and 45 s respectively with two threads.

The whole-page comparison covers one cloud CPU. On the laptop we compared the **first version** with PyTorch on single tiles and measured a 2.0× speedup with four threads. The laptop quick start above measures the current version on its own. We haven't tested AMD, Apple silicon or Windows. CPUs without VNNI produce slightly different INT8 maps that we haven't scored against labels.

[Full benchmark tables](DETAILS.md#1-whole-command-quiet-machine) · [Busy machine](DETAILS.md#2-busy-machine) · [Raw timings](results/v5_wall.jsonl) · [Earlier PyTorch runs](results/v5_wall_superseded.jsonl)

</details>

## Accuracy

The third and fourth columns show the published Reader V5 map and the CPU result side by side. The last column shows where their ink scores differ.

![Four scroll samples showing the CT layer, label, published Reader V5 map, cpu-ink map and difference between the maps.](figures/v5_maps.png)

We compared the 8-bit maps with the published 32-bit maps on 33 KALAMOS pages from four scrolls Reader V5 hadn't seen during training. Average precision (AP) measures how well the model ranks ink above background. The last column shows how often it flagged blank papyrus as ink while finding 80% of the labelled ink.

| Scroll | Pages | AP, 32-bit | AP, 8-bit | Change in AP | False positives, 32-bit → 8-bit |
|---|---:|---:|---:|---:|---:|
| PHerc. 841 | 12 | 0.773 | 0.772 | −0.0010 | 16.3% → 16.4% |
| PHerc. 1447 | 2 | 0.717 | 0.714 | −0.0025 | 30.1% → 30.5% |
| PHerc. 306B | 14 | 0.372 | 0.372 | +0.0004 | 41.5% → 41.7% |
| PHerc. 846B | 5 | 0.634 | 0.636 | +0.0018 | 15.4% → 15.3% |

Giving each scroll equal weight, **mean AP changed by −0.0003** and the false positive rate rose by **0.13 percentage points**. Both passed our [predefined checks](RULES.md). We allowed a drop of 0.005 AP on average, a drop of 0.01 on any one scroll and a rise of 0.5 percentage points in false positives.

The maps still differ at individual pixels. The biggest difference was 38 grey levels out of 255, though the mean difference on any page was at most two. The 95% interval for the mean AP change (−0.0017 to +0.0019) is likely too narrow because the 33 pages came from only eight sheets.

[Per-page scores and AUC](results/v5_score.json) · [Pixel differences](results/grey_levels.jsonl) · [Test method](DETAILS.md#3-accuracy-of-reader-v5)

<details>
<summary>Earlier versions, smaller models and a failed test</summary>

Before generating the first INT8 map, a check without labels showed that the test pages needed the reverse layer order. All three versions passed the same accuracy checks. Their mean AP changes were −0.0004, −0.0006 and −0.0003. We didn't use these scores to pick a version.

| Model | Test set | Mean AP change | Worst window |
|---|---|---:|---:|
| Argus V3 | 9 windows from PHerc. 841 and 1447 | −0.0004 | −0.0024 |
| ink_9um | 6 windows from PHerc. 1447 | +0.0006 | −0.0027 |
| ink_9um | 5 earlier windows from PHerc. 841, 9B and 500P2 | −0.0039 | −0.0077 |

On those five earlier windows, the first ink_9um conversion lost 0.0052 AP when two windows on one sheet counted once. That missed our 0.005 limit. After revising the conversion using unlabelled CT, we tested on a new scroll. A small loss remains on the original five windows.

</details>

## How it works

We calibrated the model on 64 unlabelled CT tiles from PHerc. 139, 343P, 9B, 1667 and Paris 4. That let us run 97.6% of Reader V5's multiplications in INT8 while keeping sensitive layers in 32-bit floating point.

The surprise came when we profiled the first version. OpenVINO spent almost half its time copying data. Convolutions wanted the channels last in memory, and each of the 144 GroupNorm layers wanted them first. Rewriting [normalisation and depth pooling](cpu_ink/reader_v5.py) cut the copying time for one tile from 3.8 seconds to 0.3.

![Single-thread profile on AVX-512 with VNNI. Total time per tile fell from 8.1 to 5.2 seconds.](figures/v5_profile.png)

If you reuse `norm_by_channel`, [check the numerical error](DETAILS.md#copies-between-memory-orders) first. Rounding can become significant when a group's mean is much larger than its standard deviation.

## What counts as ink?

We tried the first version on [11 sheets of PHercMANBp](DETAILS.md#9-an-example-a-scroll-piece-without-a-public-ink-map) covering 37 cm². Several models picked out similar marks. Then we ran the same comparison on the backs of the sheets. On one scan, the correlation between Argus V3 and ink_9um was 0.43 on the front and 0.43 on the back. Agreement alone gave us no reason to call those marks ink. We couldn't identify a letter.

## Credits and licence

- [Domenico Russo](https://github.com/DomRusso2/reader-v5) developed Reader V5. Its code is MIT and its weights are [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
- AndreasHad provided the KALAMOS test pages and published maps. Youssef Nader labelled PHerc. 1447, and Jeff Chen labelled PHerc. 306B and 846B (MIT). The reference for PHerc. 841 comes from a finer scan.
- The Vesuvius Challenge provided the CT data and ink_9um. The figures use CC BY-NC 4.0. Argus V3 is by ruiconte (MIT). Thanks to divyadityabhardwaj for [Villa PR #2452](https://github.com/ScrollPrize/villa/pull/2452) and [#2453](https://github.com/ScrollPrize/villa/pull/2453).
- Related work includes [reader-v5-fast](https://github.com/Ammar-S-Malik/reader-v5-fast) for NVIDIA GPUs, [sheetstream](https://github.com/ricardokraft11/sheetstream) for smaller downloads, [vesuvius-cpu-reader](https://github.com/jamiejmann/vesuvius-cpu-reader) for Reader V3 and [vesuvius-lite](https://github.com/archie-fox/vesuvius-lite) for other INT8 models. [How the approaches differ](DETAILS.md#8-other-projects-that-make-these-models-easier-to-run)

The code, text and numerical tables use the [MIT licence](LICENSE). See [NOTICE.md](NOTICE.md) for third-party credits. This project was developed with AI assistance.

[Run the tests](tests/) with `python -m pip install pytest` and `python -m pytest tests`. Some tests require Villa's Python package.
