# The rules, and what happened

Every rule was written before the result that it judges. The quotes are word for word from our log of 26 and 27 December 2026; only names of agents of our work group are replaced, in square
brackets. All times are UTC and come from this log. One exception: the rule of 26 December, 14:10, for the time table stands only in this file, and our first saved copy of it is from 16:14, just after that table. Our working repository was private, so you cannot check them from outside. Corrections that we found later stand below the quotes. "AP" is average precision, "FP32" the original network, "INT8" the 8-bit version. The work was done with the help of AI agents.

| rule | written | about | result |
|---|---|---|---|
| 1 | 03:58, decision rule 05:02 | ink_9um, first INT8 version (`int8c`) | **not completed**: 8 of 11 windows; held-out loss 0.0044, one value for each sheet 0.0052 |
| 2 | 05:41 | Reader V4 | withdrawn at 06:00, nothing was run |
| 3 | 06:00 | ink_9um, second INT8 version (`int8d`), on a scroll that we had not used | **passed** 07:11 |
| 4 | 06:07, details 06:39 | Reader V5 | speed step **passed** 06:59, accuracy step **passed** 10:17 |
| 5 | 07:40 | Argus V3 | **passed** 11:48 |
| 6 | 27 Dec, 02:40 | Reader V5 with fewer tiles (less overlap) | **failed** 27 Dec, 05:18: not used |
| 7 | 27 Dec, 04:50 | Reader V5, same network without copies between memory orders | accuracy **passed** 27 Dec, 05:46; final version **passed** 08:42 |
| 8 | 27 Dec, 05:19 | Reader V5 with more overlap | **not finished**: stopped before any score |

`int8d` is the version in this package.

## Rule 1: ink_9um, first version

> Plan and acceptance rule, written before any INT8 or large-tile accuracy was seen (26 Dec 2026)
>
> - Hypothesis 1: INT8 (post-training, calibrated on CT without labels) keeps ink accuracy.
> - Hypothesis 2: larger tiles with less overlap keep ink accuracy, although InstanceNorm and per-tile robust-MAD make them a different map.
> - Metric: average precision (AP, primary), AUC and best Dice on supervised label pixels. Difference = candidate - FP32 of the same checkpoint
>   with villa tiling (128 px, stride 64).
> - A candidate passes when all three hold:
>   1. mean AP change over windows >= -0.005;
>   2. lower limit of the paired 95% CI (window as unit) >= -0.01;
>   3. no single window loses more than 0.03 AP.
> - Held-out windows (0841, 0009B, 0500P2) are reported separately from training scrolls.
> - INT8 and tile size are tested separately and together, under the same rule. Both belong to `fast`.
> - Natural yardsticks: seed42 against seed43, and a shift of the 17-layer window by one layer.
> - If plain INT8 fails, try in this order: exclude head and first 3D stem layers; accuracy-aware by layer sensitivity; bias correction / channel
>   alignment; INT8 encoder + FP32 decoder. If it still fails: stop and tell [the lead agent].
> - Depth direction: the better one of the two for the FP32 baseline. Candidates never choose it.
> - Windows: 1536x1536 px, chosen by a rule on labels only.
>   Training scrolls (design choices allowed): 0139_w016, 1667_w029, 0814_46527, paris4_w00, n0139_w035, n0139_w044.
>   Held out: 0841_w00, 0841_ag1, 0841_ag2, 0009b, 0500p2_-1. (0841_w00 and 0841_ag1 are partly the same sheet: also report them as one unit.)
> - Calibration CT comes from other segments: 1667_w013, paris4_w05, 0139_w043, native 0139 w040.
> - Speed: area per CPU-second, and wall time with 4 threads under the bench lock, interleaved, for default CLI (torch.compile), tuned torch,
>   PR #2453 and this work; also with VNNI off (AVX2 only).

At 05:02:

> 05:02 UTC, decision rule for the label run, written when stage_d had 0 label rows (no label number for `int8c` exists):
> 1. `int8c` (sha256 of the weights starts with 3f4b338df8991393) is the only candidate. It alone decides if INT8 passes. It was chosen without
>    labels, on 16 calibration tiles, by its probability error against FP32.
> 2. All other variants (plain INT8, 256 px tiles, stride 96) only explain the result. If `int8c` fails and another one passes, that is a new
>    hypothesis and needs new windows. No change to another variant because of its label AP.
> 3. Order: FP32, int8c, seed43 and the one-layer shift on all 11 windows first, then the rest.
> 4. Held-out windows and training scrolls are reported apart, also with 0841_w00 and 0841_ag1 as one unit.
> 5. The test is `experiments/accept.py`: paired 95% t interval, unit = window, a verdict only when all 11 windows exist.
> Label numbers known at this time (all on seed42): FP32, plain INT8 and INT8 "nohead" on 0139_w016 and 0841_ag2; `int8q` (an older relative of
> int8c), 256 px tiles (FP32 and int8q) and FP32 stride 96 on 0841_ag2. FP32 stride 96 already loses 0.035 AP there, over the single-window limit.

**Changes and results.** Before 05:02 the candidate changed from plain INT8 to `int8q` to `int8c`, by the error against FP32 on calibration tiles, without labels. One
held-out label result of `int8q` was already visible then. At 06:00 we stopped the label run early:

> Shortened label run (order of [the lead agent], because the held-out result counts and a better target exists): FP32 and int8c are finished only for
> 0841_w00 and 0841_ag1; seed43, the one-layer shift and the training windows paris4_w00, n0139_w035, n0139_w044 are not run. The rule for all
> 11 windows is therefore "not completed", not "passed".

Result:

> 06:21 UTC, int8c label run is closed: 8 of 11 windows. Held out (all 5 windows): mean AP -0.0044, 95% CI [-0.0086, -0.0002], worst -0.0079; blank papyrus
> called ink at 80% recall 47.29% -> 47.31%. With 0841_w00+ag1 as one sheet: -0.0052 [-0.0097, -0.0006], over the limit. Training scrolls (3 of 6): -0.0001.
> The rule for 11 windows: NOT COMPLETED. Wording: "small loss on held-out scrolls". int8c is only the first try; it is not shipped.

The wording was fixed before the last windows:

> How the seed42 result will be worded (decided before the last windows): the held-out group comes first. If its mean AP change is below -0.005, the
> text says "small loss on held-out scrolls", not "equivalent", also when the mean of all 11 windows passes.

## Rule 2: Reader V4 (withdrawn)

> 05:41 UTC, SECOND RULE, for INT8 of Reader V4 (`rv4_int8c`). Written before any Reader V4 label number exists in this track.
> - Recipe: the same as int8c, without a new selection. Same code (`cpu_ink/int8.py`: first 3D, first 2D and last convolution in FP32), ranges from 32
>   CT tiles (384 px) of the same four calibration segments, no labels. There is one candidate and no second try on these windows.
> - Deciding windows (9), from the two scrolls that none of the four models trained on:
>   PHerc0841: 0841_w00, 0841_ag1, 0841_ag2 (1536 px). PHerc1447: w058 (2944,1472) (3008,2240) (2944,3008), w060 (768,3008) (2816,2240)
>   (2816,1472) (768 px, human labels; chosen by labelled area and rendered by [another agent], layers 9-25, normal depth order).
> - Same limits: mean AP change >= -0.005, lower limit of the paired 95% t interval >= -0.01, no window below -0.03. Unit = window.
> - Also reported: each scroll alone, and one value for each sheet (0841_w00+ag1, 0841_ag2, 1447 w058, 1447 w060), because windows of one sheet are
>   not independent. If the mean of one of the two scrolls is below -0.005, the text says "small loss on PHerc...", also when the rule passes.
> - The other eight windows are only information: Reader V4 trained on PHerc0009B and PHerc0500P2 and on the training scrolls.
> - Known before this rule: [the lead agent] saw FP32 Reader V4 AP on 0841-ag2 (0.732). [Another agent] saw Reader V3 and seed42 on the 1447 windows.
>   Nobody has INT8 numbers for Reader V4.

> The rule for INT8 of Reader V4 is withdrawn. Nothing was run. Argus V3 takes its place, with the same rule text and windows.

## Rule 3: ink_9um, second version

> `int8d` = int8c with asymmetric ranges, nothing else changed. Frozen now (weights file sha256 748d75c032f8d103). Chosen without labels.
>
> THIRD RULE, one test, written before any label is read for int8d: seed42 FP32 against int8d on the six PHerc1447 windows (two sheets, human labels,
> never used in this track). Same limits: mean AP change >= -0.005, lower limit of the paired 95% t interval >= -0.01, no window below -0.03. Also
> reported: one value for each sheet, and the share of blank papyrus called ink at 80% recall. int8c runs beside it only for comparison.
> Results on the windows that are already used (0841, 0009B, 0500P2) are shown as "seen before", not as proof.
>
> History of int8d, for the README: the recipe was improved AFTER labelled results of int8c on 0841, 0009B and 0500P2 were seen. PHerc1447 was not used for that.

Result:

> 07:11 UTC, int8d label test (THIRD RULE, one run, seed42, six PHerc1447 windows of 768 px): PASS. Mean AP +0.0006, 95% CI [-0.0021, +0.0032], worst -0.0027, blank
> called ink at 80% recall 47.72% -> 47.69%, 1.86x less CPU time. Per sheet: w058 +0.0019, w060 -0.0008 (two sheets are too few for an interval).
> Beside it int8c: mean -0.0027 [-0.0049, -0.0005]. So the improvement that was chosen without labels also shows on labels. int8d replaces int8c.

**The older windows.** Rule 3 also says that `int8d` results on the windows that were already used are shown as "seen before". An independent review found that this was never done. Written at 14:36,
before any `int8d` label number on these windows exists:

> One run of int8d (weights 748d75c032f8d103, unchanged) on the five held-out windows of rule 1 (0841_w00, 0841_ag1, 0841_ag2, 0009b, 0500p2_-1), with the stored layer directions and the same scoring as int8c.
> It cannot prove anything new, because the recipe was improved after the int8c results on these windows. The result is shown in the README, also if it is bad: "seen before", with the mean, the interval,
> the mean with 0841_w00+ag1 as one sheet, and the blank papyrus called ink at 80% recall. If one of the two means is below -0.005, the README says "small loss on these windows".

Result:

> 16:17 UTC, int8d on the five older windows ("seen before", one run, weights 748d75c032f8d103): mean AP -0.0039, 95% CI [-0.0074, -0.0005], worst -0.0077. With 0841_w00+ag1 as one sheet:
> -0.0041 [-0.0079, -0.0003]. Blank papyrus called ink at 80% recall 47.29% -> 47.53%. Both means are inside -0.005, but the loss is real, and only a little smaller than the loss of int8c
> on the same windows (-0.0044 and -0.0052). So the better result of int8d on PHerc1447 does not show here to the same degree.

## Rule 4: Reader V5

First we had only measured the original network on a CPU, with this rule: build it only if FP32 in OpenVINO is 1.5 times faster. It was not (06:06). Then:

> 06:07 UTC, FOURTH RULE, INT8 for Reader V5, written before any INT8 number for V5 exists. [The lead agent] changed the earlier rule ("no INT8 for V5 if FP32
> is not 1.5x faster") after seeing the FP32 result: 64% of the time is in convolutions (profile at 128 px), which is the part that INT8 can speed up.
> 1. Speed probe, at most 45 minutes of work: the frozen int8d recipe with no new choices. Calibration on CT of scrolls outside the test set, no labels. The
>    depth interpolation and the last layer stay FP32. Go on only if CPU time is at least 1.8x lower than the FASTEST PyTorch setting found (allocator,
>    channels_last, torch.compile), on real CT, 5 repeats. AVX2-only is reported too.
> 2. If it passes: labels on the four scrolls that V5 never used (PHerc0841, 1447, 0306B, 0846B), against the published V5 maps, FP32 checked for equality on
>    one page. Mean AP change >= -0.005, no scroll below -0.01, blank called ink at 80% recall at most +0.5 points on the mean. One run, one version.
> 3. If a step fails, V5 is closed for good and the README says so.
>
> 06:08 UTC, how the frozen recipe is applied to V5, fixed before any INT8 number of V5. On ink_9um three layers stay FP32. V5 is several networks in one
> graph, so the same rule is said by role: a convolution stays FP32 if it reads raw CT (1 input channel), or gives the logit or offset (2D, 1 output
> channel), or reads depth-pooled features. On ink_9um this gives exactly the same 68 INT8 layers. Speed does not depend on the range values, so the
> speed probe uses ranges from 4 tiles; if it passes, the ranges are made again from 64 tiles of 384 px, as the recipe says, before any label is read.
>
> 06:39 UTC, details of step 2 for V5 INT8 (accuracy), fixed before any accuracy number of V5 INT8 on labels exists. Used only if the speed probe passes.
> - Pages: the public KALAMOS test pages (21 layers, CC BY-NC 4.0) of the four scrolls that V5 never used, first volume of each scroll only (the other
>   volumes show the same sheets again): PHerc0841 12, PHerc0306B 14, PHerc0846B 5, PHerc1447 2 = 33 pages. All of them, no selection.
> - Reading: the author's own `read_slab` (reader-v5 6b9b3d2), forward layer order, 1 pass, 50% overlap. Only the network call is replaced.
> - Reference: the published Reader V5 maps in the same pack (FP32, made by the author of KALAMOS). First an equality check: my FP32 OpenVINO graph on
>   one whole page (PHerc0846B, the first page).
> - Numbers for each scroll: AP, AUC and blank called ink at 80% recall over all labelled pixels of its pages together (some pages have almost no
>   ink). The mean counts each scroll once. Labels: 1447, 0306B, 0846B drawn by hand; 0841 from the ink map of a finer scan.
> - Ranges: 64 tiles of 384 px from the KALAMOS pages of PHerc0139, PHerc0343P and PHerc0009B (first volume, real 21 layers, no labels read), seed 0,
>   second half of each group of 32 reversed in depth, as in the int8d recipe.
> - Limits as written above: mean AP change >= -0.005, no scroll below -0.01, blank called ink at most +0.5 points on the mean.

Result of step 1:

> 06:59 UTC, V5 INT8 speed probe (step 1): PASS. 384 px tile, 1 thread, CPU s per tile, 2 real tiles per run, order reversed in every second round, load 5-13:
> | CPU instructions | fastest PyTorch (allocator + channels_last) | OpenVINO FP32 | INT8 | INT8 against PyTorch |
> |---|---|---|---|---|
> | AVX512 + VNNI, 5 rounds | 18.96 (17.12-20.11) | 15.89 (15.33-16.30, 3 rounds) | 9.30 (8.94-9.44) | 2.04x (pairs 1.81-2.25) |
> | AVX2 only, 2 rounds | 28.8 (25.5-32.1) | not measured | 19.2 (18.8-19.6) | 1.50x (pairs 1.36, 1.63) |
> With the single fastest PyTorch run of all sessions (17.11 s): 1.84x. Against OpenVINO FP32 it is 1.7x, against PyTorch as it is (median 21.4 s) 2.3x.
> Peak memory 1.9 GB (PyTorch 2.4 GB). Output on these 2 tiles against FP32: mean |dp| 0.0023, max 0.018, correlation 0.9999 (ranges from 4 tiles).
> The probe ran before the int8d label test, because long jobs wait until 07:10 UTC. No label was read.

Corrections, found by an independent review after the accuracy test (raw rows: `results/v5_tile_speed.jsonl`):

- The channels-last setting was not the fastest. Its first run (17.64 s) was left out without a note; with it the median of 6 runs is 18.3 s. The memory setting alone has a median of 17.67 s
  (17.11, 17.67, 17.82). Against that, INT8 is **1.90x** faster, not 2.04x. The step needed 1.8x, so it still passes.
- "PyTorch as it is (median 21.4 s)": the raw file has two runs, 26.0 and 20.9 s. We do not use 21.4 s or 2.3x.
- The load during the AVX2 runs was 10 to 18, not 5 to 13.
- The profile behind "64% of the time" was not kept.

**Two corrections to the plan**, before any INT8 map and before any score:

> 07:21 UTC, V5 equality check, PASS: my FP32 OpenVINO graph in the author's `read_slab` against the published Reader V5 map, whole page PHerc0846B ...0001-0 (0.72
> megapixels, 15 tiles, no labels read): on papyrus mean |dp| 0.0005, 99% 0.0016, max 0.0037, correlation 0.99999.
> Correction 1: the pages need `reverse` layer order (text side in the higher layers). The plan above said "forward"; that gives correlation 0.23.
> Correction 2: the first version of the check stopped the run, because the published maps are 0 outside the papyrus mask (`valid`). The check and the score
> now use this mask for both maps. Both corrections were made before any INT8 map and before any score.

> 07:24 UTC, FAILED START of the V5 INT8 run (found by [the lead agent], not by me): at 07:22 the script stopped after one second. The calibration step looked for the pages
> of PHerc0139, 0343P and 0009B in the wrong folder and got an empty list, and `| grep` hid the exit code. Fixed: right folder, a stop if a scroll has no
> page or not 21 layers (8 + 8 + 18 pages of the first volume), and `set -eo pipefail`. Started again at 07:23. No map and no score existed, so the
> protocol is unchanged.
>
> Intervals for the V5 score, fixed while no INT8 page exists: 2,000 draws of whole pages (PHerc1447: blocks of 640 px, it has two pages), the same draw for
> both maps. They are reported; the limits above decide.
>
> 07:41 UTC, INT8 weights of Reader V5 are frozen before any map: ranges from 64 tiles, 218 layers, 1,181 CPU s; sha256 of the weights starts with 6879a3bd2b3b5e53,
> of the ranges file with 012022366163f034. The run over all 33 pages started, two processes from both ends of the list, one lock file for each page.

Result of step 2:

> 10:17 UTC, V5 INT8 accuracy (FOURTH RULE, step 2; one version, one run, scored once when all 33 pages existed): **PASS**.
> | scroll | pages | AP FP32 -> INT8 (95% interval of the change) | AUC | blank called ink at 80% recall |
> |---|---|---|---|---|
> | PHerc0841 | 12 | 0.7728 -> 0.7718, -0.0010 (-0.0023 to +0.0002) | 0.8977 -> 0.8978 | 16.33% -> 16.38% |
> | PHerc1447 | 2 | 0.7168 -> 0.7143, -0.0025 (-0.0042 to -0.0008) | 0.8410 -> 0.8390 | 30.11% -> 30.49% |
> | PHerc0306B | 14 | 0.3715 -> 0.3718, +0.0002 (-0.0030 to +0.0058) | 0.7977 -> 0.7969 | 41.48% -> 41.68% |
> | PHerc0846B | 5 | 0.6340 -> 0.6356, +0.0015 (-0.0022 to +0.0076) | 0.8981 -> 0.8983 | 15.44% -> 15.33% |
> | mean over scrolls | 33 | **-0.0004 (-0.0018 to +0.0017)**, limit -0.005; worst scroll -0.0025, limit -0.01 | -0.0007 | **+0.13 points** (-0.05 to +0.28), limit +0.5 |
> 1,394 tiles, 9.50 CPU s per tile. A small loss on PHerc1447 is real by its interval. FP32 = the published maps. Weights 6879a3bd2b3b5e53, unchanged since 07:41.
> The ranges file is now in the package (cpu_ink/ranges/f0b95b10be83ffdf.json).

## Rule 5: Argus V3

> 07:40 UTC, FIFTH RULE, INT8 for Argus V3 (ruiconte, MIT), written before any INT8 number for this model exists. Recipe: int8d, unchanged code (cpu_ink/int8.py), ranges from 64
> CT tiles (384 px) of the same calibration segments, no labels. One version, one run. Deciding windows: 0841_w00, 0841_ag1, 0841_ag2 (1536 px) and the six PHerc1447
> windows (768 px); Argus V3 never used these two scrolls (its card). Tiles 384 px, 50% overlap. Limits as before: mean AP change >= -0.005, lower limit of the
> paired 95% t interval >= -0.01, no window below -0.03 (rule `unseen` in experiments/accept.py). One value for each sheet is reported beside it. It runs after V5.

Result:

> 11:48 UTC, INT8 for Argus V3 (FIFTH RULE, one run): PASS. 9 windows: mean AP -0.0004, 95% CI [-0.0018, +0.0009], worst -0.0024; PHerc0841 -0.0006, PHerc1447 -0.0004; one value for
> each of 4 sheets -0.0003 [-0.0016, +0.0010]; blank called ink at 80% recall +0.11 points; 2.09x less CPU time than FP32 in OpenVINO. Weights file c47fa4c6c62606ae.

## Rule 6: Reader V5 with fewer tiles (failed)

Written on 27 December at 02:40 UTC, before any number:

> Why: Reader V5 reads tiles of 384 px with 50% overlap, so inside a large sheet each pixel is calculated four times. The author's program has the option `--overlap`, but we found no test of what less overlap costs
> (README files of reader-v5, reader-v5-fast, sheetstream, vesuvius-lite, ink-sdk, 27 Dec). FP32 users and GPU users can use the result too.
> 1. Tuning (labels are read): the first-volume KALAMOS pages of PHerc0139 (8), PHerc0343P (8) and PHerc0009B (every second one in the order of pages.json: 9 of 18), all 1536 x 1536 px. V5 knows sheets of these scrolls. INT8 network, unchanged. Candidates:
>    - fixed overlap 1/3, 1/4, 1/8 and 0 (a new tile every 256, 288, 336, 384 px);
>    - adaptive: first the tiles of overlap 0; then every other tile of the 50% grid whose area holds, in the first map, at least 0.1% of its papyrus pixels with probability above t, for t = 0.2, 0.3, 0.5.
>    Choice: the candidate with the fewest tiles for which the change of AP against the 50% grid (same INT8 network) is at least -0.002 on the mean of the three scrolls and at least -0.005 on each scroll. If none passes, stop.
>    For the adaptive kind the tiles are counted on the tuning pages; fixed and adaptive are compared by this count.
> 2. Test, one time, one setting: the same 33 pages of the four scrolls that V5 never used, against the published FP32 maps (50% overlap), so the loss of INT8 and of fewer tiles count together. Limits as in Rule 4:
>    mean AP change >= -0.005, no scroll below -0.01, blank papyrus called ink at 80% recall at most +0.5 points. These pages were used one time before for INT8 at 50%; no choice was made on them.
> 3. If it passes: option in the program, wall time measured with the same setting also for PyTorch (the honest comparison), and the text says which part comes from INT8 and which part from fewer tiles.
>    Default stays 50% unless the test passes; the author's result can always be had with --overlap 0.5.
> 4. Known weakness: small pages have more border, where all settings see a pixel one time. The pages of 0841 and 1447 are large enough for the normal grid, those of 0306B and 0846B are not (last tile is pushed inside).
>    So the result for 0841 and 1447 is also given alone.

Tuning, 25 pages of scrolls that Reader V5 knows (`results/v5_overlap_tuning.json`): a new tile every 256, 288, 336 and 384 px changed the mean AP by -0.0048, -0.0085, -0.0013 and -0.0096. The adaptive kinds
passed but saved at most 19% of the tiles. Then we wrote, at 04:28 UTC and before the test:

> By the rule the test setting is 336 px. Warning, written before the test: the order is not logical (336 px has less overlap than 288 px and 256 px, which fail), and the intervals are about 0.01 wide. The pass can be luck: the place of
> the tiles alone moves AP by some thousandths. On pages of 1536 px, 288 and 336 px also have the same number of tiles.
> **Stricter rule, before the test:** 336 px counts as passed only if it is inside the limits of point 2 AND 288 px is inside the same limits on the same test pages. If only one of the two passes, the result is "not proved", the default stays
> at 50%, and the table is reported as information.

Result of the test, 33 pages of four scrolls that Reader V5 never used (`results/v5_overlap_test.json`): **both settings failed.** 336 px: mean AP -0.034 (95% interval -0.042 to -0.021), worst scroll -0.093. 288 px: mean AP -0.016
(-0.023 to -0.006), worst scroll -0.035. The table is in `DETAILS.md`, section 3.

## Rule 7: Reader V5 without copies between memory orders

The cause and the change are in `DETAILS.md`, section 6. On the way we found that eight small convolutions along the depth, which now really ran in INT8, moved the map (mean difference to FP32 on one tile 0.0049, not 0.0015 as before). They
stay in FP32. Written on 27 December at 04:50 UTC, when single tiles had been timed and compared, but nothing had been scored on labels:

> Rule, before the final version is timed or scored:
> 1. FP32: largest difference to the released `exact` map at most 1 of 255 grey levels, on 6 tiles of tuning pages. If not, not used.
> 2. INT8: mean difference to FP32 on the same tiles at most 1.1 times that of the released INT8 network.
> 3. Then the 33 test pages again, one time, with the limits of Rule 4 (mean AP change >= -0.005, no scroll below -0.01, blank called ink <= +0.5 points). This is a check that nothing broke; no choice depends on it.
> 4. Time as before: quiet machine, whole command, pairs with PyTorch, 1, 2 and 4 threads, laptop only if the user connects it again.

Results:

- Points 1 and 2, 6 tiles: FP32 at most 0.14 of 255 grey levels. INT8: mean difference 0.00179, before 0.00188.
- Point 3, one run, 05:46 UTC: **passed.** Mean AP -0.0006 (95% interval -0.0021 to +0.0016), worst scroll -0.0027, blank papyrus called ink +0.09 points. The version before had -0.0004, -0.0025 and +0.13 points
  (`results/v5_score_before.json`). These 33 pages were used for both versions; no choice was made on them.
- Point 4: times below.

**One more change after this result.** Written at 08:06 UTC, after a first complete time table (see "Third table" below) and before the final version was scored or timed with whole commands:

> With 4 threads the gain was smaller than expected. Reason: OpenVINO splits the mean of a whole channel between threads only by blocks of 16 channels, so the largest layers (16 channels) used one thread. Change: mean over each
> layer in depth first, then over depth and group. One tile, 4 threads, 8 mixed rounds: 1.53 -> 1.42 s. Same formula, FP32 even closer to the released map.
> Final version. Again: tests, points 1 and 2, the 33 pages (point 3, same limits; the numbers of the final version count, also if they are worse), then the whole time table with the same rule. No more changes after this, except faults.

Results of the final version: points 1 and 2: FP32 at most 0.005 of 255 grey levels, INT8 mean difference 0.00178. Point 3: 33 pages, one run, 08:42 UTC: **passed.** Mean AP -0.0003 (95% interval -0.0017 to +0.0019),
worst scroll -0.0025, blank papyrus called ink +0.13 points (`results/v5_score.json`). The scores of the version in between are in `results/v5_score_between.json`.

## Rule 8: Reader V5 with more overlap

Written on 27 December at 05:19 UTC, before any number:

> Rule 6 shows that on new scrolls the map gets better with more overlap up to 50%. Does it go on? The time that Rule 7 saves could pay for it.
> One setting: a new tile every 128 px (`--overlap 0.6667`), about 2.1 times as many tiles. INT8 network of Rule 7, the same 33 pages, against the published FP32 maps at 50%. One run, no choice of a setting.
> Claimed as an improvement only if: mean AP change > 0 with a 95% interval above 0, no scroll below -0.005, and blank papyrus called ink not higher on the mean. Known weakness: these pages were used several times now; no choice was
> made on them for this question except the idea itself. If it fails, one line in DETAILS.md says so.

Result: none. At 11:01 UTC we stopped the calculation after 6 of the 33 pages to save time. Nothing was scored, so we do not know the answer, and the package claims nothing about it.

## Wall time of the whole command

The plan was 3 rounds for each number of threads. This is what we did:

> 11:47 UTC, quiet wall-time table for Reader V5 (whole command, one full page of PHerc0846B, 0.72 megapixels, 0.63 cm2; at most 0.04 busy cores before each run; 24 runs, all kept in
> results/v5_wall.jsonl). Median wall time, PyTorch with 1 tile per batch -> INT8 (default): 4 threads 117 -> 60 s (1.96x, 3 runs each), 2 threads 167 -> 104 s (1.61x, 3 and 2 runs),
> 1 thread 272 -> 141 s (1.93x, 1 run each). Peak memory 2.3 -> 1.9 GB. The author's command as it is: 128 s and 6.2 GB at 4 threads (1 run). PyTorch with 4 tiles per batch: 113 s at 4
> threads (5.9 GB), 194 s at 2 threads. Changes during the window, after the first times were seen: the baseline became 1 tile per batch (fair for time and memory), and rounds were
> dropped to fit into 48 minutes. Headline: 1.6 to 2 times faster for the whole command, not the 2.04x of one tile.

(This file is now `results/v5_wall_first.jsonl`.)

An independent review then found two faults: OpenVINO tied its threads to fixed cores, and the baseline (weights in channels-last layout) was not the fastest PyTorch setting. So we measured
the table again. The rule, written at 14:10, before the first run of the new table:

> - Page and command: as before (one full page of PHerc0846B, 0.63 cm2, layer order given, converted network already in the cache). New: thread pinning is off in cpu-ink.
> - Commands: `author` (the author's command as it is, 6 tiles per batch), `torch1` and `torch4` (1 or 4 tiles per batch, with the memory setting of villa PR #2452 and nothing else), `exact`, `int8`
>   (both 1 tile at a time, the default).
> - Cells: 4 threads all five, 2 threads all without torch4, 3 rounds each; then 1 thread torch1 and int8, 2 rounds. Every second round goes in the reverse order. No cell is added or dropped.
> - A run counts if it ends without an error and other programs use at most 0.25 cores on average while it runs. Another run is made in place of a run that does not count. All rows stay in the raw
>   file with round number, load, and use of the machine by other programs.
> - The table gives median and range (lowest to highest) of the wall time. "Faster by" is the ratio of the medians; beside it the lowest and highest ratio of two runs of the same round.
> - The first line of the README gives the lowest and highest ratio of medians over the thread numbers, against the faster PyTorch setting with this memory setting at that thread number. If a number
>   is worse than in the first table, it still replaces the first table.
> - Busy machine: the same with two other programs that only count (no fixed core), torch1 and int8, 4 and 2 threads, 2 rounds. It is a separate table and never used for the first line.

Result of the new table (39 runs: 31 quiet, 8 busy; all rows are now in `results/v5_wall_old_machine.jsonl`):

- Every run ended without an error, and other programs used at most 0.07 cores in the quiet runs. So no run was replaced.
- INT8 against the faster PyTorch setting that was measured at that thread number: 1.89x with 4 threads (single rounds 1.78 to 1.99), 2.02x with 2 threads (1.81 to 2.05), 1.75x with 1 thread
  (1.74 to 1.76). First line of the README at that time: 1.7 to 2 times. With 2 threads and 1 thread, `torch4` was not a part of this table, as the rule says.
- For 4 threads this is a little lower than in the first table (1.96x), for 2 threads higher (1.61x before), for 1 thread lower (1.93x before).
- Busy machine: 2.10x with 2 threads and 3.90x with 4 threads. As the rule says, these numbers are not used for the first line.

**Third table, for the version without copies between memory orders.** Our cloud machine was replaced by another one (Intel Xeon 2.10 GHz with AMX instructions, 4 cores, 260 MB of cache), so old and new times cannot be
mixed, and all programs were timed again. The rule, written on 27 December at 05:15 UTC, before the first whole command:

> Rule for the table:
> - Main table: AMX switched off for all programs (`ONEDNN_MAX_CPU_ISA=AVX512_CORE_VNNI`), because the first line of the README is for normal computers. Same page (PHerc0846B, 15 tiles), same commands and same way of counting as in the
>   rule of 26 December, 14:10. New command `int8_old`: the released version (commit 87b1f9f) with its own converted network.
> - Cells: 4 threads author, torch1, torch4, exact, int8_old, int8, 3 rounds; 2 threads torch1, torch4, exact, int8_old, int8, 3 rounds; 1 thread torch1, torch4, int8, 2 rounds. (torch4 now for each number of threads, so that the
>   baseline is always the best setting that we know.)
> - Second table: a page of the size of a real reading job (PHerc0841, 1536 x 1536 px, 49 tiles): 4 threads torch1, torch4, int8, 2 rounds. Third table: main page with all instructions (AMX), 4 threads, torch4, int8_old, int8, 2 rounds.
> - A run counts under the same conditions as before (other programs at most 0.25 cores). First line of the README: lowest and highest ratio of medians of the main table against the faster PyTorch setting at each number of threads.
>   If a number is worse than the one in the README now, it still replaces it.

What happened:

1. **05:48 to 06:03 UTC, a first try, stopped after 15 runs.** INT8 with 4 threads was slower than we expected: 53 s for PyTorch, 33 s for INT8 (1.62x). We stopped to look for the reason. The runs of cpu-ink had to compile the network again,
   because the stored network of OpenVINO was from another instruction set. The rule says that it is already stored. So we started the whole table again, with one run of cpu-ink before each block to store it.
2. **06:23 to 07:40 UTC, a complete table (51 quiet runs).** INT8 against the faster PyTorch setting: 1.83x with 4 threads, 2.01x with 2, 2.32x with 1. Then came the last change of Rule 7, so everything had to be measured again.
3. **08:42 to 10:16 UTC, the final table (59 runs), with the version of today and the same rule**: 39 runs of the main table, 6 with the larger page, 6 with AMX, 8 on a busy machine. We added the busy machine (two other programs, 4 and 2 threads,
   `torch1` and `int8`, 2 rounds) to the plan at 08:18, before this table started. Every run ended without an error, and other programs used at most 0.03 cores in the quiet runs. So no run was replaced.

All rows of 1 and 2 are in `results/v5_wall_superseded.jsonl`, those of 3 in `results/v5_wall.jsonl`.

Result of the final table: INT8 against the faster PyTorch setting: 2.37x with 4 threads (single rounds 2.20 to 3.05), 2.33x with 2 threads (2.25 to 2.60), 2.47x with 1 thread (2.31 to 2.62). Larger page: 2.32x. With AMX: 2.73x. Busy
machine: 6.05x with 4 threads and 2.26x with 2 threads.

**The README does not follow the rule here, because the rule gives a number that is too good.** By the rule, its first line would be "2.3 to 2.5 times". But PyTorch with 4 threads was slower in the final table (55 to 86 s) than in the two tables
before (53 to 62 s), although nothing in its commands had changed. So we decided, after we saw the numbers, to use the median of all PyTorch runs of that day: 1.97x, 2.32x and 2.31x with 4, 2 and 1 threads. First line of the README: 2 to 2.3
times.

## PHercMANBp (DETAILS.md, section 9)

The rule for the back of the sheets, written on 27 December at 01:35 UTC, after the front maps and before any number of the back:

> The back of the sheet ("forward") should have no text. Compare on the back the same pairs as on the front: Argus scan 1 / scan 2, ink_9um scan 1 / scan 2, Argus / ink_9um in one scan, and V5 / Argus where V5
> "forward" exists. 1. If the agreement between MODELS on the back is as high as on the front (difference below 0.15 in the median of the sheets), the agreement of the models is NOT evidence for ink, and the text
> must say so. 2. Also report the strength: the share of the sheet above probability 0.5 for front and back.

Result: the difference is 0.00 and 0.02 for the two pairs of models on all 11 sheets, so the agreement is not evidence for ink.
