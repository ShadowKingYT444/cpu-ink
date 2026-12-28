# cpu-ink: what the licence covers

The MIT License in [LICENSE](LICENSE) covers the code, the texts and the tables of measured numbers in this repository. It does not cover the pictures in `figures/`.

## Code of other people

Two parts of this package come from other projects. Both projects use the MIT licence with the same text
as in LICENSE. Their copyright notices are:

- villa_patch/0002-openvino-int8.patch changes files of villa (github.com/ScrollPrize/villa) and has lines of them:
  Copyright (c) 2024 Vesuvius Challenge
  It also has lines of villa PR #2453 (OpenVINO backend) by divyadityabhardwaj.
- focus_along_depth in cpu_ink/reader_v5.py does the same as AutoFocus.forward of Reader V5
  (github.com/DomRusso2/reader-v5) and was written from it:
  Copyright (c) 2026 Domenico Russo

## Pictures

The files in figures/ are under CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/).
They show CT of the Vesuvius Challenge open data (CC BY-NC 4.0), labels by Youssef Nader (CC BY-NC 4.0)
and Jeff Chen (MIT), and published maps from the KALAMOS test pages by AndreasHad (CC BY-NC 4.0).

## Not in this package

Model weights, scans, labels and test pages. Each has its own licence; for example, the weights of
Reader V5 are CC BY-NC 4.0 by Domenico Russo.
