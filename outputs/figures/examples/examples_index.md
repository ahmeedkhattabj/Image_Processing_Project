# Visual comparison examples (held-out test split, n = 180)

Ten examples selected deterministically per stratum by the SSIM gain of the proposed hybrid over the blurred input: two largest gains, two largest losses and the median-gain image in each stratum.

| # | Figure | Image ID | Stratum | Gain rank | Stratum n | Proposed ΔSSIM | Mean blur luminance | Selection rationale |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | figures/examples/comparison_01.png | grab3407 | low | 1 | 90 | 0.0203 | 48.7300 | largest gain in stratum (rank 1/90) |
| 2 | figures/examples/comparison_02.png | grab5377 | low | 2 | 90 | 0.0182 | 46.0700 | 2nd largest gain in stratum (rank 2/90) |
| 3 | figures/examples/comparison_03.png | grab3022 | low | 46 | 90 | 0.0069 | 36.8600 | median-gain image in stratum (rank 46/90) |
| 4 | figures/examples/comparison_04.png | grab1049 | low | 89 | 90 | -0.0045 | 49.2100 | 2nd largest loss in stratum (rank 89/90) |
| 5 | figures/examples/comparison_05.png | grab1106 | low | 90 | 90 | -0.0048 | 47.8600 | largest loss in stratum (rank 90/90) |
| 6 | figures/examples/comparison_06.png | grab4728 | normal | 1 | 90 | 0.0298 | 85.1800 | largest gain in stratum (rank 1/90) |
| 7 | figures/examples/comparison_07.png | grab4745 | normal | 2 | 90 | 0.0274 | 97.2500 | 2nd largest gain in stratum (rank 2/90) |
| 8 | figures/examples/comparison_08.png | grab8087 | normal | 46 | 90 | 0.0041 | 127.5800 | median-gain image in stratum (rank 46/90) |
| 9 | figures/examples/comparison_09.png | grab642 | normal | 89 | 90 | -0.0079 | 105.6600 | 2nd largest loss in stratum (rank 89/90) |
| 10 | figures/examples/comparison_10.png | grab460 | normal | 90 | 90 | -0.0119 | 120.2400 | largest loss in stratum (rank 90/90) |

Each figure shows the blurred input, all ten enhancement methods and the sharp reference with per-tile SSIM and PSNR.
