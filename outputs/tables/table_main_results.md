# Table 1. Overall test-split results (n = 180; higher SSIM/PSNR, lower MSE/MAE is better)

| Rank | Method | Name | SSIM mean | SSIM std | PSNR mean (dB) | PSNR std | MSE mean | MSE std | MAE mean | Time (ms/img) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  | blur | Blurred input (baseline) | 0.756 | 0.145 | 25.367 | 6.528 | 433.820 | 452.985 | 13.479 | 0.000 |
| 10 | hist_eq | Histogram Eq. (HE) | 0.415 | 0.109 | 10.225 | 3.464 | 8082.104 | 5140.781 | 69.742 | 0.065 |
| 7 | clahe | CLAHE | 0.754 | 0.138 | 24.890 | 5.909 | 434.640 | 441.532 | 13.499 | 0.233 |
| 5 | gamma | Gamma correction | 0.757 | 0.142 | 24.999 | 6.047 | 435.137 | 445.757 | 13.661 | 0.078 |
| 6 | unsharp | Unsharp masking | 0.756 | 0.145 | 25.367 | 6.528 | 433.821 | 452.985 | 13.479 | 0.378 |
| 4 | wiener | Wiener deconvolution | 0.757 | 0.137 | 24.532 | 6.051 | 484.152 | 493.515 | 14.722 | 3.934 |
| 2 | gaussian | Gaussian filtering | 0.762 | 0.146 | 25.439 | 6.627 | 434.227 | 454.249 | 13.488 | 0.339 |
| 3 | median | Median filtering | 0.760 | 0.146 | 25.424 | 6.609 | 434.596 | 455.211 | 13.488 | 1.628 |
| 9 | msr | Multi-scale Retinex | 0.707 | 0.157 | 24.425 | 6.358 | 517.100 | 527.595 | 15.668 | 30.554 |
| 8 | clahe_unsharp | CLAHE + Unsharp | 0.754 | 0.138 | 24.890 | 5.909 | 434.640 | 441.532 | 13.499 | 0.688 |
| 1 | proposed | Proposed hybrid (GD-USM) | 0.762 | 0.146 | 25.444 | 6.622 | 433.273 | 453.231 | 13.470 | 0.589 |

Rank is by mean SSIM among the enhancement methods (blurred input is the baseline, not ranked).
