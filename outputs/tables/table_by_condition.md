# Table 2. Test-split results by illumination proxy stratum

`low` = mean blurred-image luminance < 50/255, `normal` otherwise (balanced 50/50 selection; the test split contains 90 images per stratum).

| Stratum | Method | Name | n | SSIM mean | PSNR mean (dB) | MSE mean | MAE mean | ΔPSNR vs blur | ΔSSIM vs blur |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| low | blur | Blurred input (baseline) | 90 | 0.871 | 30.733 | 87.890 | 6.262 | 0.000 | 0.000 |
| low | hist_eq | Histogram Eq. (HE) | 90 | 0.335 | 7.182 | 12690.015 | 94.055 | -23.551 | -0.537 |
| low | clahe | CLAHE | 90 | 0.865 | 29.775 | 99.389 | 6.803 | -0.958 | -0.006 |
| low | gamma | Gamma correction | 90 | 0.870 | 30.001 | 95.648 | 6.747 | -0.731 | -0.001 |
| low | unsharp | Unsharp masking | 90 | 0.871 | 30.733 | 87.890 | 6.262 | 0.000 | 0.000 |
| low | wiener | Wiener deconvolution | 90 | 0.865 | 29.613 | 99.177 | 6.990 | -1.120 | -0.007 |
| low | gaussian | Gaussian filtering | 90 | 0.879 | 30.881 | 86.385 | 6.189 | 0.149 | 0.007 |
| low | median | Median filtering | 90 | 0.877 | 30.854 | 86.541 | 6.206 | 0.122 | 0.005 |
| low | msr | Multi-scale Retinex | 90 | 0.831 | 29.709 | 106.499 | 7.234 | -1.024 | -0.041 |
| low | clahe_unsharp | CLAHE + Unsharp | 90 | 0.865 | 29.775 | 99.389 | 6.803 | -0.958 | -0.006 |
| low | proposed | Proposed hybrid (GD-USM) | 90 | 0.879 | 30.881 | 86.388 | 6.188 | 0.148 | 0.007 |
| normal | blur | Blurred input (baseline) | 90 | 0.641 | 20.002 | 779.751 | 20.696 | 0.000 | 0.000 |
| normal | hist_eq | Histogram Eq. (HE) | 90 | 0.496 | 13.267 | 3474.192 | 45.429 | -6.735 | -0.145 |
| normal | clahe | CLAHE | 90 | 0.643 | 20.005 | 769.890 | 20.196 | 0.003 | 0.002 |
| normal | gamma | Gamma correction | 90 | 0.644 | 19.997 | 774.626 | 20.575 | -0.005 | 0.002 |
| normal | unsharp | Unsharp masking | 90 | 0.641 | 20.002 | 779.752 | 20.696 | -0.000 | -0.000 |
| normal | wiener | Wiener deconvolution | 90 | 0.649 | 19.451 | 869.128 | 22.453 | -0.552 | 0.008 |
| normal | gaussian | Gaussian filtering | 90 | 0.645 | 19.997 | 782.068 | 20.787 | -0.006 | 0.004 |
| normal | median | Median filtering | 90 | 0.644 | 19.993 | 782.651 | 20.769 | -0.010 | 0.003 |
| normal | msr | Multi-scale Retinex | 90 | 0.583 | 19.140 | 927.701 | 24.102 | -0.862 | -0.059 |
| normal | clahe_unsharp | CLAHE + Unsharp | 90 | 0.643 | 20.005 | 769.891 | 20.196 | 0.003 | 0.002 |
| normal | proposed | Proposed hybrid (GD-USM) | 90 | 0.646 | 20.007 | 780.159 | 20.752 | 0.005 | 0.005 |

ΔPSNR/ΔSSIM are paired mean differences against the blurred input of the same image.
