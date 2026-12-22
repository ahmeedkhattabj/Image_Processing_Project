# Table 4. Paired comparison: proposed GD-USM hybrid vs every other method

| Other method | Name | ΔSSIM (proposed − other) | CI low | CI high | Proposed better (%) | ΔPSNR (dB) | CI low | CI high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hist_eq | Histogram Eq. (HE) | 0.3468 | 0.3136 | 0.3805 | 99.4444 | 15.2192 | 13.8098 | 16.6083 |
| clahe | CLAHE | 0.0078 | 0.0056 | 0.0101 | 70.0000 | 0.5536 | 0.4224 | 0.6884 |
| gamma | Gamma correction | 0.0054 | 0.0044 | 0.0065 | 76.6667 | 0.4446 | 0.3439 | 0.5481 |
| unsharp | Unsharp masking | 0.0059 | 0.0050 | 0.0068 | 88.3333 | 0.0763 | 0.0530 | 0.1001 |
| wiener | Wiener deconvolution | 0.0052 | 0.0004 | 0.0098 | 71.1111 | 0.9123 | 0.7803 | 1.0476 |
| gaussian | Gaussian filtering | 0.0003 | 0.0002 | 0.0004 | 55.0000 | 0.0049 | 0.0025 | 0.0072 |
| median | Median filtering | 0.0018 | 0.0013 | 0.0022 | 81.1111 | 0.0203 | 0.0118 | 0.0295 |
| msr | Multi-scale Retinex | 0.0556 | 0.0513 | 0.0603 | 100.0000 | 1.0191 | 0.8854 | 1.1696 |
| clahe_unsharp | CLAHE + Unsharp | 0.0078 | 0.0056 | 0.0101 | 70.0000 | 0.5536 | 0.4224 | 0.6884 |

Positive ΔSSIM/ΔPSNR means the proposed hybrid scores higher on average; “Proposed better (%)” is the share of test images on which it has the higher SSIM.
