# Grayscale License Plate Image Enhancement for Improved Character Recognition

**Image Processing course project — Performance Task (15 marks) — LPBlur dataset**

| Item | Details |
| --- | --- |
| **Course** | Image Processing |
| **Assignment** | Performance task: Image Processing Course Project (`image student project 27.pdf`) |
| **Project title** | Grayscale License Plate Image Enhancement for Improved Character Recognition |
| **Group size** | 5–6 students (see [Group members and contributions](#13-group-members-and-contributions)) |
| **Deadline** | 27/12/2026 |
| **Dataset** | LPBlur — [haoyGONG/LPDGAN](https://github.com/haoyGONG/LPDGAN) · paper: [arXiv:2404.13677](https://arxiv.org/abs/2404.13677) (IJCAI 2024) |
| **Language / stack** | Python 3.10+ (tested on 3.14.7), NumPy, OpenCV, Pillow, Matplotlib, pandas; CPU only |
| **Final report** | [`docs/Final_Report.pdf`](docs/Final_Report.pdf) |
| **Presentation** | [`docs/Presentation.pptx`](docs/Presentation.pptx) · [`docs/Presentation.pdf`](docs/Presentation.pdf) |
| **How to run** | [`how_to_run.md`](how_to_run.md) — setup, quick start, full pipeline, report/deck rebuild and troubleshooting |
| **GUI runner** | [`runner.py`](runner.py) — `python runner.py`: Tkinter GUI to open any photo, choose a method, tune parameters live, compare against a sharp reference and save the result |
| **Method reference** | [`functions.md`](functions.md) — every enhancement method with its formula, full code, line numbers and call sites |

> **Read this first.** Every number, table and figure in this README is produced by the code in this
> repository and stored under `outputs/` and `configs/`. The study is deliberately honest about what
> classical grayscale enhancement can and cannot do on LPBlur: the proposed hybrid improves *pixel
> fidelity* to the sharp reference by a small but statistically consistent margin, while **no classical
> method makes the blurred plates machine-readable for a modern OCR engine**. Section
> [6. Discussion](#6-discussion) explains why, and which conclusions follow for the course task.

---

## Key findings

1. **Dataset audit.** The released LPBlur archive actually contains **10,408 pairs of 350 × 150 RGB JPEGs**
   (the brief and paper state 10,288 pairs of 224 × 112), with **no condition labels**
   (normal / low-light / rainy) and **no plate transcriptions**. We report this discrepancy openly and
   define an explicit, reproducible *low-light proxy*: mean BT.601 luminance of the blurred input below
   50/255 (2,118 of 10,408 pairs, 20.3 %). No rainy subset can be identified from the archive.
2. **Leakage-free protocol.** A class-balanced subset of **600 pairs** (300 low-light + 300 normal-light
   proxy, seed 42) was split 70/30 within each stratum into **420 validation pairs** (used for all
   hyperparameter selection) and **180 held-out test pairs** (90 + 90). The test split is never touched
   by the tuning code; the frozen configuration is stored in `configs/tuned_params.json`.
3. **Ten classical methods, CPU only.** Histogram equalisation (HE), CLAHE, gamma correction, unsharp
   masking (USM), Wiener deconvolution with a linear-motion PSF, Gaussian filtering, median filtering,
   multi-scale Retinex (MSR, an extension), CLAHE + USM, and the **proposed GD-USM hybrid**
   (Gaussian denoise → unsharp mask). All are implemented in `lp_enhance/methods.py`.
4. **Held-out fidelity (n = 180).** The proposed GD-USM ranks first with mean SSIM **0.762** vs **0.756**
   for the blurred input (paired ΔSSIM = **+0.0059**, 95 % bootstrap CI [0.0050, 0.0068]; better on
   **88.3 %** of images), PSNR **25.44** vs **25.37 dB** (Δ = +0.076 dB, CI [0.053, 0.100]) and mean MSE
   **433.27** vs **433.82** (mean per-image relative MSE reduction **1.67 %**, CI [1.15, 2.20] %; the
   change in the aggregate mean MSE is −0.13 %). The gain comes almost entirely from **mild low-pass denoising**:
   Gaussian filtering alone reaches SSIM 0.762, and the hybrid's margin over it is tiny
   (ΔSSIM = +0.0003, CI [0.0002, 0.0004], better on 55.0 %).
5. **What does not work.** Global HE (SSIM 0.415, PSNR 10.23 dB) and MSR (SSIM 0.707, PSNR 24.43 dB)
   damage fidelity; CLAHE, gamma and blind Wiener deconvolution do not beat the blurred baseline on
   average PSNR; at the tuned parameters USM is practically an identity operation. No single method
   wins every image: per-image SSIM winners are Gaussian 63, Wiener 47, proposed 43, CLAHE 35,
   CLAHE + USM 30, median 12, gamma 2.
6. **Readability (OCR probe, 36 hand-transcribed held-out plates).** No classical enhancement makes the
   blurred plates readable to RapidOCR: the blurred input, nine methods and the proposed hybrid produce
   **no OCR text at all** (coverage 0 %); only blind Wiener deconvolution detects partial text on 3/36
   normal-light plates (coverage 8.3 %, exact match 0 %, CER 0.972). Even the **sharp references** reach
   only 69.4 % coverage, 25.0 % exact match and CER 0.437 (low-light sharp plates: 41.2 % coverage,
   5.9 % exact).
7. **Takeaway.** Classical grayscale enhancement can slightly increase pixel-level similarity to the
   sharp reference and suppress noise, but it cannot restore characters that motion blur has destroyed.
   Recovering readability on LPBlur requires learning-based deblurring or stronger priors, and
   evaluation should report task-level readability next to PSNR/SSIM/MSE.

---

## Contents

- [Key findings](#key-findings)
- [1. Overview](#1-overview)
- [2. Assignment compliance checklist](#2-assignment-compliance-checklist)
- [3. Dataset](#3-dataset) — [3.1 Provenance](#31-provenance) · [3.2 Archive audit](#32-what-the-released-archive-actually-contains) · [3.3 Subset and splits](#33-low-light-proxy-subset-and-splits) · [3.4 Grayscale conversion](#34-grayscale-conversion) · [3.5 Degradation analysis](#35-degradation-and-intensity-analysis)
- [4. Methodology](#4-methodology) — [4.2 Methods](#42-enhancement-methods) · [4.3 Metrics](#43-quality-metrics) · [4.4 Tuning](#44-tuning-protocol-validation-only) · [4.5 OCR probe](#45-ocr-readability-probe-optional)
- [5. Results](#5-results) — [5.1 Validation](#51-validation-and-selected-parameters) · [5.2 Overall test](#52-held-out-test-results-overall) · [5.3 By stratum](#53-results-by-illumination-proxy-stratum) · [5.4 Paired tests](#54-paired-statistical-comparisons) · [5.5 Winners](#55-per-image-winners) · [5.6 OCR](#56-ocr-readability-results) · [5.7 Examples](#57-qualitative-comparison-10-license-plate-examples) · [5.8 SSIM maps](#58-local-ssim-maps)
- [6. Discussion](#6-discussion)
- [7. Limitations and future work](#7-limitations-and-future-work)
- [8. Reproducibility](#8-reproducibility)
- [9. Deliverables map](#9-deliverables-map)
- [10. Repository structure](#10-repository-structure)
- [11. References](#11-references)
- [12. Data citation and academic integrity](#12-data-citation-and-academic-integrity)
- [13. Group members and contributions](#13-group-members-and-contributions)

---

## 1. Overview

Automatic license plate recognition (ALPR) degrades when plates are captured under motion blur, low
light, low contrast and compression noise. This project asks a focused question:

> **Can classical grayscale image enhancement improve the quality and the character readability of
> blurred license-plate crops, measured against their paired sharp references?**

The project answers it with a complete, reproducible experimental pipeline:

- **Data.** 600 LPBlur pairs (blurred + aligned sharp reference), converted to 8-bit grayscale with the
  same BT.601 luminance transform, described by a manifest with intensity and sharpness statistics.
- **Methods.** Ten classical enhancement/restoration methods spanning global and local contrast, point
  transforms, spatial sharpening, linear smoothing, frequency-domain deconvolution, illumination
  normalisation, and two hybrids (one of them proposed here).
- **Selection.** Every hyperparameter is chosen by grid search on 420 validation images only, ranked
  by mean SSIM (tie-breaks: PSNR, MSE), then frozen.
- **Evaluation.** The frozen pipeline is scored once on 180 held-out test images with MSE, PSNR, MAE
  and SSIM, paired bootstrap confidence intervals, per-stratum analysis, and per-image winner counts.
- **Readability probe (optional per the brief).** A RapidOCR pipeline with a fixed, label-free,
  validation-selected front-end measures detection coverage, exact plate match, character error rate
  (CER) and edit distance on 36 held-out plates transcribed by hand from the sharp references.
- **Visual evidence.** Ten full comparison panels (12 tiles each: blurred input, all ten methods and
  the sharp reference), dataset/intensity figures, tuning curves, metric charts and local SSIM maps.

Everything runs on CPU in Python; the core pipeline needs only `numpy`, `opencv-python`, `pillow`,
`matplotlib` and `pandas`; RapidOCR is an optional extra.

---

## 2. Assignment compliance checklist

| Brief requirement (source: `image student project 27.pdf`) | How it is met | Evidence |
| --- | --- | --- |
| Task 1 — select at least 500 LPBlur pairs | 600 pairs (300 low-light + 300 normal-light proxy), deterministic seed 42 | `data/manifest.csv`, `data/subset/` |
| Task 1 — convert blurred and reference images to grayscale | Identical BT.601 luma transform for both members of every pair; lossless PNG caches | `lp_enhance/grayscale.py`, `data/processed/gray/` |
| Task 1 — display and compare blurred images with sharp references | Dataset example figure + every comparison panel shows the blurred input and sharp reference side by side | `outputs/figures/fig01_dataset_examples.png`, `outputs/figures/examples/` |
| Task 1 — analyse degradation and intensity distributions | Full archive audit, luminance histograms, sharpness (gradient-energy) statistics, proxy strata | `data/data_audit.json`, `fig02_intensity_analysis.png`, §3.5 |
| Task 2 — implement at least four techniques from the list | **Ten** methods: HE, CLAHE, gamma, USM, Wiener, Gaussian, median, plus MSR, CLAHE + USM and the proposed GD-USM | `lp_enhance/methods.py`, §4.2 |
| Task 3 — compare enhanced outputs with the sharp references | Full-reference metrics for all methods and every example tile; qualitative panels include failure cases | §5.2–5.8, `outputs/tables/` |
| Task 3 — which method improves character visibility / handles low light / reduces blur without noise / preserves edges | Direct answers supported by per-stratum metrics, per-image winners, examples and the OCR probe | §6.1–6.6 |
| Task 4 — evaluate PSNR, SSIM and MSE | All three (plus MAE) on 180 held-out pairs, with confidence intervals and paired tests | Tables 1–4, §5.2–5.4 |
| Task 4 — compare character readability before and after enhancement (OCR optional) | OCR probe on 36 hand-transcribed held-out plates before/after all methods and on the sharp oracle | §4.5, §5.6, `fig08`, `fig09`, `outputs/ocr_summary.csv` |
| Deliverable 1 — source code (MATLAB or Python) | Python package `lp_enhance` + data scripts + 82 automated tests | `lp_enhance/`, `scripts/`, `tests/` |
| Deliverable 2 — visual comparison of at least 10 examples | 10 panels (`comparison_01.png` … `comparison_10.png`), each with blur, all 10 methods and sharp reference | §5.7, `outputs/figures/examples/` |
| Deliverable 3 — tables with PSNR, SSIM, MSE | Main, by-stratum, paired-improvement and pairwise tables in Markdown and CSV | `outputs/tables/` |
| Deliverable 4 — discussion of advantages and limitations | Per-method assessment, threats to validity, limitations and future work | §6.7–6.8, §7, report §7–8 |
| Deliverable 5 — final report | Methodology, implementation, results, conclusions, references (PDF) | `docs/Final_Report.pdf` |
| Deliverable 6 — presentation | Editable 16:9 deck and PDF export | `docs/Presentation.pptx`, `docs/Presentation.pdf` |
| Constraint — grayscale processing is mandatory | Every processed image is 8-bit grayscale; colour appears only in plots and in the illustrative RGB dataset figure | `lp_enhance/grayscale.py`, `lp_enhance/methods.py` |
| Constraint — use the corresponding sharp images as ground truth | All metrics and the OCR target use the paired sharp reference | `lp_enhance/metrics.py`, §4.3 |
| Constraint — do not use test images for parameter tuning | Tuning stage loads only `split == "tune"`; frozen configuration is checked before evaluation | `lp_enhance/tuning.py`, `lp_enhance/evaluation.py` (§4.4) |
| Constraint — deep learning is optional, not a replacement | No deep-learning enhancement is used; the only learned component is the off-the-shelf OCR engine in the optional readability probe | §4.5 |
| Suggested workflow — Retinex, MAE, OCR | MSR implemented (extension); MAE reported next to MSE/PSNR/SSIM; OCR probe included. LPIPS is not used (see §7) | §4.2, §4.3, §4.5 |

---

## 3. Dataset

### 3.1 Provenance

- **Dataset:** LPBlur (*License Plate Blur*), a large-scale paired license-plate deblurring dataset
  captured with a dual-camera system, introduced in Gong et al., *A Dataset and Model for Realistic
  License Plate Deblurring*, IJCAI 2024 ([arXiv:2404.13677](https://arxiv.org/abs/2404.13677)).
- **Official repository:** <https://github.com/haoyGONG/LPDGAN> (code and Google Drive link to
  `LPBlur.zip`, about 112 MB zipped / ~1 GB extracted).
- **Archive layout:** two folders, `blur/` and `sharp/`, with identically named files `grabN.jpg`.
  The full archive is **not** committed to this project; it can be re-downloaded with
  `python scripts/download_data.py`. Only the selected 600-pair subset is included in `data/subset/`.
- **License / usage:** the data belong to the original authors and are used here for non-commercial
  coursework only; see the repository for the exact terms.

### 3.2 What the released archive actually contains

The brief (following the paper) describes 10,288 pairs at 224 × 112 with normal-light, low-light and
rainy conditions. The **released** archive differs in ways that matter for the experimental design, so
we audited it file by file (`scripts/select_subset.py` → `data/data_audit.json`):

| Property | Brief / paper | Released archive (audited) |
| --- | --- | --- |
| Number of pairs | 10,288 | **10,408** paired files (20,816 images, 0 blur-only, 0 sharp-only, 0 invalid) |
| Crop size | 224 × 112 | **350 × 150** for every image |
| Encoding | — | RGB JPEG for every image (20,816 / 20,816) |
| Condition labels | normal-light, low-light, rainy | **none** — only the `blur/` and `sharp/` folders |
| Plate transcriptions | none | none |

Consequences, stated openly:

- **Low-light is a proxy.** LPBlur ships no condition metadata, so we define a *low-light proxy* from
  the image itself: mean BT.601 grayscale luminance of the **blurred** input below **50 / 255**. In the
  full archive this selects **2,118 of 10,408 pairs (20.35 %)**; the counts at nearby thresholds are
  1,325 (40), 2,118 (50), 2,906 (60) and 3,690 (70). The threshold was fixed before any tuning.
- **Rainy conditions cannot be analysed** because the archive contains no way to identify rainy images.
  No claim about rain is made anywhere in this project.
- **Resolution mismatch.** All experiments use the released 350 × 150 crops; nothing is resized.

### 3.3 Low-light proxy, subset and splits

`scripts/select_subset.py` builds the subset deterministically (`random.Random(42)`):

- **600 pairs** = 300 low-light proxy + 300 normal-light proxy, sampled without replacement from the
  respective pools (2,118 low / 8,290 normal).
- **Stratified 70 / 30 split within each stratum** (one shuffle per stratum, seeded):
  - `tune` — validation only, used for every hyperparameter decision: **420 pairs** (210 low + 210 normal);
  - `test` — held out until final evaluation: **180 pairs** (90 low + 90 normal).
- Every statistic needed later is stored in `data/manifest.csv` (self-describing `#` header comments
  followed by one row per pair).

| Stratum (subset, n = 600) | Mean blur luminance | Mean sharp luminance | Std blur → sharp | Gradient blur → sharp |
| --- | --- | --- | --- | --- |
| Low-light proxy (n = 300) | 35.09 | 36.15 | 14.17 → 15.12 | 1.78 → 2.55 |
| Normal-light proxy (n = 300) | 108.05 | 110.29 | 43.77 → 46.86 | 4.30 → 7.72 |
| All selected pairs (n = 600) | 71.57 | 73.22 | 28.97 → 30.99 | 3.04 → 5.14 |

Selected luminance ranges: low-light proxy 12.97–49.93, normal-light proxy 50.05–232.63. Across the
subset, the sharp reference has on average **1.69 ×** the gradient energy of the blurred input
(5.14 vs 3.04 in mean per-image mean-gradient units), and 97.8 % of pairs have a sharper reference than
input. The sharp and blurred members have nearly the same mean brightness (73.2 vs 71.6), i.e. the
degradation is dominated by motion blur and loss of high-frequency contrast, not by a global exposure
change.

### 3.4 Grayscale conversion

Both members of each pair are converted with the **same** ITU-R BT.601 luma transform
(`lp_enhance/grayscale.py`):

```
Y = round(clip(0.299 · R + 0.587 · G + 0.114 · B, 0, 255))      → uint8
```

- RGB images are read with Pillow; the weights are applied to float values and rounded/clipped to
  `uint8`. The blurred and the sharp image of a pair always go through the identical function.
- Grayscale results are cached as lossless PNG files in `data/processed/gray/{blur,sharp}/<id>.png`
  (`python -m lp_enhance prepare`), and all tuning/evaluation/visualisation code loads those files.
- Every enhancement method and every metric operates on 2-D `uint8` arrays. Colour is used only in
  plots and in the illustrative RGB pair figure `fig01_dataset_examples.png` (the brief asks to
  display the original blurred crops next to their sharp references).

### 3.5 Degradation and intensity analysis

![Dataset examples: blurred inputs (top) and aligned sharp references (bottom)](outputs/figures/fig01_dataset_examples.png)

*Figure 1 — Six tune-split pairs (3 low-light proxy, 3 normal-light proxy) shown as original RGB crops
with their mean, standard deviation and gradient energy. Motion blur smears strokes horizontally and
lowers local contrast while the overall brightness stays roughly unchanged.*

![Intensity distributions and sharpness statistics](outputs/figures/fig02_intensity_analysis.png)

*Figure 2 — (a) Average intensity histogram of blurred vs sharp grayscale images; (b) distribution of
per-image mean luminance with the 50/255 proxy threshold; (c) blurred vs sharp gradient energy with the
line y = x; (d) mean gradient energy by stratum and sharpness state.*

**Observations.** (i) The blurred and sharp intensity histograms nearly coincide in position and spread;
blur redistributes energy from sharp edges into mid-tones, it does not simply darken the plate.
(ii) The selected subset is bimodal by construction (mean blur luminance ≈ 35 vs ≈ 108), which makes
the low-light proxy analysis balanced rather than dominated by the (larger) normal-light pool.
(iii) Low-light plates have intrinsically lower gradient energy in both blur and sharp
(1.78 / 2.55) than normal-light plates (4.30 / 7.72), so absolute sharpness numbers are not directly
comparable across strata — this is why all metrics in §5 are reported per stratum as well as overall.

---

## 4. Methodology

### 4.1 Pipeline at a glance

```
LPBlur.zip
   │  scripts/download_data.py      (official Google Drive link)
   ▼
data/LPBlur/{blur,sharp}            full archive, not shipped
   │  scripts/select_subset.py      audit + deterministic balanced subset + stratified split
   ▼
data/data_audit.json                archive audit (10,408 pairs, 350×150, luminance stats)
data/manifest.csv                   600 selected pairs: split, stratum, intensity/sharpness stats
data/subset/{blur,sharp}/           600 original RGB pairs
   │  python -m lp_enhance prepare  BT.601 grayscale (identical for blur and sharp), lossless PNG
   ▼
data/processed/gray/{blur,sharp}/   600 + 600 cached grayscale PNGs
   │  python -m lp_enhance tune     grid search on the 420-image TUNE split only
   ▼
configs/tuned_params.json           frozen parameters + validation scores + protocol metadata
outputs/tuning_results.csv          361 candidate rows (ranked); outputs/tuning_summary.csv
   │  python -m lp_enhance evaluate frozen parameters applied once to the 180-image TEST split
   ▼
outputs/metrics_per_image.csv       1,980 rows = 180 images × (blur + 10 methods)
outputs/metrics_summary.csv, metrics_by_condition.csv, outputs/tables/*
   │  python -m lp_enhance visualize  figures from the saved CSV outputs
   ▼
outputs/figures/fig01…fig09 + examples/comparison_01…10.png
   │  (optional, CPU) python -m lp_enhance ocr    RapidOCR readability probe
   ▼
configs/ocr_protocol.json, outputs/ocr_results.csv (432 rows), outputs/ocr_summary.csv, fig08–fig09
   │  python scripts/build_report.py / scripts/build_presentation.py
   ▼
docs/Final_Report.pdf, docs/Presentation.pptx, docs/Presentation.pdf
```

### 4.2 Enhancement methods

All methods live in `lp_enhance/methods.py`, take a `uint8` grayscale image, return a `uint8` grayscale
image of the same shape, and are dispatched uniformly by `apply_method(name, image, params)`. Float
intermediate results are rounded with `np.rint` and clipped to `[0, 255]`. Parameters are listed with
the values selected on the validation split (§5.1). For the exact code of every method — with
formulas, line numbers and call sites — see [`functions.md`](functions.md).

| # | Method (key) | Family | Operation | Selected parameters |
| --- | --- | --- | --- | --- |
| 1 | Histogram equalisation (`hist_eq`) | global contrast | OpenCV `equalizeHist` (global CDF mapping) | none |
| 2 | CLAHE (`clahe`) | local contrast | contrast-limited adaptive HE with contextual tiles and bilinear interpolation | `clip_limit=0.5`, `tile_size=8` |
| 3 | Gamma correction (`gamma`) | point transform | `s = 255 · (r/255)^γ` through a 256-entry LUT | `gamma=0.95` |
| 4 | Unsharp masking (`unsharp`) | spatial sharpening | `I + λ (I − G_σ * I)` with detail threshold | `amount=0.1`, `sigma=0.5`, `threshold=0.0` |
| 5 | Wiener deconvolution (`wiener`) | frequency restoration | `W = conj(H) / (abs(H)^2 + K)` with a linear-motion PSF | `length=31`, `angle=7.5`, `k=0.1` |
| 6 | Gaussian filtering (`gaussian`) | smoothing / denoising | isotropic `G_σ` convolution | `sigma=2.3` |
| 7 | Median filtering (`median`) | non-linear denoising | `k × k` running median, odd `k` | `ksize=9` |
| 8 | Multi-scale Retinex (`msr`) | illumination normalisation (extension) | mean of `log(1+I) − log(1+G_σ*(1+I))` over three scales, moment-matched | `sigma_small=30`, `sigma_mid=100`, `sigma_large=250`, `std_scale=1.0` |
| 9 | CLAHE + USM (`clahe_unsharp`) | hybrid | CLAHE followed by USM | `clip_limit=0.5`, `tile_size=8`, `amount=0.1`, `sigma=0.5`, `threshold=0.0` |
| 10 | **Proposed GD-USM** (`proposed`) | hybrid (denoise → sharpen) | Gaussian `G_σ` followed by USM `(amount, σ_usm)` | `sigma=2.3`, `amount=0.25`, `sigma_usm=2.0`, `threshold=0.0` |

**Method notes.**

- **HE** maps intensities through the global cumulative histogram. It maximises global contrast but
  ignores local content and cannot recover blurred strokes; on plates it tends to saturate background
  and amplify noise.
- **CLAHE** (Zuiderveld, 1994; `cv2.createCLAHE`) clips each contextual tile histogram at `clip_limit`
  (relative to the mean bin count), redistributes the clipped mass, and interpolates between tile
  mappings. Lower `clip_limit` means gentler enhancement.
- **Gamma correction** uses a single lookup table: `γ < 1` lifts shadows, `γ > 1` darkens them; it has
  no spatial effect and cannot change blur.
- **USM** adds a scaled high-pass residual. With `threshold > 0`, details smaller than the threshold are
  left untouched (noise suppression). The Gaussian blur inside USM uses reflect-101 borders.
- **Wiener deconvolution** assumes `g = h * f + n` with white noise of noise-to-signal ratio `K`. The
  PSF `h` is a *linear-motion* kernel of `length` pixels at `angle` degrees: the continuous line segment
  is sampled at sub-pixel spacing (`max(64, 64·length)` samples) and splatted bilinearly onto the pixel
  grid (`motion_psf`), giving smooth, centrally symmetric kernels. The image is mirror-padded by 24 px
  on each side, transformed with OpenCV's float32 DFT (`cv2.dft`), multiplied by `W`, inverse-transformed
  (`cv2.idft`, scaled) and cropped back. No PSF estimation is performed: the length, angle and `K` are
  grid-searched on validation data. Because the PSF is symmetric, ±angle are mirror images, so the
  angle grid covers a fan around the dominant horizontal motion direction.
- **Gaussian** and **median** filters are denoising baselines ("where appropriate" in the brief): they
  are not deblurring methods, but they test whether suppressing residual noise/JPEG artefacts moves the
  image closer to the reference under fidelity metrics. Gaussian uses float32 filtering with
  reflect-101 borders; median uses `cv2.medianBlur`.
- **MSR** (extension suggested in the brief's workflow; Jobson et al., 1997) estimates reflectance as
  `R = (1/3) Σ_σ [ln(1 + I) − ln(1 + G_σ * (1 + I))]` for `σ ∈ {30, 100, 250}`. Raw Retinex output has
  arbitrary brightness, so it is affinely mapped before clipping to have the **same mean** as the input
  and `std_scale ×` its global standard deviation (`std_scale = 1.0` or `1.15` in the grid). This avoids
  letting an arbitrary tone remapping dominate the pixel metrics.
- **CLAHE + USM** tests whether local contrast restoration followed by edge sharpening helps.
- **Proposed GD-USM** is a two-stage *denoise-then-sharpen* hybrid:
  `I₁ = G_σ * I`, then `I₂ = I₁ + λ · (I₁ − G_σ_usm * I₁)`. Stage 1 suppresses JPEG noise and small
  spurious details that sharpening would otherwise amplify; stage 2 restores character-stroke edges
  attenuated by the denoising. Both stages are tuned **jointly** on the validation split by recombining
  the top-3 Gaussian configurations with a compact USM grid (§4.4), so the label "proposed" is earned by
  validation rank, not assumed.

### 4.3 Quality metrics

Implemented in `lp_enhance/metrics.py` and unit-tested against independent references
(`tests/test_metrics.py`). All metrics compare an enhanced (or blurred) `uint8` image `x` with the
paired sharp reference `y`:

| Metric | Definition | Direction | Notes |
| --- | --- | --- | --- |
| **MSE** | `(1/HW) Σ (x − y)²` | lower better | in squared intensity units, 0–65,025 |
| **PSNR** | `10 · log10(255² / MSE)` dB | higher better | `+∞` when MSE = 0 (identical images) |
| **MAE** | `(1/HW) Σ abs(x − y)` | lower better | extra, suggested in the brief's workflow |
| **SSIM** | `[(2μxμy + C₁)(2σxy + C₂)] / [(μx² + μy² + C₁)(σx² + σy² + C₂)]` | higher better, ≤ 1 | `C₁ = (0.01·255)²`, `C₂ = (0.03·255)²` |

- **SSIM configuration** follows Wang et al. (2004): 11 × 11 Gaussian window with σ = 1.5, `K₁ = 0.01`,
  `K₂ = 0.03`, data range `L = 255`, reflect-101 borders, evaluated at every pixel to give a full-size
  SSIM map, then averaged. The Gaussian is separable and is applied as two 1-D passes with
  `cv2.sepFilter2D`, which is mathematically identical to filtering with the 2-D Gaussian outer product.
- **Reference caching.** Because every method is compared against the same sharp reference, the
  reference-only SSIM terms (local means, variances and `(μy)²` terms) are precomputed once per image
  (`ReferenceStats`), making each evaluation ≈ 2.8 ms. The cache is bit-exact equivalent to calling
  `ssim(image, reference)` directly (tested).
- **Uncertainty.** Overall means in the main table use the analytic 95 % CI (normal approximation,
  `mean ± 1.96 · s/√n`). All **paired** comparisons (method vs blurred input, proposed vs other methods)
  and the OCR rates use a **percentile bootstrap** with 4,000 resamples and a fixed seed (42), which
  respects the pairing and does not assume normality. "Better (%)" is the share of test images on which
  the method has the higher SSIM / PSNR or the lower MSE.
- **Per-image winners** credit every method that attains the best value on an image for a metric; ties
  (for example, practically identical outputs from CLAHE and CLAHE + USM) are credited to each tied
  method, so winner counts sum to more than 180.
- **Runtime** is measured per image during the test evaluation on the machine described in §8.5
  (single-threaded Python loop, Intel Core i5-10500H). The blurred baseline has no processing time.

### 4.4 Tuning protocol (validation only)

The protocol is implemented in `lp_enhance/tuning.py` and can be summarised in four rules:

1. **Only validation data.** `stage_tune` calls `load_split(manifest, "tune")` (420 grayscale pairs); it
   never loads the test split, and `tests/test_tuning.py` asserts that tuning ignores other splits.
2. **Exhaustive grid search per method** (stage 1), then a **second stage** for the two hybrids that
   recombines the top-ranked component configurations with a compact USM grid. 361 candidate rows in
   total are written to `outputs/tuning_results.csv`; the ranked best per method to
   `outputs/tuning_summary.csv`.
3. **Ranking key.** Mean validation **SSIM** (higher is better), tie-break mean **PSNR** (higher), then
   mean **MSE** (lower). All metrics are averaged over the 420 tuning images against their sharp
   references. The unenhanced blurred input is scored for reference but is not a candidate.
4. **Freeze and guard.** The selected parameters are written to `configs/tuned_params.json` together
   with protocol metadata (`selection_split: "tune"`, `test_split_used_for_tuning: false`, search-space
   sizes, validation scores). `run_evaluation` refuses to run if that metadata indicates test-split
   leakage (`_ensure_frozen_protocol`).

| Method | Grid searched (stage 1: 241 configurations; stage 2: 120) | Candidates |
| --- | --- | --- |
| `hist_eq` | no free parameters | 1 |
| `clahe` | `clip_limit` ∈ {0.5, 0.75, 1.0, 1.5, 2.0, 3.0} × `tile_size` ∈ {4, 8, 16} | 18 |
| `gamma` | `gamma` ∈ {0.8, 0.85, 0.9, 0.95, 1.05, 1.1, 1.2} | 7 |
| `unsharp` | `amount` ∈ {0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5} × `sigma` ∈ {0.5, 0.8, 1.0, 1.5, 2.0} × `threshold` ∈ {0} | 35 |
| `wiener` | `length` ∈ {2, 5, 11, 15, 21, 25, 31, 37} px × `angle` ∈ {−15°, −7.5°, 0°, 7.5°, 15°} × `k` ∈ {0.003, 0.03, 0.1, 0.3} | 160 |
| `gaussian` | `sigma` ∈ {0.5, 0.8, 1.0, 1.2, 1.5, 1.8, 2.0, 2.3, 2.6, 3.0} | 10 |
| `median` | `ksize` ∈ {3, 5, 7, 9} | 4 |
| `msr` | (`sigma_small`, `sigma_mid`, `sigma_large`) ∈ {(10, 40, 120), (15, 60, 180), (30, 100, 250)} × `std_scale` ∈ {1.0, 1.15} | 6 |
| `clahe_unsharp` | top-3 CLAHE configurations × USM grid (`amount` ∈ {0.1, 0.25, 0.5, 0.75, 1.0} × `sigma` ∈ {0.5, 0.8, 1.5, 2.0}, `threshold=0`) | 60 |
| `proposed` | top-3 Gaussian configurations × the same 20-point USM grid | 60 |

Tuning took **577.2 s** on the test machine (the Wiener grid dominates; a cached input-DFT trick in
`_tune_wiener` computes each blurred image's FFT once instead of 160 times). A few selected values sit
on a grid boundary — CLAHE `clip_limit = 0.5` (lowest), median `ksize = 9` (highest), USM
`amount = 0.1` (lowest), Wiener `k = 0.1` (second largest). They point consistently towards *weak*
processing. We report them as selected and did **not** extend the grids after looking at test results,
because that would amount to tuning on the test split; grid extension is listed as validation-only
future work in §7.

![Validation tuning curves](outputs/figures/fig03_tuning_curves.png)

*Figure 3 — Every candidate configuration ranked by mean validation SSIM (420 tune images). The star
marks the selected configuration of each method. Methods whose best candidate sits far above the rest
(HE, MSR, Wiener) show how sensitive they are to their hyperparameters; CLAHE, gamma and USM have flat
curves near the top, i.e. their selected settings are barely different from the blurred input.*

### 4.5 OCR readability probe (optional)

PSNR/SSIM/MSE measure *fidelity to the sharp reference*, not whether a reader can extract the plate.
To address "compare character readability before and after enhancement" (Task 4) we add an independent
**OCR probe** (`lp_enhance/ocr.py`, optional extra `requirements-ocr.txt`). It is designed to avoid
test-set leakage and to be honest about its own limits:

- **Engine.** RapidOCR 1.2.3 on ONNX Runtime 1.32.0 (CPU), with its built-in text detector and
  recogniser. The detector can split one plate into several boxes; boxes are sorted left to right,
  adjacent fragments are merged with suffix/prefix overlap removal, and the reported confidence is the
  character-weighted mean of the fragment scores. OCR is run on CPU, single-threaded.
- **Fixed front-end.** To keep the comparison fair, the *same* lightweight front-end is applied to every
  image (blurred baseline, all ten methods and the sharp reference) before the engine sees it. Four
  candidate front-ends are available:

  | Protocol | Grayscale → engine input |
  | --- | --- |
  | `raw` | grayscale, replicated to 3-channel BGR, no contrast processing |
  | `clahe4` | CLAHE (clip 2.0, 4 × 4 tiles), replicated to BGR |
  | `clahe8` | CLAHE (clip 2.0, 8 × 8 tiles), replicated to BGR |
  | `clahe4_x2` | CLAHE (clip 2.0, 4 × 4 tiles), 2 × bicubic upscale, replicated to BGR |

- **Label-free protocol selection on validation data.** The protocol is chosen on **24 sharp references
  from the tune split** (NumPy seed 42) using a label-free score: mean per-image
  `confidence × number of recognised characters` (0 for an empty reading). This rewards both output
  coverage and recogniser certainty without using any transcription, and it never touches test data.
  The selected protocol is frozen in `configs/ocr_protocol.json`.

  | Candidate | Label-free score | Coverage | Mean confidence | Selected |
  | --- | --- | --- | --- | --- |
  | `raw` | 3.04 | 0.708 | 0.508 | |
  | `clahe4` | 4.17 | 0.833 | 0.625 | |
  | `clahe8` | **4.22** | 0.833 | **0.627** | **yes** |
  | `clahe4_x2` | 4.21 | 0.833 | 0.616 | |

- **Ground truth (hand-transcribed).** LPBlur ships no transcriptions. Forty candidates (20 low + 20
  normal) were drawn once from the 180-image test split with `numpy.random.default_rng(2026)`; a human
  transcribed the plate strings from the sharp references. Four candidates that were visually
  ambiguous or partly cropped were discarded (`grab6989`, `grab10254`, `grab8790`, `grab10583`), leaving
  **36 labelled held-out plates: 19 normal-light + 17 low-light proxy** (`data/ocr_ground_truth.csv`).
  Labels are stored without dots/separators.
- **Comparisons.** Both strings are normalised before comparison (Unicode NFKC, upper-case, keep
  `0-9`, `A-Z` and CJK characters, drop dots, hyphens, spaces and other punctuation). The measures are
  **coverage** (share of images with any OCR text), **exact match** (identical normalised string),
  **CER** = Levenshtein edit distance / reference length, and **mean edit distance**. Exact match and
  CER carry 95 % percentile-bootstrap CIs (4,000 resamples, seed 42).
- **What it can and cannot show.** With n = 36 the probe is indicative, not a benchmark: the sharp
  references themselves are only partly readable to this engine (see §5.6), the fixed `clahe8`
  front-end was chosen on sharp references, and results are specific to RapidOCR. Its value is
  comparative and directional — it asks whether *any* classical method gives the engine a foothold that
  the blurred input does not.

---

## 5. Results

All test results below come from `outputs/metrics_per_image.csv` (1,980 rows), `outputs/metrics_summary.csv`,
`outputs/metrics_by_condition.csv`, the four generated tables in `outputs/tables/` and
`outputs/ocr_summary.csv`. Run `python -m lp_enhance evaluate` (≈ 16 s) to regenerate them from the
frozen configuration.

### 5.1 Validation and selected parameters

Validation split (n = 420: 210 low + 210 normal), mean metrics against the sharp references; `blur`
is the unenhanced reference point. Selected parameters are those with rank 1 by mean SSIM.

| Method | Selected parameters | Candidates | Val SSIM ↑ | Val PSNR (dB) ↑ | Val MSE ↓ |
| --- | --- | --- | --- | --- | --- |
| *Blurred input (baseline)* | — | — | 0.7741 | 26.38 | 366.36 |
| `hist_eq` | — | 1 | 0.3973 | 9.69 | 8835.98 |
| `clahe` | `clip_limit=0.5, tile_size=8` | 18 | 0.7711 | 25.78 | 368.21 |
| `gamma` | `gamma=0.95` | 7 | 0.7744 | 25.94 | 367.78 |
| `unsharp` | `amount=0.1, sigma=0.5, threshold=0.0` | 35 | 0.7741 | 26.38 | 366.36 |
| `wiener` | `length=31.0, angle=7.5, k=0.1` | 160 | 0.7715 | 25.43 | 416.88 |
| `gaussian` | `sigma=2.3` | 10 | 0.7802 | 26.48 | 365.72 |
| `median` | `ksize=9` | 4 | 0.7787 | 26.46 | 365.77 |
| `msr` | `sigma=(30, 100, 250), std_scale=1.0` | 6 | 0.7266 | 25.41 | 431.80 |
| `clahe_unsharp` | `clip_limit=0.5, tile_size=8, amount=0.1, sigma=0.5, threshold=0.0` | 60 | 0.7711 | 25.78 | 368.21 |
| **`proposed`** | `sigma=2.3, amount=0.25, sigma_usm=2.0, threshold=0.0` | 60 | **0.7804** | **26.49** | **365.10** |

The validation ranking (proposed > Gaussian > median > gamma ≈ unsharp ≈ blur > Wiener > CLAHE ≈
CLAHE + USM > MSR > HE) is reproduced on the held-out split, which is the expected behaviour of a
leakage-free protocol. Note that validation `blur` (0.7741) differs from test `blur` (0.756) because
the two splits contain different images — both were drawn from the same strata with the same size.

### 5.2 Held-out test results: overall

n = 180 (90 low + 90 normal). Mean values against the sharp reference; rank is by mean SSIM among the
enhancement methods. Standard deviations, 95 % CIs and medians are in
[`outputs/tables/table_main_results.md`](outputs/tables/table_main_results.md) and the CSV files.

| Rank | Method | SSIM ↑ | PSNR (dB) ↑ | MSE ↓ | MAE ↓ | Time (ms/img) |
| --- | --- | --- | --- | --- | --- | --- |
| — | **Blurred input (baseline)** | 0.756 | 25.367 | 433.820 | 13.479 | — |
| **1** | **Proposed hybrid (GD-USM)** | **0.762** | **25.444** | **433.273** | **13.470** | 0.89 |
| 2 | Gaussian filtering | 0.762 | 25.439 | 434.227 | 13.488 | 0.43 |
| 3 | Median filtering | 0.760 | 25.424 | 434.596 | 13.488 | 1.71 |
| 4 | Wiener deconvolution | 0.757 | 24.532 | 484.152 | 14.722 | 4.81 |
| 5 | Gamma correction | 0.757 | 24.999 | 435.137 | 13.661 | 0.11 |
| 6 | Unsharp masking | 0.756 | 25.367 | 433.821 | 13.479 | 0.59 |
| 7 | CLAHE | 0.754 | 24.890 | 434.640 | 13.499 | 0.27 |
| 8 | CLAHE + Unsharp | 0.754 | 24.890 | 434.640 | 13.499 | 0.89 |
| 9 | Multi-scale Retinex (MSR) | 0.707 | 24.425 | 517.100 | 15.668 | 32.85 |
| 10 | Histogram Eq. (HE) | 0.415 | 10.225 | 8082.104 | 69.742 | 0.08 |

Full-precision values: [`table_main_results.csv`](outputs/tables/table_main_results.csv) ·
Markdown with standard deviations: [`table_main_results.md`](outputs/tables/table_main_results.md).

**Reading the table.**

- The three highest-fidelity methods are the three *denoising* methods (proposed GD-USM, Gaussian,
  median), in that order; all three gain around +0.005 SSIM over the blurred input at the cost of a
  small amount of smoothing. The mean SSIM difference between proposed and Gaussian is visible only in
  the fourth decimal (0.762 vs 0.762); §5.4 quantifies it.
- The point/contrast methods (gamma, CLAHE, CLAHE + USM) do not improve fidelity on average: mean PSNR
  is 0.37–0.48 dB *below* the blurred input, because stretching contrast also amplifies noise, JPEG
  artefacts and the blur's halo. Their mean SSIM stays close to 0.754–0.757.
- **HE** is catastrophic on this dataset (MSE 8,082 vs 434; PSNR 10.2 dB). A global equalisation turns
  the dark background and bright plate into saturated bands and destroys the tonal relationship the
  reference has.
- **MSR** is the closest "illumination" method but clearly worsens fidelity (SSIM 0.707, PSNR 24.43 dB)
  and is by far the slowest (32.85 ms/img, ≈ 80 × the cost of Gaussian).
- **USM** at its validation-selected strength (`amount=0.1`, `sigma=0.5`) is effectively an identity
  transform (SSIM 0.756, PSNR 25.367, MSE 433.821), and **CLAHE + USM** is numerically almost identical
  to CLAHE alone — the tuned USM step adds nothing after CLAHE.
- The runtime column shows that the fidelity differences are not a speed trade-off: everything except
  MSR and Wiener runs under 2 ms per 350 × 150 image on CPU.

![Test-split overall metrics](outputs/figures/fig04_test_metrics_overall.png)

*Figure 4 — Held-out test split (n = 180): mean SSIM, PSNR and MSE with analytic 95 % confidence
intervals. The blurred baseline is shown first (grey); HE's MSE and PSNR are so extreme that its bars
are clipped by the axis limits, and its numeric values are printed at the bar ends.*

### 5.3 Results by illumination proxy stratum

n = 90 per stratum. Δ columns are paired mean differences against the blurred input of the same image.
Full table: [`outputs/tables/table_by_condition.md`](outputs/tables/table_by_condition.md).

| Stratum | Method | SSIM ↑ | PSNR (dB) ↑ | MSE ↓ | ΔPSNR vs blur | ΔSSIM vs blur |
| --- | --- | --- | --- | --- | --- | --- |
| low | *Blurred input* | 0.871 | 30.733 | 87.890 | 0.000 | 0.000 |
| low | HE | 0.335 | 7.182 | 12690.015 | −23.551 | −0.537 |
| low | CLAHE | 0.865 | 29.775 | 99.389 | −0.958 | −0.006 |
| low | Gamma | 0.870 | 30.001 | 95.648 | −0.731 | −0.001 |
| low | Unsharp | 0.871 | 30.733 | 87.890 | 0.000 | 0.000 |
| low | Wiener | 0.865 | 29.613 | 99.177 | −1.120 | −0.007 |
| low | Gaussian | 0.879 | 30.881 | 86.385 | +0.149 | +0.007 |
| low | Median | 0.877 | 30.854 | 86.541 | +0.122 | +0.005 |
| low | MSR | 0.831 | 29.709 | 106.499 | −1.024 | −0.041 |
| low | CLAHE + USM | 0.865 | 29.775 | 99.389 | −0.958 | −0.006 |
| low | **Proposed** | **0.879** | **30.881** | **86.388** | **+0.148** | **+0.007** |
| normal | *Blurred input* | 0.641 | 20.002 | 779.751 | 0.000 | 0.000 |
| normal | HE | 0.496 | 13.267 | 3474.192 | −6.735 | −0.145 |
| normal | CLAHE | 0.643 | 20.005 | 769.890 | +0.003 | +0.002 |
| normal | Gamma | 0.644 | 19.997 | 774.626 | −0.005 | +0.002 |
| normal | Unsharp | 0.641 | 20.002 | 779.752 | −0.000 | −0.000 |
| normal | Wiener | 0.649 | 19.451 | 869.128 | −0.552 | +0.008 |
| normal | Gaussian | 0.645 | 19.997 | 782.068 | −0.006 | +0.004 |
| normal | Median | 0.644 | 19.993 | 782.651 | −0.010 | +0.003 |
| normal | MSR | 0.583 | 19.140 | 927.701 | −0.862 | −0.059 |
| normal | CLAHE + USM | 0.643 | 20.005 | 769.891 | +0.003 | +0.002 |
| normal | **Proposed** | **0.646** | **20.007** | 780.159 | **+0.005** | **+0.005** |

![Test metrics by stratum](outputs/figures/fig05_test_metrics_by_condition.png)

*Figure 5 — Mean SSIM and PSNR by illumination proxy stratum (n = 90 each, 95 % CI omitted for
readability). Low-light proxy plates score much higher on both metrics because they contain less
high-frequency content to lose.*

**What differs between the strata.**

- **The low-light proxy stratum is "easier" for fidelity metrics** (blur SSIM 0.871, PSNR 30.73 dB vs
  0.641 and 20.00 dB in normal light). Dark, low-contrast plates simply have less detail for blur to
  destroy, so the blurred input is already close to its reference in MSE terms. Gamma correction with
  `γ = 0.95` is a slightly darkening transform and loses 0.73 dB there, whereas in the normal stratum it
  is nearly neutral.
- **In low light, Gaussian denoising and the proposed hybrid win clearly**: +0.007 SSIM, +0.15 dB PSNR
  and lower MSE (86.4 vs 87.9), followed by the median filter (+0.005 SSIM, +0.12 dB). Everything else
  except USM (identity) is worse than the blurred input in PSNR. HE collapses to PSNR 7.18 dB.
- **In normal light, the ranking is different.** Wiener deconvolution achieves the highest SSIM
  (0.649, +0.008) despite losing 0.55 dB PSNR and 11 % more MSE; the proposed hybrid has the highest
  PSNR (20.007, a negligible +0.005 dB over blur), and CLAHE matches blur on MSE with a +0.002 SSIM
  gain. Gaussian and median slightly *increase* MSE here (−0.006 and −0.010 dB PSNR) while improving
  SSIM: smoothing changes error structure rather than reducing total squared error.
- **Practical consequence for "which method handles low illumination better".** If "better" means
  fidelity under low light, Gaussian filtering (σ = 2.3) and the proposed hybrid are the best choices;
  the median filter is a close third. The low-light stratum is also where the largest absolute SSIM
  gains are found, and where any gentle brightness lift (`γ < 1`) would act — but our validation grid
  selected `γ = 0.95`, i.e. a very slight *darkening*, because the contrast-stretched alternatives lost
  more than they gained on validation.
- **No method is uniformly better across strata.** Wiener's SSIM win is concentrated in normal light,
  Gaussian/proposed gains in low light, and HE/MSR fail everywhere.

### 5.4 Paired statistical comparisons

**Against the blurred baseline.** Paired per-image differences with 95 % percentile bootstrap CIs
(4,000 resamples, seed 42). "Better (%)" is the share of the 180 test images on which the method
improves the metric relative to the same image's blurred input. "MSE reduction (%)" is the mean
per-image *relative* reduction `100 · (MSE_blur − MSE_method) / MSE_blur`, which is not the same as
the change in aggregate mean MSE (means are dominated by a few high-MSE normal-light plates).
Source: [`table_paired_improvements_vs_blur.md`](outputs/tables/table_paired_improvements_vs_blur.md).

| Method | ΔSSIM [95 % CI] | SSIM better | ΔPSNR dB [95 % CI] | PSNR better | MSE reduction % [95 % CI] | MSE better |
| --- | --- | --- | --- | --- | --- | --- |
| HE | −0.3409 [−0.3744, −0.3077] | 1.1 % | −15.143 [−16.533, −13.756] | 0.0 % | −22610.8 [−31332.1, −15601.3] | 0.0 % |
| CLAHE | −0.0020 [−0.0037, −0.0002] | 37.2 % | −0.477 [−0.594, −0.363] | 33.9 % | −13.73 [−17.32, −10.28] | 33.9 % |
| Gamma | +0.0005 [−0.0002, +0.0011] | 51.7 % | −0.368 [−0.458, −0.281] | 35.0 % | −10.04 [−12.70, −7.54] | 35.0 % |
| Unsharp | −0.0000 [−0.0000, −0.0000] | 0.6 % | −0.000 [−0.000, −0.000] | 0.0 % | −0.00 [−0.00, −0.00] | 0.0 % |
| Wiener | +0.0007 [−0.0041, +0.0057] | 35.6 % | −0.836 [−0.966, −0.711] | 13.9 % | −23.85 [−27.92, −20.00] | 13.9 % |
| Gaussian | +0.0056 [+0.0047, +0.0065] | 85.6 % | +0.071 [+0.046, +0.097] | 60.6 % | +1.55 [+0.98, +2.13] | 60.6 % |
| Median | +0.0041 [+0.0034, +0.0049] | 85.6 % | +0.056 [+0.037, +0.075] | 68.9 % | +1.24 [+0.81, +1.66] | 68.9 % |
| MSR | −0.0497 [−0.0545, −0.0452] | 0.6 % | −0.943 [−1.089, −0.814] | 6.1 % | −27.58 [−32.96, −22.99] | 6.1 % |
| CLAHE + USM | −0.0020 [−0.0037, −0.0002] | 37.2 % | −0.477 [−0.594, −0.363] | 33.9 % | −13.73 [−17.32, −10.28] | 33.9 % |
| **Proposed** | **+0.0059 [+0.0050, +0.0068]** | **88.3 %** | **+0.076 [+0.053, +0.100]** | **64.4 %** | **+1.67 [+1.15, +2.20]** | **64.4 %** |

**Main readings.**

- The proposed hybrid, Gaussian and median filters are the only methods whose SSIM improvements are
  clearly positive: the 95 % CIs lie well above zero, and 85–88 % of individual images improve in SSIM.
  Their PSNR gains are tiny in absolute terms (+0.06 to +0.08 dB) and their MSE wins are modest
  (61–69 % of images).
- CLAHE is **significantly worse** than the blurred input in SSIM (CI entirely below zero) and PSNR;
  gamma is neutral in SSIM (CI includes zero) but worse in PSNR; Wiener improves SSIM on average (+0.0007)
  but the CI includes zero and PSNR drops by 0.84 dB; HE and MSR are decisively harmful.
- For unsharp masking the interval collapses to zero: at the tuned strength it does not change the
  images enough to matter. Its CI is not evidence of "no effect in general", only of no effect at
  `amount=0.1, sigma=0.5`.

**Proposed GD-USM against every other method.** Paired difference (proposed − other); positive means
the proposed hybrid is better. Source:
[`table_pairwise_vs_proposed.md`](outputs/tables/table_pairwise_vs_proposed.md).

| Other method | ΔSSIM (proposed − other) [95 % CI] | Proposed better (SSIM) | ΔPSNR dB [95 % CI] |
| --- | --- | --- | --- |
| HE | +0.3468 [+0.3136, +0.3805] | 99.4 % | +15.219 [+13.810, +16.608] |
| CLAHE | +0.0078 [+0.0056, +0.0101] | 70.0 % | +0.554 [+0.422, +0.688] |
| Gamma | +0.0054 [+0.0044, +0.0065] | 76.7 % | +0.445 [+0.344, +0.548] |
| Unsharp | +0.0059 [+0.0050, +0.0068] | 88.3 % | +0.076 [+0.053, +0.100] |
| Wiener | +0.0052 [+0.0004, +0.0098] | 71.1 % | +0.912 [+0.780, +1.048] |
| Gaussian | +0.0003 [+0.0002, +0.0004] | 55.0 % | +0.005 [+0.0025, +0.0072] |
| Median | +0.0018 [+0.0013, +0.0022] | 81.1 % | +0.020 [+0.012, +0.030] |
| MSR | +0.0556 [+0.0513, +0.0603] | 100.0 % | +1.019 [+0.885, +1.170] |
| CLAHE + USM | +0.0078 [+0.0056, +0.0101] | 70.0 % | +0.554 [+0.422, +0.688] |

**Honest interpretation.** The proposed hybrid is a statistically detectable improvement over every
other method, including its closest rival Gaussian filtering (ΔSSIM = +0.0003, CI [0.0002, 0.0004],
better on 55.0 % of images; ΔPSNR = +0.0049 dB, CI [0.0025, 0.0072]). But the effect size relative to
Gaussian alone is **tiny** — roughly 5 % of the total gain over the blurred input. The hybrid's rank 1
is real under the stated protocol, yet practically the "proposed method" is *Gaussian denoising with a
faint sharpening step*. We do not claim more than that.

### 5.5 Per-image winners

No single method is best on every image. Counting, for each of the 180 test images, which non-baseline
methods attain the best value of a metric (ties credited to each tied method):
[`outputs/tables/per_image_winners.csv`](outputs/tables/per_image_winners.csv).

| Method | SSIM wins | Share | PSNR wins | Share |
| --- | --- | --- | --- | --- |
| Gaussian | **63** | 35.0 % | **47** | 26.1 % |
| Wiener | 47 | 26.1 % | 21 | 11.7 % |
| Proposed GD-USM | 43 | 23.9 % | 30 | 16.7 % |
| CLAHE | 35 | 19.4 % | 40 | 22.2 % |
| CLAHE + USM | 30 | 16.7 % | 37 | 20.6 % |
| Median | 12 | 6.7 % | 28 | 15.6 % |
| Gamma | 2 | 1.1 % | 12 | 6.7 % |
| Unsharp | 0 | 0.0 % | 9 | 5.0 % |
| MSR | 0 | 0.0 % | 8 | 4.4 % |
| HE | 0 | 0.0 % | 0 | 0.0 % |

![Per-image winners](outputs/figures/fig06_per_image_winners.png)

*Figure 6 — Number of test images on which each method attains the best SSIM (ties credited to each
method, so the counts sum to more than 180).*

The winner counts add to more than 180 because 52 images have more than one winner (232 credits in
total): CLAHE and CLAHE + USM tie as winners on 29 images (their SSIM is identical on 163 of 180
images), and Gaussian and the proposed hybrid tie on 23 images (identical SSIM on 26 of 180).
The spread of winners — six methods win at least 12 images on SSIM — shows that the "best" method
depends on the plate. For a deployment one would either pick per-image by a no-reference criterion or
accept the best average performer; our data cannot say which heuristic would generalise, because the
per-image oracle uses the sharp reference.

### 5.6 OCR readability results

Protocol `clahe8` (selected label-free on validation sharp references, §4.5), 36 labelled held-out
test plates (19 normal-light + 17 low-light proxy), 12 variants per plate = 432 OCR runs (≈ 367 s on
CPU). Full data: [`outputs/ocr_results.csv`](outputs/ocr_results.csv),
[`outputs/ocr_summary.csv`](outputs/ocr_summary.csv),
[`outputs/tables/ocr_by_condition.csv`](outputs/tables/ocr_by_condition.csv).

| Variant | Coverage | Exact match [95 % CI] | CER (lower better) [95 % CI] | Mean edit distance |
| --- | --- | --- | --- | --- |
| Blurred input (baseline) | 0.000 | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 7.111 |
| HE, CLAHE, gamma, USM, Gaussian, median, MSR, CLAHE + USM, **proposed** (9 methods) | 0.000 | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 7.111 |
| **Wiener deconvolution** | **0.083** (3/36) | 0.000 [0.000, 0.000] | **0.972** [0.937, 1.000] | 6.917 |
| **Sharp reference (oracle)** | **0.694** (25/36) | **0.250** [0.111, 0.389] | **0.437** [0.303, 0.571] | 3.083 |

**By illumination proxy stratum** (n = 17 low, 19 normal):

| Variant | Low coverage | Low exact | Low CER | Normal coverage | Normal exact | Normal CER |
| --- | --- | --- | --- | --- | --- | --- |
| Blurred input (and the nine other methods) | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 1.000 |
| Wiener | 0.000 (0/17) | 0.000 | 1.000 | 0.158 (3/19) | 0.000 | 0.947 |
| Sharp reference | 0.412 (7/17) | 0.059 (1/17) | 0.732 | 0.947 (18/19) | 0.421 (8/19) | 0.172 |

![OCR summary](outputs/figures/fig08_ocr_summary.png)

*Figure 8 — OCR readability probe: detection coverage, exact plate match rate and character error
rate, overall and by stratum, for the blurred input, all ten methods and the sharp reference.*

**What the probe shows.**

- **On blurred plates, only Wiener deconvolution gives the OCR engine anything to read**, and only on
  normal-light plates: three partial readings, all wrong as full plates:
  - `grab436` — GT 苏E7M090 → OCR "090" (confidence 0.68, edit distance 4);
  - `grab6583` — GT 苏EKZ007 → OCR "200" (confidence 0.61, edit distance 5);
  - `grab1226` — GT 苏U0593H → OCR "93" (confidence 0.60, edit distance 5).
  These are fragments of the digit region; no classical method, including the proposed hybrid, produces
  a single recognised character on any blurred test plate.
- **Even the sharp references are only partly readable to RapidOCR.** 25/36 (69.4 %) yield some text
  and 9/36 (25.0 %) are exact; 11 sharp plates yield no text at all (10 of them low-light). Errors are
  typically the Chinese province character (e.g. `苏` → `J`, `沪` → `P`) or one confused letter/digit.
  The sharp oracle is much better on normal-light than on low-light plates (exact match 42.1 % vs
  5.9 %, coverage 94.7 % vs 41.2 %). This confirms that low-light degradation (noise, low contrast,
  compression) makes recognition hard even without motion blur.
- **Readability and fidelity metrics disagree.** Gaussian and the proposed hybrid win the fidelity
  metrics but read zero plates; Wiener loses PSNR against the blurred input but is the only method that
  produces any OCR text, because deconvolution restores stroke-like structures rather than smoothing
  them. Conversely, HE "enhances" contrast dramatically (visually) while being useless or harmful for
  both fidelity and OCR.
- **Caveat.** With n = 36 and a single engine, zero readings by nine methods is a strong signal
  (0/36 each) but not a precise ranking among them; the probe cannot distinguish "almost readable" from
  "unreadable". A percentile bootstrap collapses to [0, 0] when all 36 outcomes are identical, so the
  [0.000, 0.000] interval on 0 % coverage should be read as "no evidence of readability above roughly
  8–10 % for this engine and sample" (exact one-sided 95 % upper bound 8.0 %, two-sided
  Clopper–Pearson 9.7 % for 0/36), not as a literal population zero. The probe shows that classical
  enhancement alone is not a solution for recognition on LPBlur.

![OCR showcase](outputs/figures/fig09_ocr_showcase.png)

*Figure 9 — OCR showcase of the three plates on which any method produces text (selected
deterministically by the scoring rule in `_select_ocr_showcase`). Rows: `grab436`, `grab6583`,
`grab1226`; columns: blurred input, CLAHE, Wiener deconvolution, proposed GD-USM, sharp reference.
Blur, CLAHE and the proposed hybrid return no text; Wiener returns partial digit strings; the sharp
reference is read correctly on the first two plates and misreads `苏` → `J` on the third.*

### 5.7 Qualitative comparison: 10 license plate examples

The brief requires a visual comparison of at least 10 examples. To avoid cherry-picking, the 10 held-out
test plates are **selected deterministically** from the per-image metrics (`select_showcase_examples`
in `lp_enhance/visualization.py`): within each illumination stratum, images are ranked by the SSIM gain
of the proposed hybrid over the blurred input, and we keep the **largest gain**, the **2nd largest
gain**, the **median-gain image**, the **2nd largest loss** and the **largest loss** — five low-light
and five normal-light plates. Selection uses held-out scores only for reporting, never for tuning.

Each panel shows the blurred input, all ten enhanced outputs and the sharp reference, with per-tile
SSIM and PSNR measured against that reference. The index table is in
[`outputs/figures/examples/examples_index.md`](outputs/figures/examples/examples_index.md) and the raw
list in [`examples_index.csv`](outputs/figures/examples/examples_index.csv).

| # | Image | Stratum | Proposed ΔSSIM vs blur | Blur SSIM / PSNR | Proposed SSIM / PSNR | Rationale |
| --- | --- | --- | --- | --- | --- | --- |
| 01 | `grab3407` | low-light | +0.0203 | 0.880 / 29.18 | 0.901 / 29.96 | largest gain (rank 1/90) |
| 02 | `grab5377` | low-light | +0.0182 | 0.849 / 29.52 | 0.867 / 29.91 | 2nd largest gain (rank 2/90) |
| 03 | `grab3022` | low-light | +0.0069 | 0.929 / 32.29 | 0.936 / 32.46 | median gain (rank 46/90) |
| 04 | `grab1049` | low-light | −0.0045 | 0.756 / 25.09 | 0.751 / 24.89 | 2nd largest loss (rank 89/90) |
| 05 | `grab1106` | low-light | −0.0048 | 0.799 / 25.35 | 0.794 / 25.16 | largest loss (rank 90/90) |
| 06 | `grab4728` | normal-light | +0.0298 | 0.716 / 23.40 | 0.746 / 23.83 | largest gain (rank 1/90) |
| 07 | `grab4745` | normal-light | +0.0274 | 0.637 / 20.27 | 0.664 / 20.64 | 2nd largest gain (rank 2/90) |
| 08 | `grab8087` | normal-light | +0.0041 | 0.544 / 17.90 | 0.548 / 17.89 | median gain (rank 46/90) |
| 09 | `grab642` | normal-light | −0.0079 | 0.643 / 18.97 | 0.635 / 18.88 | 2nd largest loss (rank 89/90) |
| 10 | `grab460` | normal-light | −0.0119 | 0.724 / 20.73 | 0.712 / 20.38 | largest loss (rank 90/90) |

**Example 01 — `grab3407`, low-light proxy (mean luminance 48.7). Largest gain of the proposed hybrid in the low-light stratum (rank 1/90).**

![Example 01: grab3407](outputs/figures/examples/comparison_01.png)

**Example 02 — `grab5377`, low-light proxy (mean luminance 46.1). 2nd largest gain (rank 2/90); the plate was transcribed as 苏EAL6600 for the OCR probe and is one of the 36 labelled plates.**

![Example 02: grab5377](outputs/figures/examples/comparison_02.png)

**Example 03 — `grab3022`, low-light proxy (mean luminance 36.9). Median-gain image (rank 46/90); the same plate is used for the local SSIM maps in Figure 7.**

![Example 03: grab3022](outputs/figures/examples/comparison_03.png)

**Example 04 — `grab1049`, low-light proxy (mean luminance 49.2). 2nd largest loss of the proposed hybrid in the low-light stratum (rank 89/90).**

![Example 04: grab1049](outputs/figures/examples/comparison_04.png)

**Example 05 — `grab1106`, low-light proxy (mean luminance 47.9). Largest loss of the proposed hybrid in the low-light stratum (rank 90/90).**

![Example 05: grab1106](outputs/figures/examples/comparison_05.png)

**Example 06 — `grab4728`, normal-light proxy (mean luminance 85.2). Largest gain of the proposed hybrid in the normal-light stratum (rank 1/90).**

![Example 06: grab4728](outputs/figures/examples/comparison_06.png)

**Example 07 — `grab4745`, normal-light proxy (mean luminance 97.3). 2nd largest gain (rank 2/90).**

![Example 07: grab4745](outputs/figures/examples/comparison_07.png)

**Example 08 — `grab8087`, normal-light proxy (mean luminance 127.6). Median-gain image (rank 46/90).**

![Example 08: grab8087](outputs/figures/examples/comparison_08.png)

**Example 09 — `grab642`, normal-light proxy (mean luminance 105.7). 2nd largest loss of the proposed hybrid in the normal-light stratum (rank 89/90).**

![Example 09: grab642](outputs/figures/examples/comparison_09.png)

**Example 10 — `grab460`, normal-light proxy (mean luminance 120.2). Largest loss of the proposed hybrid in the normal-light stratum (rank 90/90).**

![Example 10: grab460](outputs/figures/examples/comparison_10.png)

**What to look for in the panels.**

- **HE** reliably destroys the tonal balance: background and plate regions saturate into white or dark
  bands (SSIM 0.321–0.629, PSNR 7.13–17.19 dB across the ten examples), visually "dramatic" but useless
  for recognition and fidelity. **MSR** shows a similar but usually milder contrast remapping and
  loses detail, though it is less catastrophic than HE.
- **CLAHE, gamma and CLAHE + USM** make local contrast stronger — strokes look crisper at a glance —
  yet against the sharp reference they more often score slightly *below* the blurred input; visual
  "sharpness" and fidelity are not the same thing, because contrast stretching also amplifies noise
  and the blur halo (e.g. Example 06: CLAHE 0.708 / 22.95 dB vs blur 0.716 / 23.40 dB). They do beat
  the blurred input on a minority of plates, typically brighter normal-light ones
  (Examples 09 and 10: CLAHE 0.695 / 19.33 dB and 0.731 / 21.04 dB, both above blur).
- **Wiener deconvolution** is the only method that visibly modifies edges: it produces sharper stroke
  boundaries on some plates but also ringing and strong directional artefacts, which is why its PSNR
  is often clearly lower. On Example 06 it has the best SSIM of all methods (0.758) and yet a lower
  PSNR than blur (22.84 vs 23.40 dB); on Example 09 it again wins SSIM (0.695 vs 0.643 for blur) while
  losing 0.29 dB PSNR. On Example 10 it is instead among the worst methods (SSIM 0.602, PSNR 17.90 dB with
  heavy ringing) — one fixed global PSF helps only when it happens to match the plate. When its motion
  assumption does match, it recovers stroke structure that the OCR probe can partially read (§5.6).
- **Gaussian, median and the proposed GD-USM** look close to the blurred input at normal viewing size:
  mild smoothing with a faint sharpening effect for the proposed method. In success cases
  (Examples 01, 02, 06, 07) the proposed hybrid raises SSIM by 0.018–0.030 and PSNR by up to 0.8 dB
  (on `grab3407`: SSIM 0.880 → 0.901, PSNR 29.18 → 29.96 dB). In failure cases (Examples 04, 05, 09,
  10) it *lowers* both — the smoothing removes stroke energy that the blurred input still had. Tellingly,
  those four plates are exactly the ones where CLAHE / CLAHE + USM beat the blurred input: smoothing
  and contrast stretching act in opposite directions depending on the plate.
- **The sharp reference** shows what was lost. In several examples (`grab5377`, `grab3407`, `grab4728`)
  the reference characters are clearly formed while the blurred input only hints at them; no
  classical method recovers the missing stroke topology. In the very dark plates (`grab3022`,
  `grab3407`) the sharp reference itself has low contrast, which is why low-light examples can reach
  high SSIM while being hard to read (Figure 7).

### 5.8 Local SSIM maps

![Local SSIM maps for grab3022](outputs/figures/fig07_ssim_maps.png)

*Figure 7 — Where the SSIM numbers come from: `grab3022` (low-light proxy, the median proposed-gain
image of that stratum). Top row: image tiles (blur, HE, CLAHE, Gaussian, proposed GD-USM, sharp
reference). Bottom row: the corresponding 11 × 11 local SSIM maps against the sharp reference, sharing
the colour bar on the right (1 = locally identical).*

The maps show that SSIM is dominated by the character-stroke regions (low local SSIM, orange/purple),
while the smooth background is near 1.0 for every method. HE changes the local structure across the
whole plate (dark purple ≈ 0). Gaussian and the proposed hybrid slightly lighten the error in the
stroke outlines; the median probe image gains only +0.007 SSIM, so the difference between blur and
proposed is subtle by construction. The sharp reference's map is 1 everywhere by definition.

---

## 6. Discussion

### 6.1 Answers to the four questions of Task 3

| Task 3 question | Short answer | Evidence |
| --- | --- | --- |
| **Which method improves character visibility?** | None restores characters destroyed by motion blur. Mild denoising (Gaussian, median, proposed GD-USM) cleans the halo and noise around strokes, and contrast methods (CLAHE, gamma, USM) make strokes *look* crisper, but only for the human eye — none yields a single OCR character on blurred plates; only Wiener deconvolution produces partial OCR fragments on 3/36 plates. | §5.6; Figures 8–9; examples in §5.7 |
| **Which method handles low illumination better?** | Gaussian (σ = 2.3) and the proposed GD-USM: low-light SSIM 0.879 (blur 0.871), PSNR 30.88 dB (blur 30.73), MSE 86.4 (blur 87.9); median third (+0.005 SSIM, +0.12 dB). CLAHE, gamma, Wiener and MSR lose PSNR in low light; HE collapses (7.18 dB). | Table in §5.3; Figure 5 |
| **Which method reduces blur without introducing excessive noise?** | No classical method truly reduces real motion blur without artefacts. Wiener deconvolution removes some blur but adds ringing/noise and lowers average PSNR by 0.84 dB; USM at the tuned strength changes nothing; Gaussian/median/proposed GD-USM suppress noise instead of deblurring and therefore keep PSNR stable or slightly higher. Among the methods tested, proposed GD-USM gives the best fidelity/noise compromise; Wiener is the only one whose *structure* recovery is visible (and OCR-detectable) at all. | §5.2–5.4; §5.6; Figures 4–6 |
| **Which method preserves character edges and details?** | Under full-reference metrics, Gaussian, median and proposed GD-USM (highest SSIM) preserve global structure best, although they soften high-frequency stroke edges slightly. USM is designed to preserve/enhance edges but at `amount = 0.1` it is effectively identity; larger amounts amplified noise and lost more than they gained on validation. Wiener enhances edges but invents ringing artefacts; CLAHE/gamma sharpen apparent edges while shifting intensities away from the reference; HE and MSR damage both edges and tones. | §5.1, §5.2, examples §5.7, Figure 7 |

### 6.2 Contrast enhancement versus fidelity

HE and MSR are the methods most people associate with "image enhancement", and both fail badly here:
HE reaches SSIM 0.415 / PSNR 10.23 dB and MSR 0.707 / 24.43 dB on test. The reason is conceptual, not a
bug. The sharp reference is a *specific* image with nearly the same brightness and histogram as the
blurred input (mean luminance 73.2 vs 71.6); the blur has spread edge energy into neighbouring pixels,
not shifted the exposure. Any monotonic tone stretching — HE, gamma with γ well below 1, MSR's
reflectance rescaling, CLAHE's local equalisation — moves pixel values away from that reference and is
penalised by MSE/PSNR, while also amplifying noise and JPEG artefacts. CLAHE and gamma come close to
the baseline because the validation search chose *weak* settings (clip limit 0.5, γ = 0.95); at those
settings they are nearly harmless but add no fidelity.

A subtle consequence: the brief's suggestion to brighten under-exposed images (γ < 1) is *not* what
the paired-reference validation selected (γ = 0.95, a slight darkening), because the sharp reference
of a low-light plate is also dark. If the operational goal were "make the plate look brighter to a
human", the answer would differ; with the paired sharp image as ground truth, brightness correction is
penalised. This is the central tension of the task and is discussed further in §6.6.

### 6.3 Why mild denoising "wins" the pixel metrics

The three best methods by mean SSIM are also the three pure smoothing methods (proposed GD-USM,
Gaussian, median). Three observations explain this and limit how far it should be interpreted:

1. **The gain is small.** +0.0059 SSIM and +0.076 dB PSNR for the proposed hybrid — real under the
   paired test (88.3 % of images improve) but negligible in absolute terms. The 95 % CI for ΔSSIM
   ([0.0050, 0.0068]) is narrow because the paired design removes image-to-image variance.
2. **It is mostly noise suppression.** Gaussian filtering alone obtains about 95 % of the proposed
   hybrid's SSIM gain (+0.0056 of +0.0059) and 94 % of its PSNR gain (+0.071 of +0.076 dB). Both blurred and sharp images are
   real camera captures with sensor noise and JPEG artefacts; a low-pass filter makes the blurred image
   less noisy, and since the blurred image is already low-pass filtered, extra smoothing costs little
   MSE while removing uncorrelated noise around strokes. This shows up as lighter error in the stroke
   outlines of the SSIM maps (Figure 7).
3. **It is stratum-dependent and not universal.** The MSE reduction comes from the low-light stratum
   (86.4 vs 87.9); in the normal-light stratum Gaussian slightly *increases* MSE (782.1 vs 779.8) while
   still improving SSIM, and the proposed hybrid is essentially neutral on MSE (780.2 vs 779.8,
   +0.005 dB PSNR). On 4 of the 10 showcased plates (including the four deliberate failure cases) the
   proposed hybrid is worse than the blurred input in both SSIM and PSNR.

In other words, PSNR/SSIM mildly reward making the blurred input look more like a clean low-pass
image; they do not demonstrate that character information has been restored. The OCR probe (§5.6) is
consistent with this reading: zero readings for Gaussian, median and the proposed hybrid.

### 6.4 Deblurring, Wiener filtering and readability

Wiener deconvolution is the only method in this study that addresses the *cause* of the degradation
rather than its symptoms. Its profile is therefore instructive:

- On average it is **SSIM-neutral** (ΔSSIM = +0.0007, CI [−0.0041, +0.0057]) and **PSNR-negative**
  (−0.836 dB; MSE +11.6 %), because a single global PSF cannot match the real, per-image motion blur of
  a hand-held or vehicle-mounted capture, and regularised inversion amplifies noise where the assumed
  PSF has near-zero frequency response (visible ringing in Examples 06, 09, 10).
- Nevertheless it **wins SSIM on 47/180 images (26.1 %)** — second only to Gaussian — and is the SSIM
  leader in the normal-light stratum (0.649 vs blur 0.641; ΔSSIM +0.008).
- Most importantly, it is **the only method that produces OCR text at all**: partial digit strings on
  3/36 normal-light plates whereas every other method produces nothing. Deconvolution restores
  stroke-like contrast at the right spatial frequencies, even when the full plate remains unreadable.

The validation grid settled on a strong, moderately regularised PSF (`length = 31 px`, `angle = 7.5°`,
`K = 0.1`; the grid spans 2–37 px, −15°…+15° and K = 0.003–0.3). A long horizontal kernel is plausible
for LPBlur motion blur, but applying the same kernel to every plate is a limitation. Per-image PSF
estimation, or a learned deblurring prior such as LPDGAN, is the natural next step; the brief makes
deep learning optional, and we kept the required classical core intact.

### 6.5 Low light versus normal light

The low-light proxy stratum is easier for every fidelity metric and harder for OCR. Low-light plates
are darker (mean luminance 35 vs 108) with less than half the gradient energy (1.78 vs 4.30 in blur;
2.55 vs 7.72 in sharp), so the blurred input is already close to the sharp reference (SSIM 0.871,
PSNR 30.73 dB) and there is less high-frequency content for blur to destroy. Consistently, the sharp
references of low-light plates are much harder for RapidOCR (coverage 41.2 %, exact match 5.9 %, CER
0.732) than those of normal-light plates (94.7 %, 42.1 %, 0.172). The blur/JPEG noise and low contrast
of dark plates remain a recognition barrier even when blur is absent.

Method behaviour also differs by stratum. Denoising helps mainly in low light (Gaussian and the
proposed hybrid +0.007 SSIM, +0.15 dB PSNR); Wiener's SSIM gain and its only OCR successes are in normal
light; CLAHE loses most in low light (−0.96 dB) because local equalisation on nearly flat dark plates
amplifies noise; HE is catastrophic in both strata, and relatively less so in normal light. A
practical pipeline should therefore *not* apply one fixed method to all plates: simple per-image
statistics (luminance, gradient energy) could route low-light plates to denoising, normal-light plates
to mild Wiener or CLAHE, and reserve stronger deconvolution for plates with clear motion streaks.

### 6.6 Full-reference metrics versus character readability

The brief's final outcome asks how enhancement relates to character readability; our two families of
measures give complementary, sometimes opposing answers:

- **No monotone relation.** The fidelity ranking (proposed ≈ Gaussian > median > Wiener ≈ gamma > USM >
  CLAHE > MSR > HE) is almost the reverse of a naive "visual contrast" ranking (HE, MSR, CLAHE make
  the plates look strongest). The OCR probe finds its only signal in Wiener, a mid-table method by
  SSIM and a poor one by PSNR.
- **The reference is a ceiling, not a floor.** Even the sharp references are read exactly on only
  9/36 held-out plates by RapidOCR. The OCR metrics therefore cannot reach 1; the probe is a
  comparative test of whether classical enhancement moves the blurred plate closer to readability, and
  it does not.
- **What each metric measures.** MSE/PSNR are pixel-wise and dominated by intensity offsets and
  outliers (e.g. a couple of bright normal-light plates dominate the aggregate MSE, which is why the
  mean per-image relative MSE reduction, 1.67 %, differs from the −0.13 % change in mean MSE). SSIM
  measures local luminance, contrast and structure; with a Gaussian window it partly tolerates blur
  and rewards denoising. Neither measures stroke topology, which is what a recogniser needs.
- **Recommendation.** Report PSNR/SSIM/MSE as requested, but read them as *fidelity*; evaluate
  readability with a task-level metric on a labelled set (exact match, CER, or detector confidence) and
  a perceptual metric such as LPIPS where available. On LPBlur, a method that visibly "enhances"
  contrast can be worse on every trustworthy measure than doing nothing (or than mild denoising).

### 6.7 Method-by-method advantages and limitations

Test values are mean SSIM / PSNR (dB) from Table 1; "wins" refer to per-image best SSIM (§5.5).

| Method | Advantages | Limitations and observed behaviour | Test SSIM / PSNR |
| --- | --- | --- | --- |
| **HE** | Parameter-free, trivial, 0.08 ms; maximum global contrast. | Destroys the tonal balance of plate crops, saturates background/foreground, amplifies noise and JPEG artefacts; worst in every metric and never wins an image; unusable here. | 0.415 / 10.23 |
| **CLAHE** | Local contrast adaptation, cheap (0.27 ms), gentle at clip 0.5; wins SSIM on 35/180 and PSNR on 40/180 images. | Average SSIM is significantly *below* blur (−0.0020, CI excludes 0) and PSNR −0.48 dB; amplifies noise on flat dark plates; validation pushed `clip_limit` to its lower bound 0.5; no OCR gain. | 0.754 / 24.89 |
| **Gamma** | One LUT, 0.11 ms, monotonic and predictable; SSIM-neutral on average (+0.0005, CI includes 0). | No spatial effect, cannot deblur; validation chose γ = 0.95 (almost an identity); PSNR −0.37 dB; no OCR gain. | 0.757 / 25.00 |
| **USM** | Classic edge sharpening, 0.59 ms, optional threshold for noise gating. | Strong amounts amplify noise/halos and reduce SSIM; validation chose the weakest grid point (`amount=0.1`, `sigma=0.5`) where USM is effectively identity; no OCR gain. | 0.756 / 25.37 |
| **Wiener** | Only true deblurring model; 4.81 ms via float32 DFT; highest SSIM in the normal-light stratum (0.649); wins SSIM on 47/180 images; **only method with OCR-positive readings** (3/36, partial digits). | Blind global PSF mismatches per-image blur; ringing and directional artefacts; PSNR −0.84 dB and MSE +11.6 %; average SSIM gain not significant (CI spans 0); no exact OCR match. | 0.757 / 24.53 |
| **Gaussian** | Simplest (one parameter) and fastest (0.43 ms); near-top fidelity (SSIM +0.0056, better on 85.6 %; PSNR +0.071 dB); stable and predictable. | Low-pass smoothing, not deblurring: softens strokes; slightly increases normal-light MSE; cannot improve readability (zero OCR text); gain relies on noise present in the capture. | 0.762 / 25.44 |
| **Median** | Non-linear, edge-preserving impulse-noise suppression; +0.0041 SSIM (better on 85.6 %), highest PSNR win rate (68.9 %); 1.71 ms. | `ksize = 9` (grid upper bound) is a large kernel for 350 × 150 plates and can round small strokes; slower than Gaussian; gain mostly in low light; no OCR gain. | 0.760 / 25.42 |
| **MSR** | Principled illumination normalisation; moment matching keeps global mean/std so the evaluation is fair. | Halo-like artefacts and contrast distortion; slowest by far (32.9 ms, ≈ 77 × Gaussian); loses to blur on 99.4 % of images by SSIM; no OCR gain. | 0.707 / 24.43 |
| **CLAHE + USM** | Adds an explicit sharpening stage to local contrast; 0.89 ms. | Tuned USM is negligible after CLAHE: SSIM identical to CLAHE on 163/180 test images; no fidelity or readability benefit; extra parameters and time. | 0.754 / 24.89 |
| **Proposed GD-USM** | Rank 1 by mean SSIM, PSNR and MSE; better than every other method under the paired bootstrap (including Gaussian: ΔSSIM +0.0003, ΔPSNR +0.0049 dB); fast (0.89 ms), deterministic, no training; modest noise suppression. | Margin over Gaussian alone is tiny (≈ 5 % of its gain over blur): the hybrid is essentially denoising with faint sharpening, not deblurring; not better than blur on 11.7 % of test images by SSIM and on 4 of the 10 showcased plates; zero OCR readability gain. | 0.762 / 25.44 |

### 6.8 Threats to validity

- **Construct validity of "low light".** The archive has no condition labels; the 50/255 luminance proxy
  is a defensible but coarse operationalisation. A plate with a dark background and bright characters
  can be misclassified, and "rainy" conditions are entirely absent. All per-stratum conclusions are
  conditional on this proxy.
- **Residual sensitivity to the threshold.** Counts at neighbouring thresholds (40/50/60/70 →
  1,325/2,118/2,906/3,690 pairs) show the low-light pool changes quickly around 50; the chosen subset
  is balanced by construction, not representative of the natural 20/80 mix. Overall test numbers
  therefore describe a deliberately balanced 50/50 plate population, not the raw LPBlur prior.
- **Brief/archive mismatch.** The released crops are 350 × 150 rather than the 224 × 112 stated in the
  brief; the number of pairs is 10,408 rather than 10,288. Results are exact for the released archive
  but may not transfer verbatim to the paper's original crops.
- **Sampling variability.** 600 of 10,408 pairs (180 test pairs) were sampled once. With n = 180 the
  analytic CI half-widths are roughly ±0.005 SSIM and ±0.08 dB PSNR for the overall means; paired tests
  are tighter. The grid-boundary selection (CLAHE clip 0.5, median 9, USM amount 0.1) suggests that the
  true validation optimum may lie slightly outside the searched ranges; extending the grids would need
  a fresh validation-only protocol and was deliberately not done after seeing test data.
- **Metric construct validity.** PSNR/MSE/SSIM quantify fidelity to a reference that itself contains
  camera noise and JPEG artefacts, not perceptual quality or readability. LPIPS was suggested in the
  brief's workflow but is not used (it would add a deep feature extractor and is not available in the
  project environment); no human readability study was performed. The disjoint fidelity and OCR
  rankings are direct evidence that no single metric suffices.
- **OCR probe limits.** n = 36, one engine (RapidOCR), one fixed front-end (`clahe8`, selected
  label-free on validation sharp references but still a design choice), and hand transcription of
  40 candidates of which 4 were discarded. Exact-match and CER confidence intervals are wide (e.g.
  sharp exact match 0.250 [0.111, 0.389]). For 0/36 outcomes the percentile bootstrap collapses to
  [0, 0]; the exact one-sided 95 % upper bound is about 8 % (Clopper–Pearson ≈ 9.7 % two-sided), so
  "0 %" means "no evidence of readability above ~8–10 % for this engine", not a literal population
  zero. OCR errors on sharp references (mostly the Chinese province character) show that the engine
  itself is a limiting factor.
- **Statistical multiplicity.** Pairwise bootstrap CIs are unadjusted 95 % intervals; the 9 comparisons
  of the proposed method against the others are pre-specified, but the remaining pairwise contrasts
  and per-stratum splits are exploratory. Per-image winner counts are descriptive.
- **Runtime and environment.** Timings come from one Windows 11 laptop (Intel Core i5-10500H, 8 GB RAM,
  Python 3.14.7, OpenCV 5.1.0, single-threaded Python loop) and are not optimised; absolute values may
  differ on other hardware or library versions, although the relative ordering is governed by algorithm
  complexity (MSR ≫ Wiener > median > others).
- **Scope.** Grayscale is mandatory in the brief and every method works on a single luminance channel;
  colour cues (e.g. plate background hue) are deliberately excluded. No deep-learning enhancement is
  used, so no claim of state-of-the-art deblurring is made.

---

## 7. Limitations and future work

**Main limitations of this study**

1. **Classical filters cannot invert real motion blur with unknown PSF.** With one global Wiener PSF,
   deconvolution is PSNR-negative and only occasionally helpful; the other methods do not deblur at all.
   Readability is not restored: no classical method produced a single OCR character on the blurred
   plates.
2. **The achievable pixel-fidelity gain is tiny.** +0.0059 SSIM and +0.076 dB PSNR for the proposed
   hybrid; ≈ 95 % of its SSIM gain is reproduced by plain Gaussian smoothing. The hybrid is
   statistically the best but practically close to "mild denoising".
3. **The dataset does not match the brief's description.** No condition labels, no rainy subset, no
   transcriptions, 350 × 150 instead of 224 × 112, and 10,408 instead of 10,288 pairs.
4. **The readability evidence is small-scale.** 36 plates, one OCR engine, one fixed front-end; the
   sharp references themselves are only read exactly in 25 % of cases.
5. **No perceptual metric or human study.** LPIPS, NIQE or a subjective readability rating would probe
   different properties than PSNR/SSIM/MSE.
6. **Tuning grids selected several boundary values** (CLAHE clip 0.5, median 9, USM amount 0.1), so the
   optimum for those methods may lie outside the searched ranges.

**Future work (prioritised)**

1. **Validation-only grid refinement.** Extend CLAHE clip limits below 0.5, median kernels beyond 9 and
   USM amounts below 0.1 on the tune split, or replace uniform grids with a coarse-to-fine search; keep
   the test split untouched until the configuration is frozen.
2. **Per-image and non-blind restoration.** Estimate motion length/angle per plate (e.g. from the
   spectral zero-crossings or a small regressor) and apply image-specific Wiener deconvolution;
   compare against a learned deblurring prior such as LPDGAN (Gong et al., 2024) as an *extension*
   that does not replace the classical core. The gap between "Wiener gives partial OCR digits" and
   "the sharp reference is 25 % exact" is the natural target.
3. **Task-aware method routing.** The stratum analysis shows that Gaussian/proposed help low-light
   plates while Wiener/CLAHE win on some normal-light plates. A cheap no-reference router (mean
   luminance, gradient energy, high-frequency noise estimate, spectral anisotropy) could choose the
   filter per image without labels; evaluate on the frozen test split.
4. **A larger OCR benchmark and better readability metrics.** Transcribe the full 180 test plates
   (or a larger LPBlur subset), run two OCR engines, report character-level confusion and confidence
   intervals, and optionally fine-tune the recogniser on sharp and enhanced plates. Report detection
   and recognition separately to avoid hiding failures behind a single exact-match number.
5. **Perceptual and photometrically aware evaluation.** Add LPIPS and a small human readability study;
   evaluate low-light plates after a single shared brightness normalisation applied identically to
   enhancement and reference, so that "brighten the plate" and "restore the reference" are not
   artificially opposed.
6. **Condition metadata.** Recovering the original normal/low-light/rainy labels (or simulating rain and
   low light in a controlled way) would allow the rainy and low-light claims in the brief to be tested
   directly instead of through a luminance proxy.
7. **Efficiency.** Not a bottleneck in this project (≤ 0.9 ms/image for the proposed hybrid), but a
   vectorised or GPU implementation would matter for a real ALPR pipeline; MSR and the 160-point Wiener
   grid are the only computationally heavy parts.

---

## 8. Reproducibility

### 8.1 Environment

| Component | Version used for the reported results |
| --- | --- |
| Operating system | Windows 11 Home (10.0.26300), x64 |
| CPU / RAM | Intel Core i5-10500H @ 2.50 GHz (6 cores / 12 threads) / 8 GB |
| Python | 3.14.7 (any Python ≥ 3.10 should work) |
| Core packages | `numpy 2.5.4`, `opencv-python 5.1.0` (`cv2`), `pillow 13.0.0`, `matplotlib 3.11.2`, `pandas 3.1.2` |
| Optional OCR | `rapidocr-onnxruntime 1.2.3`, `onnxruntime 1.32.0` (CPU) |
| Tests / deliverables | `pytest 9.2.0`, `python-pptx 1.0.2` |
| Report/deck rendering | Google Chrome (headless HTML → PDF) and Microsoft PowerPoint (PPTX → PDF export); not Python packages |

No GPU is used, and no network access is needed at run time once dependencies and the delivered data are
in place.

### 8.2 Installation

```powershell
# from the project root (PowerShell on Windows)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

pip install -r requirements.txt         # core pipeline + figures
pip install -r requirements-ocr.txt     # optional OCR readability probe (includes core)
pip install -r requirements-dev.txt     # everything: tests + report/deck generation (includes OCR)
```

On Linux/macOS activate the environment with `source .venv/bin/activate`. The delivered project already
contains all data caches and outputs; `requirements.txt` is enough to re-run the evaluation and the
figures, while `requirements-dev.txt` reproduces every artefact including the OCR probe and the report
and slide builders.

### 8.3 Running the pipeline

**Fast path — regenerate everything from the frozen configuration (no tuning):**

```powershell
python -m lp_enhance all --skip-tune
```

This runs `prepare` (grayscale caches, a few seconds) → skips tuning → `evaluate` (≈ 16 s) → `ocr`
(≈ 367 s; automatically skipped if RapidOCR is not installed) → `visualize` (≈ 21 s). Add `--skip-ocr`
for a run of well under a minute that reproduces all fidelity metrics, tables and non-OCR figures.

**Full reproduction from scratch (retunes on validation, ≈ 16–17 min on the test machine):**

```powershell
python -m lp_enhance all
```

**Stage-by-stage reference:**

| Command | What it does | Writes | Time (i5-10500H) |
| --- | --- | --- | --- |
| `python -m lp_enhance prepare [--overwrite]` | Converts the 600 selected RGB pairs to BT.601 grayscale PNGs (identical transform for blur and sharp) | `data/processed/gray/{blur,sharp}/*.png` | < 10 s |
| `python -m lp_enhance tune [--limit N]` | Grid-searches all methods on the 420-image **tune** split only and freezes the winners | `configs/tuned_params.json`, `outputs/tuning_results.csv` (361 rows), `outputs/tuning_summary.csv` | 577.2 s |
| `python -m lp_enhance evaluate` | Applies the frozen parameters to the 180-image **test** split; computes metrics, CIs, paired tests, tables | `outputs/metrics_per_image.csv` (1,980 rows), `metrics_summary.csv`, `metrics_by_condition.csv`, `outputs/tables/*` | 15.6 s |
| `python -m lp_enhance ocr [--protocol raw\|clahe4\|clahe8\|clahe4_x2] [--no-select] [--protocol-limit 24]` | Optionally selects the OCR front-end on validation sharp references (saved only if `configs/ocr_protocol.json` is absent), then runs OCR on the 36 labelled test plates for blur, all ten methods and the sharp reference | `configs/ocr_protocol.json`, `outputs/ocr_results.csv` (432 rows), `outputs/ocr_summary.csv`, `outputs/tables/ocr_by_condition.csv` | 366.9 s |
| `python -m lp_enhance visualize [--no-ocr]` | Regenerates every figure from the saved CSVs and frozen parameters | `outputs/figures/fig01…fig09`, `outputs/figures/examples/*` | 20.5 s |
| `python scripts/download_data.py [--out-dir data/LPBlur] [--keep-zip]` | Downloads `LPBlur.zip` from the official Google Drive link and extracts `blur/` and `sharp/` | `data/LPBlur/{blur,sharp}/*.jpg` | download time |
| `python scripts/select_subset.py --full-dir data/LPBlur` | Audits the full archive, selects the balanced 600-pair subset, writes manifest and copies pairs | `data/subset/{blur,sharp}/*.jpg`, `data/manifest.csv`, `data/data_audit.json` | ≈ 1 min |
| `python scripts/build_report.py` | Builds the styled HTML report and converts it to PDF with headless Chrome | `docs/Final_Report.pdf` (and `docs/Final_Report.html`) | ≈ 20 s |
| `python scripts/build_presentation.py` | Builds the editable 25-slide 16:9 deck with `python-pptx` and exports it to PDF with PowerPoint | `docs/Presentation.pptx`, `docs/Presentation.pdf` | ≈ 13 s |
| `python -m pytest -q` | Runs the automated test suite | — | ≈ 1.5 s |
| `python runner.py` | Opens the interactive Tkinter GUI runner (open a photo, pick a method, tune parameters live, optional sharp-reference metrics, save result) | user-chosen file only | interactive |

**Interactive exploration — `runner.py`:** a standalone Tkinter GUI that lets you open any photo
(PNG/JPEG/BMP/TIFF/WebP, converted with the same BT.601 grayscale transform), choose *No operation*,
the proposed hybrid or any of the nine classical methods, adjust every parameter with sliders or
exact entries (live preview; values start from `configs/tuned_params.json`, with one-click reset to
tuned or library defaults), inspect *Side by side* / *Original* / *Result* / *Inspect map* views
(local SSIM map or amplified absolute difference), and save the 8-bit grayscale result. If you open a
blurred LPBlur image from `data/subset/blur/`, its sharp partner in `data/subset/sharp/` is attached
automatically and SSIM, PSNR, MSE and MAE are reported for the original and the enhanced image with
green/red change indicators. It does not modify any pipeline outputs.

The data and configuration files delivered with the project (`data/subset/`, `data/processed/`,
`data/manifest.csv`, `configs/tuned_params.json`, `configs/ocr_protocol.json`) are sufficient to skip
the first two data commands. `data/README.md` documents the data folder in detail.

### 8.4 Determinism and seeds

| Random element | Seed / mechanism |
| --- | --- |
| Subset sampling (300 low + 300 normal) and stratified 70/30 split | Python `random.Random(42)` inside `build_manifest`; deterministic |
| Sampling of validation images in tuning (`--limit`) and in OCR front-end selection (24 sharp references) | `numpy.random.default_rng(42)`, sorted indices |
| Percentile bootstrap CIs (4,000 resamples) for paired metrics and OCR rates | `numpy.random.default_rng(42)` per call |
| Sampling of the 40 OCR candidate plates (before manual transcription) | `numpy.random.default_rng(2026)` |
| Tie-breaking in per-image winners | none needed: every tied best method counts |

All methods and metrics are deterministic CPU algorithms, so re-running the pipeline with the same
library versions reproduces the reported numbers to the printed precision (minor last-digit differences
are possible across OpenCV or NumPy versions; runtimes depend on hardware). The provenance metadata in
`configs/tuned_params.json` records the selection split, seed, grid sizes and validation scores;
`configs/ocr_protocol.json` records the label-free selection of `clahe8`.

### 8.5 Runtime summary (test machine)

| Stage | Time | Notes |
| --- | --- | --- |
| `prepare` (cached PNGs present) | < 1 s | skipped files counted; `--overwrite` re-converts |
| `tune` | 577.2 s | 361 configurations × 420 images; Wiener grid dominates |
| `evaluate` | 15.6 s | 180 images × 11 variants; includes metric/table I/O |
| `ocr` | 366.9 s | 432 RapidOCR calls (36 plates × 12 variants), ≈ 0.85 s/call |
| `visualize` | 20.5 s | 9 overview figures + 10 example panels |
| `pytest -q` | ≈ 1.5 s | 82 tests |
| `all --skip-tune` (with OCR) | ≈ 6.8 min | evaluation + OCR + figures |
| `all --skip-tune --skip-ocr` | ≈ 40 s | evaluation + figures |
| `all` (full) | ≈ 16.5 min | tuning + evaluation + OCR + figures |

### 8.6 Test suite

`pytest -q` → **82 passed**. The suite is designed to protect the parts of the pipeline where a silent
mistake would invalidate the results:

| Test module | Tests | Examples of what is verified |
| --- | --- | --- |
| `tests/test_methods.py` | 33 | shapes/dtypes preserved; identity/edge cases; gamma LUT values; USM reduces to identity at amount 0; motion PSF normalisation and symmetry; Wiener padding/identity behaviour; MSR moment matching; parameter validation; `apply_method` rejects unknown methods/parameters |
| `tests/test_metrics.py` | 12 | MSE/PSNR/MAE identities (identical images → PSNR = +∞, MSE = 0); SSIM = 1 for identical images; SSIM map range and symmetry; `ReferenceStats` is equivalent to direct evaluation; bootstrap CI determinism and sanity |
| `tests/test_dataset.py` | 7 | pair discovery and audit counts; deterministic balanced subset and stratified split proportions; manifest round-trip; RGB → BT.601 gray values |
| `tests/test_tuning.py` | 9 | ranking key and tie-breaks; deterministic sampling; top-k extraction; cache equivalence; full tuning on tiny grids; frozen-parameter round-trip; project frozen parameters are complete and validation-only |
| `tests/test_evaluation.py` | 9 | evaluation shapes and value ranges; aggregation and paired differences; winner structure; leakage guard; table writing; frozen `configs/tuned_params.json` metadata (tune-only selection) |
| `tests/test_ocr.py` | 12 | plate text normalisation; Levenshtein distance and CER; detection merging (ordering, overlap removal, confidence weighting); protocol loading; OCR ground-truth integrity; OCR evaluation mechanics |
| `tests/conftest.py` | — | shared fixtures (synthetic images, temporary manifests, stubbed OCR reader) |

---

## 9. Deliverables map

| Brief deliverable | Where it is | Highlights |
| --- | --- | --- |
| **1. Source code** (Python) | `lp_enhance/` (13 modules), `scripts/`, `tests/` | CPU-only, typed, documented; 82 passing tests; single CLI (`python -m lp_enhance`) |
| **2. Visual comparison of ≥ 10 examples** | `outputs/figures/examples/comparison_01.png` … `comparison_10.png`, `examples_index.md` | 10 held-out plates (5 low-light + 5 normal-light, success/typical/failure cases), each with blurred input, all 10 methods and sharp reference scored per tile |
| **3. Performance tables (PSNR, SSIM, MSE)** | `outputs/tables/table_main_results.{md,csv}`, `table_by_condition.{md,csv}`, `table_paired_improvements_vs_blur.md` + `paired_improvements_vs_blur.csv`, `table_pairwise_vs_proposed.md` + `pairwise_vs_proposed.csv`, `per_image_winners.csv`, `ocr_by_condition.csv`; raw `outputs/metrics_*.csv` | Overall + per stratum + paired bootstrap CIs + pairwise vs proposed + per-image winners + MAE and runtime |
| **4. Discussion** | §6 of this README; report §7 | Answers to the four Task 3 questions, method-by-method advantages/limitations, threats to validity, full-reference vs readability |
| **5. Final report** | [`docs/Final_Report.pdf`](docs/Final_Report.pdf) | Methodology, implementation, experimental results, discussion, limitations, conclusions, references (source: `scripts/build_report.py`) |
| **6. Presentation** | [`docs/Presentation.pptx`](docs/Presentation.pptx) (editable), [`docs/Presentation.pdf`](docs/Presentation.pdf) (export) | 25-slide 16:9 deck covering problem, data, methods, proposed hybrid, protocol, results, OCR, task-by-task answers, discussion, conclusion, reproducibility and references (source: `scripts/build_presentation.py`) |
| Supporting figures | `outputs/figures/fig01_dataset_examples.png` … `fig09_ocr_showcase.png` | Dataset pairs, intensity analysis, tuning curves, overall & by-stratum metrics, per-image winners, SSIM maps, OCR summary and showcase |
| Frozen configurations | `configs/tuned_params.json`, `configs/ocr_protocol.json` | Selected hyperparameters, validation scores, protocol metadata, OCR front-end selection |
| Data artefacts | `data/manifest.csv`, `data/data_audit.json`, `data/ocr_ground_truth.csv`, `data/subset/`, `data/processed/` | Audit of the full archive, deterministic subset + split, grayscale caches, hand-verified OCR transcriptions |

---

## 10. Repository structure

```
Image_Project/
├── README.md                          ← this document
├── how_to_run.md                      practical run guide (setup, pipeline, GUI, report/deck, troubleshooting)
├── functions.md                       method-by-method reference: formulas, code, line numbers, call sites
├── runner.py                          interactive Tkinter GUI runner (choose photo, method, live parameters, save)
├── requirements.txt                   core pipeline (numpy, opencv-python, pillow, matplotlib, pandas)
├── requirements-ocr.txt               + rapidocr-onnxruntime (optional OCR probe)
├── requirements-dev.txt               + pytest, python-pptx (tests, report and deck builders)
├── .gitignore                         ignores .venv, caches, the ~1 GB full LPBlur archive
├── image student project 27.pdf       assignment brief (course material, read-only)
├── image/assignment.py                earlier band-filter exercise (course material, not used by the pipeline)
│
├── lp_enhance/                        Python package — the implementation
│   ├── __init__.py, __main__.py       package metadata and `python -m lp_enhance` entry point
│   ├── config.py                      constants, paths, method names, the fixed "proposed" configuration
│   ├── preprocessing.py               dataset discovery, archive audit, deterministic subset + split, manifest
│   ├── grayscale.py                   BT.601 RGB → uint8 grayscale conversion and PNG caches
│   ├── dataset.py                     loading grayscale pairs by split/stratum, OCR label loading
│   ├── methods.py                     the 10 enhancement methods + motion PSF + apply_method dispatch
│   ├── metrics.py                     MSE, PSNR, MAE, SSIM, SSIM maps, ReferenceStats, bootstrap CIs
│   ├── tuning.py                      validation-only grid search and hybrid stage-2 search
│   ├── evaluation.py                  frozen-parameter test evaluation, paired tests, tables, figures data
│   ├── ocr.py                         RapidOCR readability probe: protocol selection, normalisation, CER
│   ├── visualization.py               all matplotlib figures (overview, tuning, examples, SSIM, OCR)
│   └── pipeline.py                    CLI commands: prepare | tune | evaluate | ocr | visualize | all
│
├── scripts/
│   ├── download_data.py               downloads and extracts LPBlur.zip from the official link
│   ├── select_subset.py               runs the archive audit and builds the 600-pair subset + manifest
│   ├── build_report.py                builds docs/Final_Report.pdf (HTML → headless Chrome)
│   └── build_presentation.py          builds docs/Presentation.pptx and exports docs/Presentation.pdf
│
├── tests/                             82 pytest tests (conftest + 6 modules)
│   ├── conftest.py                    synthetic images, temporary manifests, stubbed OCR reader
│   ├── test_methods.py                (33 tests) method contracts, PSF, Wiener, MSR, validation
│   ├── test_metrics.py                (12 tests) metric identities, SSIM map, ReferenceStats, bootstrap
│   ├── test_dataset.py                (7 tests)  pair audit, subset/split determinism, BT.601 values
│   ├── test_tuning.py                 (9 tests)  ranking, caching, tiny-grid tuning, frozen config
│   ├── test_evaluation.py             (9 tests)  aggregation, winners, leakage guard, tables
│   └── test_ocr.py                    (12 tests) normalisation, CER, box merging, OCR evaluation
│
├── configs/
│   ├── tuned_params.json              frozen validation-selected parameters + validation scores + protocol
│   └── ocr_protocol.json              label-free selection of the OCR front-end (clahe8)
│
├── data/
│   ├── README.md                      data-folder documentation and provenance
│   ├── data_audit.json                full-archive audit (10,408 pairs, sizes, luminance stats, threshold counts)
│   ├── manifest.csv                   600 selected pairs: split, stratum, luminance/sharpness statistics
│   ├── ocr_ground_truth.csv           36 hand-transcribed held-out plates (19 normal + 17 low)
│   ├── subset/{blur,sharp}/           600 + 600 original RGB JPEG pairs (the exact images used)
│   └── processed/gray/{blur,sharp}/   600 + 600 cached uint8 grayscale PNGs (the pipeline's inputs)
│
├── outputs/
│   ├── tuning_results.csv             361 candidate configurations with validation metrics
│   ├── tuning_summary.csv             best configuration per method
│   ├── tuning_log.txt                 printed tuning log from the run used for the report
│   ├── metrics_per_image.csv          1,980 rows = 180 test images × (blur + 10 methods)
│   ├── metrics_summary.csv            overall and per-stratum aggregates with 95 % CIs and runtimes
│   ├── metrics_by_condition.csv       aggregates per illumination proxy stratum
│   ├── ocr_results.csv                432 rows = 36 plates × 12 variants (blur, 10 methods, sharp)
│   ├── ocr_summary.csv                overall OCR metrics with bootstrap CIs
│   ├── ocr_log.txt                    printed OCR log
│   ├── tables/
│   │   ├── table_main_results.{md,csv}                overall test table (SSIM, PSNR, MSE, MAE, time, SD, CI)
│   │   ├── table_by_condition.{md,csv}                per-stratum table with ΔPSNR / ΔSSIM vs blur
│   │   ├── table_paired_improvements_vs_blur.md       paired bootstrap CIs against the blurred input
│   │   ├── paired_improvements_vs_blur.csv            same table as data
│   │   ├── table_pairwise_vs_proposed.md              proposed vs every other method (SSIM / PSNR)
│   │   ├── pairwise_vs_proposed.csv                   same table as data
│   │   ├── per_image_winners.csv                      per-metric winner counts and lists
│   │   └── ocr_by_condition.csv                       OCR coverage / exact / CER per stratum
│   └── figures/
│       ├── fig01_dataset_examples.png                 blurred vs sharp RGB pairs with statistics
│       ├── fig02_intensity_analysis.png               histograms, luminance distribution, gradient energy
│       ├── fig03_tuning_curves.png                    validation tuning curves for all methods
│       ├── fig04_test_metrics_overall.png             held-out SSIM / PSNR / MSE bars with 95 % CIs
│       ├── fig05_test_metrics_by_condition.png        held-out metrics by stratum
│       ├── fig06_per_image_winners.png                per-image SSIM winner counts
│       ├── fig07_ssim_maps.png                        local SSIM maps for grab3022
│       ├── fig08_ocr_summary.png                      OCR coverage, exact match and CER, overall + by stratum
│       ├── fig09_ocr_showcase.png                     OCR showcase (the 3 plates with any OCR text)
│       └── examples/
│           ├── comparison_01.png … comparison_10.png  10 full comparison panels (12 tiles each)
│           └── examples_index.md, examples_index.csv  why each example was chosen + its metrics
│
└── docs/
    ├── Final_Report.pdf               final report (built by scripts/build_report.py)
    ├── Presentation.pptx              editable 16:9 slide deck (built by scripts/build_presentation.py)
    └── Presentation.pdf               PDF export of the deck (PowerPoint export)
```

Delivered sizes (for orientation): `data/subset/` ≈ 15 MB (1,200 JPEGs), `data/processed/` ≈ 4 MB,
`outputs/` ≈ 25 MB. The full LPBlur archive (`data/LPBlur/`, ≈ 1 GB) is not shipped; `scripts/download_data.py`
re-creates it if the subset needs to be re-sampled.

---

## 11. References

1. **Assignment brief.** *Image Processing Course Project* (`image student project 27.pdf`), Performance
   Task, groups of 5–6, deadline 27/12/2026, 15 marks. Local course document.
2. **Dataset paper.** H. Gong, M. Li, J. Wu, X. Qiu, J. Wang, Y. Zhang, S. Chen, and H. Zhang.
   *A Dataset and Model for Realistic License Plate Deblurring.* In Proceedings of the 33rd
   International Joint Conference on Artificial Intelligence (IJCAI), 2024.
   <https://arxiv.org/abs/2404.13677>
3. **LPBlur repository / download.** <https://github.com/haoyGONG/LPDGAN>
4. **Histogram equalisation.** R. C. Gonzalez and R. E. Woods. *Digital Image Processing* (4th ed.),
   Pearson, 2018 — Ch. 3 (intensity transformations and histogram processing).
5. **CLAHE.** K. Zuiderveld. *Contrast Limited Adaptive Histogram Equalization.* In Graphics Gems IV,
   Academic Press, 1994, pp. 474–485.
6. **Unsharp masking.** A. Polesel, G. Ramponi, and V. J. Mathews. *Image Enhancement via Adaptive
   Unsharp Masking.* IEEE Transactions on Image Processing, 9(3):505–510, 2000.
7. **Wiener filtering.** N. Wiener. *Extrapolation, Interpolation, and Smoothing of Stationary Time
   Series.* MIT Press, 1949; see also R. C. Gonzalez and R. E. Woods, *Digital Image Processing*,
   Ch. 5 (restoration in the presence of noise).
8. **Multi-scale Retinex.** D. J. Jobson, Z. Rahman, and G. A. Woodell. *A Multiscale Retinex for
   Bridging the Gap Between Color Images and the Human Observation of Scenes.* IEEE Transactions on
   Image Processing, 6(7):965–976, 1997.
9. **SSIM.** Z. Wang, A. C. Bovik, H. R. Sheikh, and E. P. Simoncelli. *Image Quality Assessment:
   From Error Visibility to Structural Similarity.* IEEE Transactions on Image Processing,
   13(4):600–612, 2004.
10. **PSNR / MSE.** Standard full-reference fidelity measures; see Gonzalez and Woods (ref. 4), Ch. 3.
11. **Bootstrap.** B. Efron and R. J. Tibshirani. *An Introduction to the Bootstrap.* Chapman & Hall, 1993.
12. **Levenshtein distance.** V. I. Levenshtein. *Binary Codes Capable of Correcting Deletions,
    Insertions, and Reversals.* Soviet Physics Doklady, 10(8):707–710, 1966.
13. **RapidOCR.** RapidAI. *RapidOCR: onnxruntime-based cross-platform OCR toolkit.*
    <https://github.com/RapidAI/RapidOCR> (version 1.2.3 used here; ONNX Runtime 1.32.0).
14. **LPIPS (suggested, not used).** R. Zhang, P. Isola, A. A. Efros, E. Shechtman, and O. Wang.
    *The Unreasonable Effectiveness of Deep Features as a Perceptual Metric.* CVPR 2018 — mentioned in the
    brief's workflow; excluded as a deep-feature metric outside the classical scope (§7).
15. **Automated license plate recognition context.** S. Du, M. Ibrahim, M. Shehata, and W. Badawy.
    *Automatic License Plate Recognition (ALPR): A State-of-the-Art Review.* IEEE Transactions on
    Circuits and Systems for Video Technology, 23(2):311–325, 2013.

---

## 12. Data citation and academic integrity

- **Data source and credit.** All images come from the public **LPBlur** dataset released by the
  LPDGAN authors (Gong et al., IJCAI 2024, <https://github.com/haoyGONG/LPDGAN>). We do not claim
  ownership of the images. The dataset's own licence/usage terms apply; it is used here for
  non-commercial course work. The archive was not modified; the 600-pair subset in `data/subset/` is
  an unaltered copy of selected files.
- **Paper title note.** The brief refers to the LPBlur paper as *“A Dataset and Model for Realistic
  License Plate Deblurring”*; the arXiv record (2404.13677, IJCAI 2024) is cited above. The LPBlur
  GitHub repository was originally associated with the LPDGAN code release, which is why the link in
  the brief points to `haoyGONG/LPDGAN`.
- **Reproducibility / integrity statement.** All numbers in this README, the report and the slides
  were produced by the code in this repository from the delivered data and frozen configurations. No
  test image was used to choose a hyperparameter, an OCR front-end or an example; the OCR ground truth
  was transcribed by hand from the sharp references before any OCR result was inspected; example
  selection uses a deterministic rule on held-out metrics. AI-assistance was used for code drafting,
  documentation and document layout; the group remains responsible for the content and should be able
  to explain every step at the presentation.
- **Discrepancies between brief and released archive** (10,408 vs 10,288 pairs; 350 × 150 vs
  224 × 112; no condition labels or rainy subset; no transcriptions) are documented in §3.2 and
  `data/README.md`. They were discovered during the audit and handled by an explicit low-light proxy
  and a hand-transcribed OCR subset, not by silently ignoring them.

---

## 13. Group members and contributions

> **Action required before submission:** replace the placeholders below with the real names, student
> IDs and a one-line description of each member's contribution. Member names also appear in the
> report (`docs/Final_Report.pdf`, cover and §10) and on the title and closing slides of the
> presentation (`docs/Presentation.pptx`); update the three sources together (README, report builder,
> deck builder) and rebuild. Course rules require groups of 5–6 students.

| # | Name | Student ID | Contribution |
| --- | --- | --- | --- |
| 1 | *[Member 1 — full name]* | *[ID]* | Dataset audit, subset selection, grayscale conversion and data documentation |
| 2 | *[Member 2 — full name]* | *[ID]* | Enhancement methods (HE, CLAHE, gamma, USM, filters) and their unit tests |
| 3 | *[Member 3 — full name]* | *[ID]* | Wiener deconvolution, multi-scale Retinex, proposed GD-USM hybrid |
| 4 | *[Member 4 — full name]* | *[ID]* | Metrics (MSE/PSNR/MAE/SSIM), validation-only tuning, statistical analysis |
| 5 | *[Member 5 — full name]* | *[ID]* | Evaluation tables, OCR readability probe, hand transcription of test plates |
| 6 | *[Member 6 — full name]* | *[ID]* | Figures, README, final report, presentation and quality assurance |

**Suggested presentation split (≈ 12–15 min + Q&A):** 1 → problem, dataset and audit; 2 → methods;
3 → proposed hybrid and deblurring; 4 → protocol, metrics and tuning; 5 → results, OCR and
discussion; 6 → limitations, conclusion and demo of the pipeline/README. Every member should be able
to answer questions about the leakage-free protocol and the main table.

---

### Quick links for the instructor

| What to open first | Path |
| --- | --- |
| Final report (PDF) | [`docs/Final_Report.pdf`](docs/Final_Report.pdf) |
| Presentation (PPTX / PDF) | [`docs/Presentation.pptx`](docs/Presentation.pptx) · [`docs/Presentation.pdf`](docs/Presentation.pdf) |
| Ten visual comparisons | [`outputs/figures/examples/examples_index.md`](outputs/figures/examples/examples_index.md) |
| Main results table | [`outputs/tables/table_main_results.md`](outputs/tables/table_main_results.md) |
| Data audit and subset description | [`data/README.md`](data/README.md) |
| Frozen tuned parameters | [`configs/tuned_params.json`](configs/tuned_params.json) |
| Run everything from the frozen config | `python -m lp_enhance all --skip-tune` |

*Project repository — Grayscale License Plate Image Enhancement for Improved Character Recognition.
Prepared for the Image Processing course, 2026.*
