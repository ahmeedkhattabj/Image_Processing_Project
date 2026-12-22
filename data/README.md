# Data folder

This folder contains the **600-pair LPBlur subset** used in the project and
all data artefacts needed to reproduce the reported results. The full LPBlur
archive is *not* committed (about 112 MB zipped, ~1 GB extracted); it can be
re-downloaded with `scripts/download_data.py` (official Google Drive link from
the LPDGAN repository, see below).

## Provenance

- Dataset: **LPBlur** (blurred / sharp license-plate image pairs, Chinese plates).
- Official repository: <https://github.com/haoyGONG/LPDGAN>
- Paper: H. Gong, Y. Feng, Z. Zhang, X. Hou, J. Liu, S. Huang and H. Liu,
  *A Dataset and Model for Realistic License Plate Deblurring*, IJCAI 2024,
  <https://arxiv.org/abs/2404.13677> (see the repository for the license
  terms; the data are used here for non-commercial coursework only).
- Archive: `LPBlur.zip` (about 112,151,832 bytes), folders `blur/` and `sharp/`
  with identically named files `grabN.jpg`.

## What the released archive actually contains (`data_audit.json`)

| Property | Paper / brief | Released archive (audited) |
| --- | --- | --- |
| Number of pairs | 10,288 | **10,408** paired files |
| Crop size | 224 × 112 | **350 × 150** RGB JPEG |
| Condition labels | normal / low-light / rainy | **none** (only `blur/` and `sharp/`) |
| Text transcriptions | none | none |

Because no condition metadata is published, the project defines an explicit
**low-light proxy**: mean BT.601 grayscale luminance of the blurred image
below **50 / 255** (2,118 of 10,408 pairs, about 20.3 %, in the full archive).
No rainy subset can be identified from the archive, which is stated as a
limitation in the README and report.

## Selected subset and splits (`manifest.csv`)

- 600 pairs = 300 low-light proxy + 300 normal-light proxy, sampled without
  replacement from the full archive with Python `random.Random(42)`.
- Stratified 70 / 30 split **within each stratum**:
  - `tune` (validation only, used for all hyperparameter selection): 420 pairs (210 low + 210 normal).
  - `test` (held out, loaded only by final evaluation / reporting): 180 pairs (90 low + 90 normal).
- `manifest.csv` starts with `#` metadata comments and then one row per pair
  with id, filename, split, stratum, intensity/sharpness statistics.

## Folder layout

```
data/
  manifest.csv                 600 selected pairs, split + stratum + statistics
  data_audit.json              audit of the full released archive
  ocr_ground_truth.csv         36 hand-verified plate transcriptions (test split)
  subset/blur/*.jpg            600 original blurred RGB crops
  subset/sharp/*.jpg           600 original sharp RGB crops
  processed/gray/blur/*.png    600 cached grayscale PNGs (BT.601)
  processed/gray/sharp/*.png   600 cached grayscale PNGs (BT.601, same transform)
```

## OCR ground truth

LPBlur has no text labels. For the OCR readability probe, 40 test-split images
(20 low + 20 normal) were sampled once with NumPy seed 2026 and the plate
strings were transcribed by hand from the sharp references. Four candidates
that were visually ambiguous or cropped were discarded, leaving **36 images
(19 normal + 17 low)** in `ocr_ground_truth.csv`. Labels are stored without
dots/separators; OCR output is normalised identically before comparison.

## Regenerating the data

```bash
python scripts/download_data.py                          # -> data/LPBlur/{blur,sharp}
python scripts/select_subset.py --full-dir data/LPBlur   # rebuild subset + manifest + audit
python -m lp_enhance prepare                             # rebuild grayscale PNG caches
```

The delivered project already contains the subset, the grayscale caches and
the manifest, so these steps are only needed to verify reproducibility from
the raw archive.
