# Coding Files Reference

This document explains **every coding file in the project** — what each `.py` file is responsible for,
its main functions/classes with line numbers, what it reads and writes, and which other files call it.

- **26 Python files**, **10,922 lines** in total (counted from the delivered files; blank lines and
  docstrings included).
- For the *methods* themselves (formulas, full source, parameters) see [`functions.md`](functions.md).
- For how to run everything see [`how_to_run.md`](how_to_run.md); for results and methodology see
  [`README.md`](README.md) and [`docs/Final_Report.pdf`](docs/Final_Report.pdf).

> Line numbers refer to the delivered version of each file. If a file was edited later, search for
> the function name instead.

**Contents:** [1. Quick index](#1-quick-index) · [2. Project tree](#2-project-tree) ·
[3. Entry points](#3-entry-points-the-four-ways-the-code-is-run) · [4. runner.py](#4-runnerpy--interactive-gui) ·
[5. lp_enhance package](#5-lp_enhance--the-core-package) · [6. scripts](#6-scripts--data-and-deliverable-builders) ·
[7. tests](#7-tests--automated-test-suite) · [8. image/assignment.py](#8-imageassignmentpy--earlier-course-exercise) ·
[9. Execution flows](#9-end-to-end-execution-flows) · [10. Non-code files](#10-non-code-files-quick-orientation) ·
[11. Maintenance map](#11-maintenance-map)

---

## 1. Quick index

| File | Lines | Role | Main entry points |
| --- | --- | --- | --- |
| [`runner.py`](runner.py) | 1329 | Tkinter GUI to open any photo, pick a method, tune parameters, preview, measure and save | `main()` |
| `lp_enhance/__init__.py` | 8 | Package docstring and `__version__ = "1.0.0"` | — |
| `lp_enhance/__main__.py` | 13 | Makes `python -m lp_enhance` work; forces UTF-8 console output | `python -m lp_enhance` |
| `lp_enhance/config.py` | 61 | All project paths, design constants (seed 42, 600 pairs, threshold 50, 30 % test) and dataset URLs | imported everywhere |
| `lp_enhance/grayscale.py` | 79 | BT.601 RGB → grayscale conversion, image readers, lossless PNG writer | `rgb_to_gray`, `read_rgb`, `read_gray`, `save_gray` |
| `lp_enhance/dataset.py` | 314 | Pair discovery, full-archive audit, balanced subset sampling + tune/test split, manifest I/O | `audit_dataset`, `build_manifest`, `load_manifest` |
| `lp_enhance/preprocessing.py` | 98 | Builds grayscale PNG caches and loads a split (`tune` / `test`) as arrays | `prepare_grayscale`, `load_split` |
| `lp_enhance/methods.py` | 476 | Ten enhancement methods, motion PSF, `apply_method` dispatcher, defaults | `apply_method` (see [`functions.md`](functions.md)) |
| `lp_enhance/metrics.py` | 245 | MSE, PSNR, MAE, SSIM, SSIM maps, cached `ReferenceStats`, bootstrap/analytic CIs, image statistics | `mse`, `psnr`, `ssim`, `ReferenceStats` |
| `lp_enhance/tuning.py` | 560 | Validation-only grid search (361 candidates) + hybrid stage 2; writes `tuned_params.json` | `run_tuning`, `load_tuned_params` |
| `lp_enhance/evaluation.py` | 512 | Held-out test evaluation, aggregation, paired tests, winners, CSV/Markdown tables | `run_evaluation` |
| `lp_enhance/ocr.py` | 502 | Optional RapidOCR readability probe: text normalisation, CER, detection merging, protocol selection | `evaluate_ocr`, `select_ocr_protocol` |
| `lp_enhance/visualization.py` | 964 | All Matplotlib figures: dataset, tuning, metrics, 10 example panels, SSIM maps, OCR | `run_visualizations` |
| `lp_enhance/pipeline.py` | 214 | Stage orchestration and the `python -m lp_enhance` CLI (`prepare/tune/evaluate/ocr/visualize/all`) | `main`, `build_parser` |
| `scripts/download_data.py` | 96 | Downloads `LPBlur.zip` from Google Drive and extracts `blur/` + `sharp/` | `main()` |
| `scripts/select_subset.py` | 97 | CLI wrapper around the audit + subset + manifest pipeline | `main()` |
| `scripts/build_report.py` | 2292 | Builds the 44-page report (`HTML → Chrome → PDF`, PyMuPDF finalisation) | `main()`, `build()` |
| `scripts/build_presentation.py` | 1841 | Builds the 25-slide deck with `python-pptx` and exports PDF via PowerPoint COM | `main()`, `build()` |
| `tests/conftest.py` | 56 | Pytest fixtures: deterministic RNG, synthetic blurred/sharp plate pair, records | fixtures |
| `tests/test_methods.py` | 186 | 33 tests for methods, PSF, Wiener, hybrids, `apply_method` | `pytest` |
| `tests/test_metrics.py` | 129 | 12 tests for BT.601 conversion and all metrics/CIs | `pytest` |
| `tests/test_dataset.py` | 166 | 7 tests for discovery, audit, subset determinism, manifest, OCR labels | `pytest` |
| `tests/test_tuning.py` | 181 | 9 tests for grids, ranking, caches, tiny-grid tuning, frozen params | `pytest` |
| `tests/test_evaluation.py` | 213 | 9 tests for evaluation, aggregation, winners, leakage guard, tables | `pytest` |
| `tests/test_ocr.py` | 173 | 12 tests for normalisation, CER, merging, protocol, OCR evaluation with a stub reader | `pytest` |
| `image/assignment.py` | 117 | Earlier course exercise (band-reject / band-pass FFT filter); **not** part of the pipeline | run manually |

---

## 2. Project tree

```
Image_Project/
├── runner.py                       interactive Tkinter GUI (project root)
├── lp_enhance/                     core Python package (importable, CPU-only)
│   ├── __init__.py                 package metadata
│   ├── __main__.py                 python -m lp_enhance entry point
│   ├── config.py                   paths + design constants
│   ├── grayscale.py                BT.601 grayscale conversion and image I/O
│   ├── dataset.py                  archive audit, subset selection, manifest
│   ├── preprocessing.py            grayscale caches and split loading
│   ├── methods.py                  the 10 enhancement methods + dispatch
│   ├── metrics.py                  MSE/PSNR/MAE/SSIM + confidence intervals
│   ├── tuning.py                   validation-only grid search
│   ├── evaluation.py               held-out test evaluation + tables
│   ├── ocr.py                      optional RapidOCR readability probe
│   ├── visualization.py            all figures
│   └── pipeline.py                 stage orchestration + CLI
├── scripts/                        standalone command-line utilities
│   ├── download_data.py            fetch + extract LPBlur archive
│   ├── select_subset.py            audit archive + build the 600-pair subset
│   ├── build_report.py             generate docs/Final_Report.pdf
│   └── build_presentation.py       generate docs/Presentation.pptx + .pdf
├── tests/                          pytest suite (82 tests)
│   ├── conftest.py
│   ├── test_methods.py
│   ├── test_metrics.py
│   ├── test_dataset.py
│   ├── test_tuning.py
│   ├── test_evaluation.py
│   └── test_ocr.py
├── image/
│   └── assignment.py               earlier band-filter exercise (course material)
├── configs/                        frozen JSON configurations (not code)
├── data/                           subset, grayscale caches, manifest, OCR labels (not code)
├── outputs/                        metrics CSVs, tables, figures (not code)
├── docs/                           final report + presentation (not code)
├── requirements*.txt               dependency lists
├── README.md, how_to_run.md, functions.md, files.md
└── image student project 27.pdf    assignment brief
```

---

## 3. Entry points (the four ways the code is run)

| Command | Starts in | What happens |
| --- | --- | --- |
| `python runner.py` | `runner.py::main` | Opens the desktop GUI; all work happens on the user's chosen photo in memory and in the saved output file |
| `python -m lp_enhance <stage>` | `lp_enhance/__main__.py` → `pipeline.py::main` | Runs one pipeline stage (`prepare`, `tune`, `evaluate`, `ocr`, `visualize`) or `all` |
| `python scripts/<name>.py` | each script's `main()` | Data download (`download_data.py`), subset creation (`select_subset.py`), report build (`build_report.py`), deck build (`build_presentation.py`) |
| `python -m pytest -q` | `tests/` | Runs the 82 automated tests in about 1.5 s |

`lp_enhance` never runs code at import time: every stage imports its heavy dependencies lazily
inside the stage functions in `pipeline.py`. That is why the OCR package is optional and why the
tests can import the package without RapidOCR installed.

---

## 4. `runner.py` — interactive GUI

**1329 lines · project root · requires Tkinter (bundled with Python on Windows), Pillow, NumPy, OpenCV.**

A standalone Tkinter/ttk front end over `lp_enhance.methods.apply_method` and `lp_enhance.metrics`.
It does not read or write pipeline outputs except the frozen defaults in `configs/tuned_params.json`.
It is the only file outside the package that imports `lp_enhance` from the project root.

| Section | Lines | What it contains |
| --- | --- | --- |
| Module docstring, imports, path setup | 1–61 | Ensures the project root is importable; imports `apply_method`, `DEFAULT_PARAMS`, `METHOD_LABELS`, metrics, `read_rgb`, `rgb_to_gray`, `TUNED_PARAMS_PATH` |
| Palette, fonts, `NO_OP` constant | 64–90 | Colours and Segoe UI/Consolas font tuples |
| `OPTION_ORDER`, `option_label`, `OPTION_LABELS`, `LABEL_TO_KEY` | 98–118 | Dropdown order: *No operation*, proposed, CLAHE, gamma, unsharp, Wiener, Gaussian, median, MSR, CLAHE+USM, HE |
| `METHOD_INFO` | 120–167 | One-paragraph explanation shown under the method picker |
| `ParamSpec` dataclass | 170–180 | Describes one slider/entry: name, label, kind (`float`/`int`/`choice`), range, default, format |
| `PARAM_SPECS` | 183–237 | Per-method UI controls and limits (matches the parameters in `lp_enhance/methods.py`) |
| `IMAGE_FILETYPES`, `NO_REF_HINT` | 239–253 | Open/save dialog filters and the "no sharp reference" hint text |
| `fmt_value`, `load_tuned_config`, `find_lpblur_reference`, `format_psnr`, `format_delta` | 259–324 | Pure helpers: formatting, reading tuned JSON, auto-pairing `blur/x.jpg` ↔ `sharp/x.jpg`, metric delta text/colour tag |
| `RunnerApp` | 330–1311 | The whole window (see below) |
| `main()` | 1317–1325 | Creates `tk.Tk()`, exits with a friendly message if no display is available, starts `mainloop()` |

**`RunnerApp` structure**

| Group | Methods (lines) | Behaviour |
| --- | --- | --- |
| Setup | `__init__` 333–358, `_setup_style` 368–461, `_build_ui` 463–513, `_build_left` 515–600, `_build_right` 602–674, `_bind_shortcuts` 676–685 | Builds the toolbar, left control card, preview `Notebook` (Side by side / Original / Result / Inspect map), metrics card and status bar; binds `Ctrl+O`, `Ctrl+R`, `Ctrl+S`, `F5` |
| Method & parameters | `_defaults_for` 690–694, `_on_method_changed` 696–703, `_update_method_info` 705–714, `_build_param_widgets` 716–800, `_current_params` 802–810, `_set_param_values` 812–826, `use_tuned_values` 828–836, `use_library_defaults` 838–843 | Rebuilds sliders/entries per method; tuned defaults come from `configs/tuned_params.json`, library defaults from `DEFAULT_PARAMS`; slider traces schedule a debounced re-apply (170 ms) when *Live preview* is on |
| Files | `open_image` 851–858, `load_image` 860–900, `open_reference` 902–940, `clear_reference` 942–954, `save_result` 956–989 | Opens any PIL-readable image → `rgb_to_gray`; auto-attaches the sharp partner when the file sits in a `blur/` folder; rejects a reference of different size; saves PNG/JPEG/TIFF/BMP |
| Apply & measure | `_apply_now` 994–1034, `_on_param_changed` 1036–1047, `_update_image_info` 1055–1069, `_metric_values` 1079–1085, `_update_metrics` 1087–1130, `_make_inspect` 1132–1151 | Calls `apply_method(key, orig, params)` (or copies the original for *No operation*); times it; computes SSIM/PSNR/MSE/MAE for original vs result against the reference; builds the inspect map (local `ssim_map` heat-map, or `|result − original| × 4` without a reference) |
| Drawing | `_fit` 1157–1161, `_schedule_redraw` 1163–1169, `_redraw` 1171–1195, `_draw_empty` 1197–1210, `_draw_single` 1212–1253, `_draw_side` 1255–1311 | Fits images into the canvas with LANCZOS resampling, keeps `ImageTk.PhotoImage` references alive, draws captions, borders and the split divider |

**Data flow:** `path → read_rgb → rgb_to_gray → orig` → `apply_method` → `result` → (`ssim`, `psnr`,
`mse`, `mae`, `ssim_map`) and `ImageTk` display / `PIL.Image.save`.

---

## 5. `lp_enhance/` — the core package

The package is pure CPU Python (NumPy, OpenCV, Pillow, Matplotlib, pandas). Module import order along
the pipeline is:

```
config → grayscale → dataset → preprocessing → methods → metrics → tuning → evaluation → ocr → visualization → pipeline
```

### 5.1 `lp_enhance/__init__.py` — 8 lines

Package docstring ("Classical grayscale enhancement of LPBlur license-plate images…") and
`__version__ = "1.0.0"`. No imports, so importing `lp_enhance` is free.

### 5.2 `lp_enhance/__main__.py` — 13 lines

Makes `python -m lp_enhance <command>` work. It reconfigures `stdout`/`stderr` to UTF-8 (Windows
consoles otherwise default to cp1252 and mangle `γ`, `σ`, `×`, `Δ` in printed parameter summaries)
and calls `lp_enhance.pipeline.main()`.

### 5.3 `lp_enhance/config.py` — 61 lines

Single source of truth for **paths and experimental-design constants**; imported by nearly every
other module. It contains no functions.

| Group | Constants (lines) | Value / purpose |
| --- | --- | --- |
| Project root | `ROOT` (7) | `Path(__file__).resolve().parents[1]` |
| Data paths | `DATA_DIR`, `SUBSET_DIR`, `SUBSET_BLUR_DIR`, `SUBSET_SHARP_DIR`, `MANIFEST_PATH`, `AUDIT_PATH`, `GRAY_DIR`, `GRAY_BLUR_DIR`, `GRAY_SHARP_DIR`, `OCR_LABELS_PATH` (12–21) | `data/…` locations |
| Config paths | `CONFIGS_DIR`, `TUNED_PARAMS_PATH`, `OCR_PROTOCOL_PATH` (26–28) | `configs/tuned_params.json`, `configs/ocr_protocol.json` |
| Output paths | `OUTPUT_DIR`, `FIGURES_DIR`, `TABLES_DIR`, `EXAMPLES_DIR`, `TUNING_RESULTS_PATH`, `TUNING_SUMMARY_PATH`, `METRICS_IMAGE_PATH`, `METRICS_SUMMARY_PATH`, `METRICS_CONDITION_PATH`, `OCR_RESULTS_PATH`, `OCR_SUMMARY_PATH` (30–40) | `outputs/…` locations |
| Docs | `DOCS_DIR` (42) | `docs/` |
| Design | `SEED = 42`, `N_SELECTED = 600`, `LOW_LIGHT_THRESHOLD = 50.0`, `TEST_FRACTION = 0.30`, `N_EXAMPLES = 10`, `OCR_IMAGE_SIZE = (350, 150)` (47–52) | Deterministic sampling, low-light proxy threshold, 70/30 split, number of comparison panels |
| Provenance | `DATASET_REPO_URL`, `DATASET_PAPER_URL`, `DATASET_DRIVE_ID`, `DATASET_DRIVE_URL` (55–61) | LPDGAN GitHub, arXiv:2404.13677, Google Drive download link used by `scripts/download_data.py` |

### 5.4 `lp_enhance/grayscale.py` — 79 lines

Implements the mandatory grayscale step: **the same BT.601 luma transform is applied to both the
blurred input and its sharp reference**.

| Function | Lines | What it does |
| --- | --- | --- |
| `LUMA_WEIGHTS` | 15 | `(0.299, 0.587, 0.114)` — ITU-R BT.601 weights |
| `rgb_to_gray(rgb)` | 18–42 | Accepts `(H, W, 3)` RGB (or already 2-D) and returns contiguous `uint8` `(H, W)` via `arr @ weights`, `np.rint`, clip to 0–255 |
| `read_rgb(path)` | 45–49 | Reads any PIL-supported image as an RGB `uint8` array |
| `read_gray(path)` | 52–55 | `read_rgb` → `rgb_to_gray` |
| `read_gray_pair(blur_path, sharp_path)` | 58–67 | Reads both, raises `ValueError` if their shapes differ |
| `save_gray(path, image)` | 70–79 | Validates 2-D input, creates parent folders, writes an optimised lossless 8-bit PNG (`mode="L"`) |

**Used by:** `dataset.py` (luminance proxy, manifest statistics), `preprocessing.py` (PNG caches and
on-the-fly fallback), `visualization.py` (reading tiles), `runner.py` (opening photos), `pipeline.py`
indirectly, and `tests/test_metrics.py`.

### 5.5 `lp_enhance/dataset.py` — 314 lines

Everything about **dataset discovery, the archive audit, the deterministic subset and the manifest**.
Reads the original RGB JPEGs; writes `data/subset/`, `data/manifest.csv`, `data/data_audit.json`.

| Function | Lines | What it does |
| --- | --- | --- |
| `_numeric_key(name)` | 35–39 | Sorts `grab123.jpg` numerically so file order is stable across filesystems |
| `discover_pairs(blur_dir, sharp_dir)` | 42–54 | Returns `(common, blur_only, sharp_only)` sorted names; raises `FileNotFoundError` if folders are missing |
| `_blur_luminance(blur_dir, name)` | 57–62 | Mean BT.601 luminance of one blurred JPEG (basis of the low-light proxy) |
| `_gradient_energy(gray)` | 65–66 | Thin wrapper around `metrics.image_statistics` |
| `audit_dataset(blur_dir, sharp_dir, low_light_threshold=50.0)` | 69–140 | Scans **every** pair: counts, unpaired files, invalid files, resolution/mode histograms, luminance mean/std/percentiles, counts at thresholds 40/50/60/70; returns a JSON-ready dict |
| `build_manifest(blur_dir, sharp_dir, n_total=600, seed=42, …)` | 143–245 | Computes luminance for the whole pool, splits into `< 50` (low) and `≥ 50` (normal), samples 300 + 300 with `random.Random(42)`, splits each stratum 70/30 into `tune`/`test` (420/180), records per-image blur/sharp mean/std/median/gradient statistics; returns a DataFrame with sampling metadata in `.attrs` |
| `materialize_subset(manifest, blur_dir, sharp_dir, out_dir)` | 248–265 | Copies the selected original JPEG pairs into `data/subset/{blur,sharp}` |
| `save_manifest(manifest, path, …)` | 268–293 | Writes the CSV with leading `#` metadata comments (seed, threshold, pool sizes) |
| `load_manifest(path)` | 296–299 | `pd.read_csv(..., comment="#")` |
| `split_manifest(manifest, split)` | 302–308 | Filters to `tune` or `test`; raises on an unknown or empty split |
| `write_audit_json(audit, path)` | 311–314 | Writes `data/data_audit.json` |

**Used by:** `scripts/select_subset.py` (the only caller of `audit_dataset`/`build_manifest`/
`materialize_subset`/`write_audit_json`), `pipeline.py` (`load_manifest`), `preprocessing.py`
(`split_manifest`), `evaluation.py`, `visualization.py`, and `tests/test_dataset.py`.

> Note: the README repository tree previously described `dataset.py` and `preprocessing.py` the
> other way round; this document describes the actual code (and the README tree has been corrected).

### 5.6 `lp_enhance/preprocessing.py` — 98 lines

Turns the selected original pairs into **cached `uint8` grayscale arrays** for tuning and evaluation.

| Function | Lines | What it does |
| --- | --- | --- |
| `prepare_grayscale(manifest, subset_dir, gray_dir, *, overwrite=False)` | 16–50 | For each row converts `subset/blur/<file>` and `subset/sharp/<file>` with `rgb_to_gray(read_rgb(...))` and saves `gray/blur/<id>.png`, `gray/sharp/<id>.png`; skips existing files unless `overwrite`; returns `{"written", "skipped", "total"}` |
| `_load_png_gray(path)` | 53–58 | Loads a PNG and checks it is 2-D |
| `load_split(manifest, split, *, subset_dir, gray_dir, prefer_cache=True)` | 61–98 | Returns `[{"id", "filename", "illumination", "blur", "sharp"}, …]`; reads the PNG cache when present, otherwise converts the JPEGs on the fly with the same BT.601 formula; checks blur/sharp shapes match |

**Used by:** `pipeline.py` (`stage_prepare`, `stage_tune`, `stage_ocr`), `evaluation.py`
(`run_evaluation`, lazily imported), `visualization.py` (`run_visualizations`), and
`tests/test_methods.py`/`tests/test_evaluation.py` indirectly.

### 5.7 `lp_enhance/methods.py` — 476 lines

The **ten enhancement methods** plus the motion PSF, the registry and the uniform dispatcher.
Full method-by-method documentation (formulas, code, parameters, call sites) is in
[`functions.md`](functions.md); here is the map:

| Symbol | Lines | Role |
| --- | --- | --- |
| `METHOD_LABELS`, `METHOD_ORDER`, `SHORT_LABELS` | 28–72 | Display names, table/figure order, compact labels |
| `_check_gray`, `_to_uint8` | 75–85 | Enforce 2-D `uint8` in / rounded, clipped `uint8` out |
| `hist_eq_method` | 91–94 | Global histogram equalisation (`cv2.equalizeHist`) |
| `clahe_method` | 100–115 | CLAHE with `clip_limit`, `tile_size` |
| `gamma_method` | 124–136 | Power-law LUT (`γ`) |
| `unsharp_method` | 142–168 | Unsharp mask `I + λ(I − G_σ*I)` with threshold |
| `motion_psf` | 174–222 | Normalised anti-aliased linear-motion point-spread function |
| `wiener_method` | 225–288 | Frequency-domain Wiener deconvolution with mirror padding |
| `gaussian_method` | 294–308 | Isotropic Gaussian low-pass filter |
| `median_method` | 311–317 | Odd-kernel median filter |
| `msr_method` | 323–365 | Multi-scale Retinex with moment matching |
| `clahe_unsharp_method` | 371–383 | Hybrid: CLAHE then USM |
| `proposed_method` | 389–410 | Proposed GD-USM: Gaussian then USM |
| `METHOD_REGISTRY`, `DEFAULT_PARAMS`, `apply_method` | 414–476 | Name → function map, library defaults, validated dispatch; `blur`/`sharp` return copies |

**Used by:** `tuning.py`, `evaluation.py`, `ocr.py`, `visualization.py`, `runner.py`,
`tests/test_methods.py`; `scripts/build_presentation.py` also calls `gaussian_method` and
`proposed_method` directly to render the two GD-USM stage tiles on slide 9.

### 5.8 `lp_enhance/metrics.py` — 245 lines

Full-reference quality metrics against the sharp reference, implemented directly with NumPy/OpenCV
(no scikit-image dependency). Every function validates 2-D inputs and equal shapes.

| Symbol | Lines | What it does |
| --- | --- | --- |
| Constants | 21–25 | `DATA_RANGE = 255`, `K1 = 0.01`, `K2 = 0.03`, `SSIM_WINDOW = 11`, `SSIM_SIGMA = 1.5` |
| `QualityMetrics` (dataclass) | 29–38 | Holds `mse`, `psnr`, `ssim`, `mae`; `as_dict()` |
| `_as_float64`, `_gaussian_1d`, `_gaussian_filter`, `_check_pair`, `_SSIM_1D` | 41–69 | Input checks and the separable 11×11 Gaussian window (`cv2.sepFilter2D`, reflect-101) |
| `mse(reference, processed)` | 72–78 | Mean squared error |
| `mae(reference, processed)` | 81–87 | Mean absolute error |
| `_psnr_from_mse`, `psnr(...)` | 90–99 | `10·log10(255²/MSE)`, `+inf` when MSE is 0 |
| `ReferenceStats` | 103–160 | Precomputes reference-dependent terms (`mu_ref`, `sigma_ref_sq`); `from_image`, `_ssim_map`, `ssim`, `ssim_map`, `evaluate` → `QualityMetrics`. Used to score hundreds of candidates per image without re-filtering the reference |
| `ssim(reference, processed)`, `ssim_map(...)` | 163–180 | Mean SSIM and full-size SSIM map (Wang et al. 2004 formulation) |
| `evaluate_image(reference, processed)` | 183–186 | All four metrics in one call |
| `mean_ci(values)` | 189–204 | Analytic 95 % CI (`mean ± 1.96·s/√n`) |
| `bootstrap_ci(values, n_boot=4000, seed=42)` | 207–226 | Percentile bootstrap CI for the mean, deterministic |
| `image_statistics(gray)` | 229–245 | mean, std, min, max, median, p05, p95, gradient energy |

**Used by:** `dataset.py` (`image_statistics`), `tuning.py` (`ReferenceStats`, `bootstrap_ci`),
`evaluation.py` (`ReferenceStats`, `mean_ci`, `bootstrap_ci`), `visualization.py`
(`ReferenceStats`), `ocr.py` (`bootstrap_ci`), `runner.py` (`mse`, `psnr`, `mae`, `ssim`,
`ssim_map`), and `tests/test_metrics.py` / `tests/test_evaluation.py` / `tests/test_tuning.py`.

### 5.9 `lp_enhance/tuning.py` — 560 lines

**Validation-only hyperparameter search.** The test split is never loaded in this module; the
protocol is enforced again by `evaluation.py`.

| Symbol | Lines | What it does |
| --- | --- | --- |
| `_grid(**axes)` | 41–43 | Cartesian product of parameter lists → list of dicts |
| `SINGLE_GRIDS` | 46–74 | Search grids per method (1 + 18 + 7 + 35 + 160 + 10 + 4 + 6 = 241 candidates) |
| `HYBRID_TOP_K`, `HYBRID_USM_GRID` | 79–84 | Stage 2: top-3 CLAHE / top-3 Gaussian × USM grid (5 amounts × 4 sigmas) |
| `PARAM_KEYS_BY_METHOD` | 86–97 | Canonical parameter order per method |
| `params_to_json`, `_Score` | 100–123 | Stable parameter string; running mean accumulator |
| `_rank_key`, `_sample_indices`, `_reference_caches` | 126–142 | Ranking `(SSIM, PSNR, −MSE)`; deterministic subsample (`--limit`); cached `ReferenceStats` |
| `score_method_config`, `score_blur_baseline` | 145–172 | Score one candidate on the validation records; validation score of the unenhanced input |
| `tune_single_methods` | 183–239 | Stage 1: loops over `SINGLE_GRIDS`, scores every candidate, ranks rows |
| `_wiener_frequency_masks`, `_tune_wiener` | 242–315 | Fast equivalent of the Wiener grid: the input DFT is computed once per image and 160 Wiener masks are applied in the frequency domain |
| `_top_configs` | 321–335 | Top-k distinct parameter dictionaries for one method |
| `tune_hybrids` | 338–448 | Stage 2: CLAHE+USM and proposed Gaussian→USM combinations; caches Gaussian pre-filter outputs per image |
| `run_tuning` | 451–552 | Runs both stages, selects the rank-1 configuration per method, writes `configs/tuned_params.json`, `outputs/tuning_results.csv` (361 rows) and `outputs/tuning_summary.csv` |
| `load_tuned_params` | 555–560 | Reads `tuned_params.json` → `{method: {param: value}}` |

**Used by:** `pipeline.py::stage_tune`, `evaluation.py` (`load_tuned_params`), `visualization.py`
(`load_tuned_params`), `tests/test_tuning.py`; `runner.py` reads the same JSON with its own small
loader (`load_tuned_config`) so it does not depend on pandas.

### 5.10 `lp_enhance/evaluation.py` — 512 lines

Scores the **frozen** configuration on the 180 held-out test pairs, aggregates and writes tables.
The test split is loaded only here.

| Function | Lines | What it does |
| --- | --- | --- |
| `HIGHER_IS_BETTER`, `MAIN_COLUMNS` | 35–38 | Metric directions; column order for the main table |
| `_ensure_frozen_protocol` | 44–55 | Refuses to evaluate if `tuned_params.json` says `test_split_used_for_tuning: true` or `selection_split != "tune"` |
| `_method_params` | 62–71 | Parameters for a method: explicit override → tuned → library default |
| `evaluate_records` | 77–152 | For each test record and each method (+ `blur` baseline): applies the method, times it, computes MSE/PSNR/SSIM/MAE via `ReferenceStats`, stores deltas vs blur |
| `_aggregate_block` | 158–191 | Mean/std/median/CI and win-rate statistics for a group |
| `summarise_overall` | 194–207 | One row per method with improvements over blur and SSIM rank |
| `summarise_by_condition` | 210–217 | Same statistics split into `low` / `normal` illumination proxy strata |
| `paired_improvements` | 220–251 | Paired differences vs blur with bootstrap 95 % CIs (ΔPSNR, ΔSSIM, relative MSE reduction, win rates) |
| `pairwise_against` | 254–283 | Proposed vs every other method (paired ΔSSIM and ΔPSNR with CIs) |
| `per_image_winners` | 286–304 | For every image, which non-baseline method achieves the best value (ties all count) |
| `format_markdown_table`, `_main_table` | 310–337 | Markdown rendering helpers (also reused by `visualization.py`) |
| `write_tables` | 340–444 | Writes `outputs/tables/*.md` and `*.csv`: main results, by-condition, paired improvements, pairwise, winners, OCR tables |
| `run_evaluation` | 450–512 | Orchestrates the above; writes `outputs/metrics_per_image.csv` (1,980 rows), `metrics_summary.csv`, `metrics_by_condition.csv` and the tables; returns a dict with all frames |

**Used by:** `pipeline.py::stage_evaluate`, `visualization.py` (`format_markdown_table`,
`per_image_winners`), `tests/test_evaluation.py`.

### 5.11 `lp_enhance/ocr.py` — 502 lines

**Optional readability probe** with RapidOCR. Importing the module never imports RapidOCR; the
dependency is loaded lazily inside `OCRReader.__init__`, so the rest of the project runs without
`requirements-ocr.txt`.

| Function / class | Lines | What it does |
| --- | --- | --- |
| `normalize_plate_text`, `is_plausible_plate` | 56–75 | Upper-case, Unicode NFKC, strip separators/punctuation, keep `0-9A-Z` and CJK; cheap syntax check |
| `edit_distance`, `character_error_rate` | 78–107 | Levenshtein distance and CER (`distance / len(reference)`) |
| `_frontend_raw`, `_frontend_clahe`, `OCR_PROTOCOLS`, `PROTOCOL_DESCRIPTIONS` | 113–138 | Fixed OCR front-ends converting grayscale → 3-channel BGR: `raw`, `clahe4`, `clahe8` (frozen choice), `clahe4_x2` (2× upscale) |
| `OCRReading` (dataclass) | 145–157 | `text`, `raw_text`, `confidence`, `fragments`; `as_dict()` |
| `_overlap_suffix_prefix`, `merge_detections` | 160–209 | Orders RapidOCR boxes left-to-right, merges overlapping fragments, computes length-weighted confidence |
| `OCRReader` | 212–232 | Lazy `rapidocr_onnxruntime.RapidOCR` wrapper; applies the chosen front-end, returns one merged `OCRReading` |
| `_label_free_score` | 238–247 | Confidence-weighted recognised characters (no ground truth needed) |
| `select_ocr_protocol` | 250–311 | Chooses the front-end on 24 **validation sharp references** only, saves `configs/ocr_protocol.json` |
| `load_ocr_protocol`, `save_ocr_protocol` | 314–327 | Read/write the frozen protocol name |
| `load_ground_truth` | 333–339 | Loads `data/ocr_ground_truth.csv` (36 hand transcriptions, `comment="#"`) |
| `_summarise_ocr` | 345–370 | Coverage, exact-match rate, CER with bootstrap CIs, character accuracy, mean confidence |
| `evaluate_ocr` | 373–474 | Runs OCR on every labelled test plate × {`blur`, 10 methods, `sharp`}: 36 × 12 = 432 runs; writes `outputs/ocr_results.csv`, `outputs/ocr_summary.csv`, `outputs/tables/ocr_by_condition.csv` |
| `_ocr_by_condition` | 477–502 | Per-method × stratum summary table |

**Used by:** `pipeline.py::stage_ocr`, `visualization.py` (reads the OCR CSVs, does not import
`ocr.py`), `tests/test_ocr.py` (which injects a stub reader so no OCR package is needed).

### 5.12 `lp_enhance/visualization.py` — 964 lines

All figures, drawn with Matplotlib's non-interactive `Agg` backend into `outputs/figures/`.

| Function | Lines | Output / purpose |
| --- | --- | --- |
| Style block, `METHOD_COLORS`, `COMPARISON_METHODS`, `_save`, `_condition_name`, `_compact_params` | 36–102 | Shared palette, 12-tile example order, save helper, parameter text for tile titles |
| `plot_dataset_examples` | 108–159 | `fig01_dataset_examples.png` — RGB blurred/sharp pairs with statistics |
| `_gray_path`, `plot_intensity_analysis` | 165–263 | `fig02_intensity_analysis.png` — histograms, luminance proxy distribution and threshold, gradient energy |
| `plot_tuning_curves` | 269–311 | `fig03_tuning_curves.png` — validation SSIM of every candidate, ranked per method (reads `outputs/tuning_results.csv`) |
| `plot_overall_metrics` | 317–355 | `fig04_test_metrics_overall.png` — mean SSIM/PSNR/MSE bars with 95 % CIs |
| `plot_condition_metrics` | 358–400 | `fig05_test_metrics_by_condition.png` — low vs normal proxy strata |
| `plot_per_image_winners` | 403–437 | `fig06_per_image_winners.png` — per-image SSIM winner counts |
| `select_showcase_examples`, `_gain_note`, `render_comparison_panel`, `render_all_examples` | 443–641 | Deterministically picks ≥ 10 test plates (success/typical/failure cases, 5 low + 5 normal), renders 12-tile panels `examples/comparison_01…10.png` with per-tile metrics, writes `examples_index.{csv,md}` |
| `choose_ssim_map_example`, `plot_ssim_maps` | 647–711 | `fig07_ssim_maps.png` — tiles and local SSIM maps for one median-gain low-light plate |
| `plot_ocr_summary` | 721–793 | `fig08_ocr_summary.png` — OCR coverage, exact match and CER per method/stratum |
| `_select_ocr_showcase`, `plot_ocr_showcase` | 796–902 | `fig09_ocr_showcase.png` — plate tiles with recognised text vs ground truth |
| `run_visualizations` | 908–960 | Orchestrator: loads manifest, tuned params, metrics CSVs and OCR CSVs; calls every plot function; returns the output paths |

**Used by:** `pipeline.py::stage_visualize`; also runnable directly
(`python -m lp_enhance.visualization`, guard at lines 963–964).

### 5.13 `lp_enhance/pipeline.py` — 214 lines

Orchestration and the **command-line interface**.

| Function | Lines | What it does |
| --- | --- | --- |
| `stage_prepare` | 35–54 | `load_manifest` → `prepare_grayscale`; prints written/skipped counts |
| `stage_tune` | 57–71 | Loads **only** the `tune` split, calls `run_tuning` |
| `stage_evaluate` | 74–80 | Calls `run_evaluation` on the frozen parameters |
| `stage_ocr` | 83–124 | Selects (if needed) or loads the OCR protocol, loads labels, keeps only the 36 labelled test records, calls `evaluate_ocr` |
| `stage_visualize` | 127–133 | Calls `run_visualizations` |
| `build_parser` | 139–168 | argparse definition: subcommands `prepare`, `tune`, `evaluate`, `ocr`, `visualize`, `all` and their flags (`--overwrite`, `--limit`, `--protocol`, `--no-select`, `--protocol-limit`, `--no-ocr`, `--skip-tune`, `--skip-ocr`) |
| `main` | 171–210 | Forces UTF-8 output, dispatches the subcommand, runs `all` as prepare → tune → evaluate → ocr (auto-skipped on `ImportError`) → visualize, prints total elapsed time |

Imports of the stage modules happen **inside** each `stage_*` function (lazy imports), which keeps
CLI start-up fast and avoids circular imports. `if __name__ == "__main__"` guard at lines 213–214.

---

## 6. `scripts/` — data and deliverable builders

All four scripts are standalone: they insert the project root into `sys.path` so they work when run
as `python scripts/<name>.py` from any directory.

### 6.1 `scripts/download_data.py` — 96 lines

Downloads and unpacks the public LPBlur archive (~112 MB zipped, ~1 GB extracted).

| Function | Lines | What it does |
| --- | --- | --- |
| `download(url, destination)` | 29–45 | Streams the Google Drive file from `config.DATASET_DRIVE_URL` in 1 MB chunks with a browser User-Agent and progress every 10 % |
| `extract(archive, target)` | 48–70 | Opens `LPBlur.zip`, keeps only members under `blur/` or `sharp/`, flattens the archive's top-level `LPBlur/` folder into `target/blur/*.jpg` and `target/sharp/*.jpg`, reports counts |
| `main()` | 73–92 | Flags `--out-dir` (default `data/LPBlur`), `--zip-path`, `--keep-zip`; skips download if a >100 MB zip already exists; deletes the zip unless kept; prints the next command |

Writes `data/LPBlur/{blur,sharp}/`; reads no project outputs. Uses only the standard library +
`lp_enhance.config` URLs.

### 6.2 `scripts/select_subset.py` — 97 lines

CLI front end for `lp_enhance/dataset.py`.

| Function | Lines | What it does |
| --- | --- | --- |
| `parse_args()` | 30–46 | `--full-dir` (required), `--out-dir`, `--manifest`, `--audit`, `--n` (600), `--seed` (42), `--low-light-threshold` (50), `--test-fraction` (0.30), `--skip-audit` |
| `main()` | 49–93 | Runs `audit_dataset` + `write_audit_json` (unless skipped), `build_manifest`, prints the split × illumination table, `materialize_subset`, `save_manifest`, and asserts the manifest round-trips through `load_manifest` |

Writes `data/data_audit.json`, `data/manifest.csv`, `data/subset/{blur,sharp}/`.

### 6.3 `scripts/build_report.py` — 2292 lines

Builds the final report **from the frozen outputs**, never from hard-coded numbers: every table and
figure is read from `configs/`, `data/` and `outputs/` at build time.

| Block | Lines | What it does |
| --- | --- | --- |
| Docstring, imports, paths, `CHROME_CANDIDATES`, colours | 1–51 | Locates Chrome (`CHROME_PATH`, Windows/macOS/Linux defaults), defines output paths `docs/Final_Report.{html,pdf}` |
| Formatting helpers (`esc`, `f`, `signed`, `pct`, `ci`, `html_table`, `figure`, `callout`) | 57–135 | Escape strings, format numbers/deltas/CI cells, build HTML tables and figure blocks |
| Page CSS and section registry (`SEC`), `marker`, `h1`, `h2` | 140–290 | Print stylesheet, invisible `@@PG:anchor@@` markers used to discover the page of each heading, heading helpers |
| `load_data()` | 307–330 | Reads all CSVs/JSON needed by the report (metrics, tables, tuning, OCR, audit, manifest, params) |
| `render_cover`, `render_toc`, `render_abstract` | 371–468 | Cover page (group placeholders live here), table of contents, abstract |
| `render_sec1` … `render_sec3` | 474–742 | Introduction / compliance; dataset; grayscale & degradation analysis |
| `_g`, `ptext`, `render_sec4`, `render_sec5` | 748–1177 | Methodology (methods, metrics, tuning, OCR protocol); results (tables, figures, OCR) |
| `render_sec6a`, `render_sec6b` | 1183–1671 | Discussion: Task 3 answers, method advantages/limitations, low light vs normal, full-reference vs readability, qualitative examples, SSIM maps |
| `render_sec7`, `render_sec8_10` | 1677–2064 | Limitations & future work; reproducibility, deliverables map, group table (placeholders), references |
| `render_html` | 2070–2093 | Assembles the full HTML document (with optional page numbers for the TOC) |
| `find_chrome`, `chrome_print` | 2099–2130 | Headless Chrome `--print-to-pdf` invocation |
| `locate_sections` | 2133–2151 | Finds `@@PG:anchor@@` markers in the pass-1 PDF with PyMuPDF and builds the PDF outline |
| `finalize_pdf` | 2154–2202 | Stamps page footers/numbers, sets PDF metadata and outline, saves the final PDF |
| `build`, `main` | 2205–2288 | Two-pass build (measure TOC page numbers → final render; optional third pass if pagination shifts), keeps or deletes `docs/Final_Report.html` (`--no-html`), CLI |

**Reads:** `outputs/metrics_*.csv`, `outputs/tables/*`, `outputs/ocr_*.csv`, `outputs/tuning_*.csv`,
`configs/tuned_params.json`, `data/manifest.csv`, `data/data_audit.json`, `outputs/figures/**`.
**Writes:** `docs/Final_Report.pdf` (+ `docs/Final_Report.html`).

### 6.4 `scripts/build_presentation.py` — 1841 lines

Builds the editable 25-slide 16:9 deck with `python-pptx` and exports the PDF with PowerPoint COM.

| Block | Lines | What it does |
| --- | --- | --- |
| Docstring, imports, paths, palette, fonts | 1–76 | Output paths `docs/Presentation.{pptx,pdf}`, slide size (13.333 × 7.5 in), RGB colours, Calibri + Microsoft YaHei for CJK |
| Data helpers (`load_data`, `signed`, `fmt`, `ci`) | 81–115 | Loads the frozen CSVs/JSON and formats numbers |
| Drawing helpers (`set_font`, `set_bullet`, `add_para`, `textbox`, `block`, `rect`, `card`, `callout`, `pill`, `kpi`, `picture`, `cell_border`, `add_table`, `new_slide`, `header`, `add_footers`, `make_cover_strip`, `make_gdusm_tiles`) | 121–479 | Reusable slide primitives; `make_gdusm_tiles` renders the two stage outputs of the frozen GD-USM configuration on `grab4728` with `gaussian_method` and `proposed_method` |
| 25 slide builders (`slide_title`, `slide_agenda`, `slide_problem`, `slide_audit`, `slide_subset`, `slide_grayscale`, `slide_pipeline`, `slide_methods`, `slide_proposed`, `slide_tuning`, `slide_metrics`, `slide_results_overall`, `slide_results_stratum`, `slide_paired`, `slide_winners`, `slide_examples_success`, `slide_examples_failure`, `slide_ssim_maps`, `slide_ocr_results`, `slide_ocr_showcase`, `slide_task3`, `slide_limitations`, `slide_conclusion`, `slide_reproducibility`, `slide_references`) | 485–1741 | One function per slide, in deck order |
| `export_pdf` | 1747–1769 | Runs a PowerShell COM script that opens the PPTX in PowerPoint and saves it as PDF (`SaveAs(..., 32)`) |
| `build` | 1772–1827 | Creates the presentation, calls the 25 slide builders in order, adds footers/page numbers, sets document properties, saves the PPTX (temp tile images removed unless `--keep-temp`), then exports the PDF unless `--no-pdf` |
| `main` | 1830–1836 | CLI (`--no-pdf`, `--keep-temp`) |

**Reads:** same frozen inputs as the report plus figure PNGs. **Writes:**
`docs/Presentation.pptx` and `docs/Presentation.pdf`.

---

## 7. `tests/` — automated test suite

Run with `python -m pytest -q` → **82 passed** in ≈ 1.5 s. Tests are pure CPU unit/integration tests
on synthetic images or tiny temporary files; they do **not** need Tkinter, RapidOCR, Chrome or
PowerPoint.

| File | Lines | Tests | What is covered |
| --- | --- | --- | --- |
| `tests/conftest.py` | 56 | fixtures | `rng` (`default_rng(1234)`); `plate_pair` — deterministic 96×224 sharp/blurred grayscale pair built from rectangles, text and a 9-px box blur; `synthetic_records` — six test records (`low`/`normal`) |
| `tests/test_methods.py` | 186 | 33 | Parametrised contract for all 10 methods (dtype/shape/determinism/float input/no mutation); colour rejection; gamma direction & identity; HE/CLAHE validation; USM identity at `amount=0`; Gaussian variance reduction; median odd-kernel validation; MSR global statistics; `motion_psf` properties; Wiener equals an independent NumPy FFT reference (max diff ≤ 1); Wiener delta identity/validation; proposed = Gaussian→USM exactly; `apply_method` unknown method/parameter and `blur` copy |
| `tests/test_metrics.py` | 129 | 12 | BT.601 weights and known RGB→gray values; blur/sharp identical transform; identity metrics (MSE 0, PSNR ∞, SSIM 1); known MSE/PSNR pair; SSIM symmetry/bounds/constants; SSIM map shape and mean; `ReferenceStats` equals direct functions; shape mismatch; `image_statistics`; `mean_ci`/`bootstrap_ci` |
| `tests/test_dataset.py` | 166 | 7 | Minimal synthetic LPBlur archive (RGB JPEGs); pair discovery with unpaired files; audit counts/resolution/luminance; balanced deterministic disjoint subset; `build_manifest` validation; manifest round-trip + materialisation; project `data/manifest.csv` split sizes; OCR ground truth ids match the manifest |
| `tests/test_tuning.py` | 181 | 9 | Search grids cover every method/parameter; every grid config runs on a small image; ranking key/tie-breaks; deterministic sorted sampling; top-k distinct configs; cached scoring equals direct scoring; full protocol on tiny grids; direct single + hybrid tuning; `load_tuned_params` round-trip; frozen config is complete and validation-only |
| `tests/test_evaluation.py` | 213 | 9 | `evaluate_records` row counts/metric consistency; parameter override changes output; aggregation/ranks; paired improvements & pairwise; per-image winners; Markdown formatting; `write_tables` file creation; `_ensure_frozen_protocol` leakage guard; project `tuned_params.json` metadata and parameter completeness |
| `tests/test_ocr.py` | 173 | 12 | Text normalisation; plausible-plate check; Levenshtein/CER; detection merging (ordering, dedupe, disjoint/empty); `OCRReading.as_dict`; label-free score; OCR summary frame (including all-empty); protocol load/save fallback; front-ends return 3-channel BGR; `evaluate_ocr` end-to-end with a stub reader and saved outputs |

---

## 8. `image/assignment.py` — earlier course exercise

**117 lines · `image/` folder · course material, not imported anywhere in the pipeline.**

A self-contained earlier exercise on frequency-domain band filters, written with Arabic comments. It
runs top-level code at import (opens `image/Screenshot (19).png`, raises `FileNotFoundError` if that
image is missing, filters it and shows/stores a Matplotlib figure), so it is **not** meant to be
imported. It is kept as course material alongside the brief.

| Function | Lines | What it does |
| --- | --- | --- |
| `apply_band_filter(img, D0, W, filter_type)` | 8–43 | `fft2` → `fftshift`, builds a radial ring mask `D0 − W/2 ≤ r ≤ D0 + W/2`; `"reject"` removes the ring, `"pass"` keeps it; inverse FFT returns `(image, mask, shifted_spectrum)` |
| `band_reject(img, D0=30, W=15)` | 46–48 | Calls `apply_band_filter(..., "reject")` |
| `band_pass(img, D0=30, W=15)` | 51–53 | Calls `apply_band_filter(..., "pass")` |
| Top-level script | 56–117 | Reads the image in grayscale, runs both filters, plots six panels (original, log spectrum, reject mask/result, pass mask/result) and saves `image/assignment_result.png` |

---

## 9. End-to-end execution flows

| Stage / command | Files involved (in call order) | Reads | Writes |
| --- | --- | --- | --- |
| **Audit + subset** — `scripts/select_subset.py --full-dir data/LPBlur` | `select_subset.py` → `config.py`, `dataset.py` (`audit_dataset`, `build_manifest`, `materialize_subset`, `save_manifest`), `grayscale.py`, `metrics.py` (`image_statistics`) | `data/LPBlur/{blur,sharp}/*.jpg` | `data/data_audit.json`, `data/manifest.csv`, `data/subset/{blur,sharp}/` |
| **`prepare`** | `__main__.py` → `pipeline.stage_prepare` → `dataset.load_manifest`, `preprocessing.prepare_grayscale`, `grayscale.rgb_to_gray/save_gray` | `data/manifest.csv`, `data/subset/**/*.jpg` | `data/processed/gray/{blur,sharp}/*.png` |
| **`tune`** | `pipeline.stage_tune` → `dataset.load_manifest`, `preprocessing.load_split("tune")`, `tuning.run_tuning` → `methods.apply_method`, `metrics.ReferenceStats` | tune split (420 pairs), `data/processed/gray/` | `configs/tuned_params.json`, `outputs/tuning_results.csv`, `outputs/tuning_summary.csv` |
| **`evaluate`** | `pipeline.stage_evaluate` → `evaluation.run_evaluation` → `dataset`, `preprocessing.load_split("test")`, `tuning.load_tuned_params`, `methods.apply_method`, `metrics.ReferenceStats/bootstrap_ci/mean_ci` | test split (180 pairs), `configs/tuned_params.json` | `outputs/metrics_per_image.csv`, `metrics_summary.csv`, `metrics_by_condition.csv`, `outputs/tables/*` |
| **`ocr`** | `pipeline.stage_ocr` → `ocr.select_ocr_protocol` (validation sharp refs, if no frozen protocol), `ocr.load_ground_truth`, `ocr.evaluate_ocr` → `OCRReader` (RapidOCR), `methods.apply_method`, `metrics.bootstrap_ci` | 24 validation sharp refs (selection), 36 labelled test pairs, `data/ocr_ground_truth.csv`, `configs/ocr_protocol.json` | `configs/ocr_protocol.json`, `outputs/ocr_results.csv`, `outputs/ocr_summary.csv`, `outputs/tables/ocr_by_condition.csv` |
| **`visualize`** | `pipeline.stage_visualize` → `visualization.run_visualizations` → `dataset.load_manifest`, `tuning.load_tuned_params`, `preprocessing.load_split("test")`, `methods.apply_method`, `metrics.ReferenceStats` | metrics CSVs, tuning CSVs, OCR CSVs, manifest, test images, tuned params | `outputs/figures/fig01…fig09.png`, `outputs/figures/examples/comparison_01…10.png`, `examples_index.{csv,md}` |
| **`all`** | `pipeline.main` → the five stages above in order (`--skip-tune`, `--skip-ocr` optional) | all of the above | all of the above |
| **GUI** — `python runner.py` | `runner.py` → `lp_enhance.config`, `grayscale.read_rgb/rgb_to_gray`, `methods.apply_method`, `metrics.*` | user-chosen image (+ optional sharp reference), `configs/tuned_params.json` | user-chosen output image only |
| **Report** — `python scripts/build_report.py` | `build_report.py` → pandas + PyMuPDF + Chrome; `config` paths are not imported, outputs are read by path | `outputs/**`, `configs/**`, `data/manifest.csv`, `data/data_audit.json`, figures | `docs/Final_Report.pdf`, `docs/Final_Report.html` |
| **Deck** — `python scripts/build_presentation.py` | `build_presentation.py` → `python-pptx`, Pillow, `lp_enhance.methods` (`gaussian_method`, `proposed_method`), PowerPoint COM | same frozen inputs + figures + `data/subset/` images for cover/tiles | `docs/Presentation.pptx`, `docs/Presentation.pdf` |
| **Download** — `python scripts/download_data.py` | `download_data.py` → `config.DATASET_DRIVE_URL` | Google Drive | `data/LPBlur/{blur,sharp}/*.jpg` |
| **Tests** — `python -m pytest -q` | `tests/conftest.py` + six `tests/test_*.py` → `lp_enhance` package | synthetic data, tiny temp files, a few project config files (`manifest.csv`, `tuned_params.json`, `ocr_ground_truth.csv`) | temporary directories only |

---

## 10. Non-code files (quick orientation)

| Path | What it is |
| --- | --- |
| `configs/tuned_params.json` | Frozen validation-selected parameters, validation scores, protocol metadata (`test_split_used_for_tuning: false`) — read by `evaluation.py`, `visualization.py`, `runner.py` |
| `configs/ocr_protocol.json` | Frozen OCR front-end choice (`clahe8`) and selection scores |
| `data/manifest.csv` | 600 pairs with `split`, `illumination`, image statistics |
| `data/data_audit.json` | Full-archive audit (10,408 pairs, 350×150 RGB, luminance percentiles, proxy counts) |
| `data/ocr_ground_truth.csv` | 36 hand-transcribed held-out plate strings (`id`, `label`, `illumination`) with `#` metadata comments |
| `data/subset/{blur,sharp}/` | The 600 original RGB JPEG pairs used by the project |
| `data/processed/gray/{blur,sharp}/` | Cached BT.601 grayscale PNGs (`grabXXXX.png`) |
| `data/README.md` | Data-folder provenance and layout documentation |
| `outputs/metrics_per_image.csv`, `metrics_summary.csv`, `metrics_by_condition.csv` | Per-image and aggregated test metrics |
| `outputs/tuning_results.csv`, `tuning_summary.csv`, `tuning_log.txt` | Tuning candidates, winners and log |
| `outputs/ocr_results.csv`, `ocr_summary.csv`, `ocr_log.txt` | OCR per-run results, summary and log |
| `outputs/tables/*.{md,csv}` | Paper-ready result tables |
| `outputs/figures/fig01…fig09.png`, `outputs/figures/examples/*` | Figures and the ten comparison panels |
| `docs/Final_Report.pdf` / `.html` | Final report and its HTML source (built) |
| `docs/Presentation.pptx` / `.pdf` | Editable deck and its PDF export (built) |
| `requirements.txt`, `requirements-ocr.txt`, `requirements-dev.txt` | Core / core+OCR / everything (tests, deck, report) |
| `README.md`, `how_to_run.md`, `functions.md`, `files.md` | Main documentation, run guide, method reference, this file reference |
| `image student project 27.pdf` | Assignment brief (read-only course material) |

---

## 11. Maintenance map

| If you want to change… | Edit these files |
| --- | --- |
| An enhancement algorithm or its parameters | `lp_enhance/methods.py`; add/adjust the grid in `lp_enhance/tuning.py`; UI controls in `runner.py::PARAM_SPECS`; docs in `functions.md`; tests in `tests/test_methods.py` |
| What is logged, aggregated or written as a table | `lp_enhance/evaluation.py` (`evaluate_records`, `summarise_*`, `write_tables`) |
| The grayscale transform | `lp_enhance/grayscale.py` (`rgb_to_gray` / `LUMA_WEIGHTS`) — then re-run `prepare --overwrite` and the pipeline |
| Dataset constants (seed, threshold, subset size, split) | `lp_enhance/config.py`; then `scripts/select_subset.py`, `prepare`, `tune`, `evaluate`, `visualize` |
| Figure layout or example selection | `lp_enhance/visualization.py` |
| OCR protocol, normalisation or summary | `lp_enhance/ocr.py` |
| CLI commands/flags | `lp_enhance/pipeline.py` (`build_parser`, `main`) |
| Report text/layout | `scripts/build_report.py` (then run it) |
| Slide content/design | `scripts/build_presentation.py` (then run it) |
| GUI behaviour or parameter limits | `runner.py` (`PARAM_SPECS`, `METHOD_INFO`, `RunnerApp`) |
| Group names/IDs (submission!) | Placeholders live in `README.md` §13, `scripts/build_report.py` (cover and §10 table), and `scripts/build_presentation.py` (title and closing slides); rebuild both documents afterwards |
| Tests | `tests/` — run `python -m pytest -q` after every change |

**Dependency summary:** the core pipeline needs only `numpy`, `opencv-python`, `pillow`,
`matplotlib`, `pandas`; the OCR stage adds `rapidocr-onnxruntime`; the report/deck add `pymupdf` and
`python-pptx`; the GUI needs Tkinter (standard library). `ruff` is optional.
