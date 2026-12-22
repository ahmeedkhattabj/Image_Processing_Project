# How to Run This Project

A short, practical guide to running **Grayscale License Plate Image Enhancement for Improved
Character Recognition** from the delivered repository. For the full methodology, results and
discussion see [`README.md`](README.md) and [`docs/Final_Report.pdf`](docs/Final_Report.pdf); for the
code of every enhancement method see [`functions.md`](functions.md).

---

## 1. What you need

| Item | Requirement |
| --- | --- |
| OS | Windows 10/11 (commands below use PowerShell); Linux/macOS work with the equivalent activation command |
| Python | 3.10 or newer (tested on **3.14.7**) |
| Hardware | CPU only; no GPU required (tested on Intel Core i5-10500H, 8 GB RAM) |
| Package manager | `pip` (comes with Python) |
| Optional, for PDF exports | Google Chrome (report) and Microsoft PowerPoint (deck PDF) |
| Optional, for the GUI runner | Tkinter, bundled with the python.org Windows installer (on Linux install `python3-tk`) |

All data caches, frozen configurations and result files ship with the project. The full LPBlur
archive is **not** required to reproduce the reported numbers.

---

## 2. Set up the environment (one time)

Run from the project root (`Image_Project`):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
```

Linux / macOS activation:

```bash
source .venv/bin/activate
```

| Requirements file | Installs | Use when |
| --- | --- | --- |
| `requirements.txt` | numpy, OpenCV, Pillow, matplotlib, pandas | Re-running the core pipeline and figures |
| `requirements-ocr.txt` | core + RapidOCR + onnxruntime | You want the OCR readability probe |
| `requirements-dev.txt` | everything above + pytest, python-pptx, PyMuPDF | Full reproduction, tests, report and deck (recommended) |

If you prefer not to activate the environment, replace `python` below with
`.\.venv\Scripts\python.exe` (Windows) or `.venv/bin/python` (Linux/macOS).

---

## 3. Quick start (about 1 minute)

Regenerate the core results from the **frozen** configuration — no tuning, no OCR:

```powershell
python -m lp_enhance all --skip-tune --skip-ocr
```

What it does:

1. `prepare` — checks/creates the BT.601 grayscale PNG caches (skips existing files).
2. `evaluate` — applies the frozen parameters to the 180 held-out test pairs, recomputes MSE, PSNR,
   MAE and SSIM, confidence intervals, paired tests and summary tables (≈ 16 s).
3. `visualize --no-ocr` — regenerates the main figures and the ten comparison panels (≈ 21 s).

Outputs refreshed: `outputs/metrics_per_image.csv`, `outputs/metrics_summary.csv`,
`outputs/metrics_by_condition.csv`, `outputs/tables/*`, `outputs/figures/fig01…fig07` and
`outputs/figures/examples/comparison_01…10.png` plus `examples_index.{csv,md}`.

---

## 4. Run the complete pipeline (about 7 minutes)

Include the OCR readability probe (requires `requirements-ocr.txt` / `requirements-dev.txt`):

```powershell
python -m lp_enhance all --skip-tune
```

| Stage | Approx. time | Notes |
| --- | --- | --- |
| `prepare` | < 1 s | cached grayscale PNGs are skipped |
| `evaluate` | 15.6 s | 180 test images × 11 variants |
| `ocr` | 366.9 s | 36 plates × 12 variants = 432 RapidOCR calls on CPU |
| `visualize` | 20.5 s | all 9 figures + 10 comparison panels |

If RapidOCR is not installed, the `ocr` stage is skipped automatically; use `--skip-ocr` to skip it
explicitly on a core-only install.

---

## 5. Full reproduction from scratch (about 16–17 minutes)

Retune every method on the validation split, freeze the winners and re-evaluate:

```powershell
python -m lp_enhance all
```

This runs `prepare → tune → evaluate → ocr → visualize`.

> **Note:** tuning overwrites `configs/tuned_params.json`, `outputs/tuning_results.csv`,
> `outputs/tuning_summary.csv` and the tuning figures. The delivered files already contain the
> tuned configuration used in the report. If you only want to verify the reported results, use
> the quick start or the skip-tune command above.
>
> `python -m lp_enhance tune --limit 20` runs a fast debug tuning pass on a 20-image validation
> subsample; do not use it for submission results.

---

## 6. Run stages individually

```powershell
python -m lp_enhance prepare      # grayscale caches (add --overwrite to re-convert)
python -m lp_enhance tune         # validation-only grid search, 361 candidates (≈ 9.6 min)
python -m lp_enhance evaluate     # metrics on the frozen config (≈ 16 s)
python -m lp_enhance ocr          # OCR probe (≈ 6 min)
python -m lp_enhance visualize    # regenerate all figures (add --no-ocr to skip OCR figures)
```

OCR front-end options (the frozen choice `clahe8` is used by default):

```powershell
python -m lp_enhance ocr --protocol clahe8    # override the fixed front-end
python -m lp_enhance ocr --no-select         # use the frozen protocol without re-selecting
```

Useful flags:

| Flag | Effect |
| --- | --- |
| `python -m lp_enhance --help` | List all stages |
| `python -m lp_enhance <stage> --help` | Options for one stage |
| `all --skip-tune` | Reuse the frozen parameters instead of retuning |
| `all --skip-ocr` | Skip OCR (pair with `--skip-tune` for the fastest run) |
| `visualize --no-ocr` | Regenerate figures without needing OCR outputs |

---

## 7. Interactive GUI runner (`runner.py`)

A standalone Tkinter front end for trying the enhancement methods on any photo. It does **not**
modify any pipeline outputs or configurations.

```powershell
python runner.py
```

| Control | What it does |
| --- | --- |
| **Open image…** (`Ctrl+O`) | Load any PNG / JPEG / BMP / TIFF / WebP photo; colour images are converted with the project's BT.601 grayscale transform |
| **Set sharp reference…** (`Ctrl+R`) | Attach a same-size sharp reference to compute SSIM, PSNR, MSE and MAE for the original vs the result. Opening a blurred LPBlur image from `data/subset/blur/` attaches its partner in `data/subset/sharp/` automatically |
| **Method picker** | Choose *No operation*, the proposed GD-USM hybrid, or any of the nine classical methods |
| **Sliders + entries** | Adjust every parameter live (with **Live preview** ticked); untick it to apply only on **Apply (F5)** |
| **Use tuned values / Library defaults** | Reset the parameters to the frozen project values (`configs/tuned_params.json`) or to the package defaults in `lp_enhance.methods.DEFAULT_PARAMS` |
| **Preview tabs** | *Side by side*, *Original*, *Result* and *Inspect map* (local SSIM map against the sharp reference, or an amplified `|result − original|` difference map when no reference is loaded) |
| **Save result…** (`Ctrl+S`) | Save the enhanced 8-bit grayscale result as PNG, JPEG, TIFF or BMP |

The window opens with the proposed hybrid and its tuned parameters. For example, loading
`data/subset/blur/grab3407.jpg` auto-attaches its sharp reference and reports SSIM 0.8804 → 0.9007
(+0.0203) and PSNR 29.18 → 29.96 dB. The GUI is a thin front end over
`lp_enhance.methods.apply_method` and `lp_enhance.metrics`.

---

## 8. Rebuild the report and presentation

```powershell
python scripts/build_report.py
python scripts/build_presentation.py
```

| Command | Output | Requirements | Approx. time |
| --- | --- | --- | --- |
| `python scripts/build_report.py` | `docs/Final_Report.html` + `docs/Final_Report.pdf` (44 pages) | Chrome installed | ≈ 20 s |
| `python scripts/build_report.py --no-html` | same PDF, removes the intermediate HTML | Chrome installed | ≈ 20 s |
| `python scripts/build_presentation.py` | `docs/Presentation.pptx` (25 slides) + `docs/Presentation.pdf` | python-pptx; PowerPoint for the PDF step | ≈ 13 s |
| `python scripts/build_presentation.py --no-pdf` | `docs/Presentation.pptx` only | python-pptx | a few seconds |

Notes:

- The report builder looks for Chrome automatically (`CHROME_PATH` environment variable, then the
  default Windows install locations). If Chrome lives elsewhere, set `CHROME_PATH` to its full path
  or edit `CHROME_CANDIDATES` in `scripts/build_report.py`.
- The deck's PDF export uses Windows PowerShell COM automation with Microsoft PowerPoint. On a
  machine without PowerPoint, use `--no-pdf` and export the PDF manually from PowerPoint
  (`File → Export → PDF`).
- Both builders read the frozen CSVs/JSON in `configs/` and `outputs/`; regenerate the pipeline
  first if you changed any numbers, otherwise the documents will describe the old results.

---

## 9. Run the tests

```powershell
python -m pytest -q
```

Expected result: **82 passed** (≈ 1.5 s). The suite covers the enhancement methods, metrics and
statistics, validation-only tuning, test evaluation, OCR helpers, and dataset/subset configuration.

Optional static check used during development:

```powershell
ruff check lp_enhance scripts tests --select F,E9
```

(`ruff` is a development-only tool and is not required to run the project.)

---

## 10. Optional: re-download the full LPBlur archive

Only needed if you want to redo the audit and rebuild the 600-pair subset from source:

```powershell
python scripts/download_data.py                      # downloads and extracts LPBlur.zip (≈ 112 MB zipped / ≈ 1 GB extracted) into data/LPBlur/
python scripts/select_subset.py --full-dir data/LPBlur   # audits the archive and rebuilds the subset, manifest and split
python -m lp_enhance prepare
```

`scripts/download_data.py` also accepts `--out-dir` and `--keep-zip`. Re-running
`select_subset.py` regenerates `data/subset/`, `data/manifest.csv` and `data/data_audit.json`
deterministically (seed 42).

---

## 11. Expected project state after a successful run

| Path | Content |
| --- | --- |
| `outputs/metrics_per_image.csv` | 1,980 rows (180 test plates × 11 variants) |
| `outputs/metrics_summary.csv` | Mean, std and 95 % CI per method |
| `outputs/metrics_by_condition.csv` | Low-light proxy vs normal-light proxy strata |
| `outputs/tables/*.csv` / `*.md` | Main, per-stratum, paired, pairwise, winners and OCR tables |
| `outputs/ocr_results.csv` | 432 rows (36 plates × 12 variants) |
| `outputs/figures/fig01…fig09.png` | Overview figures |
| `outputs/figures/examples/comparison_01…10.png` | Ten visual comparison panels |
| `configs/tuned_params.json` | Frozen hyperparameters + validation provenance |
| `configs/ocr_protocol.json` | Frozen OCR front-end (`clahe8`) + selection scores |
| `docs/Final_Report.pdf`, `docs/Presentation.pdf` | Final report (44 pages) and deck (25 slides) |

---

## 12. Before you submit

Group member names and IDs are placeholders. Replace them in all three sources and rebuild:

1. `README.md` — §13 table (`[Member N — full name]`, `[ID]`; lines ~1417–1422)
2. `scripts/build_report.py` — cover (line ~393) and §10 table (lines ~1888–1893)
3. `scripts/build_presentation.py` — title slide (line ~518) and closing slide (line ~1735)

Then run:

```powershell
python scripts/build_report.py
python scripts/build_presentation.py
```

---

## 13. Troubleshooting

| Symptom | Fix |
| --- | --- |
| `Activate.ps1 cannot be loaded because running scripts is disabled` | Run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` for the current session, or call `.\.venv\Scripts\python.exe` directly instead of activating |
| `python` is not recognized | Use `py -3` or the full path to your Python 3.10+ executable when creating the venv |
| `ModuleNotFoundError: cv2 / rapidocr / pptx` | Install the matching requirements file into the active environment |
| OCR stage reports package missing | Install `requirements-ocr.txt` (or skip OCR with `--skip-ocr`); the rest of the pipeline works without it |
| Figures lack OCR panels | Run `python -m lp_enhance ocr` then `python -m lp_enhance visualize` (without `--no-ocr`) |
| Report build fails finding Chrome | Install Chrome or set the `CHROME_PATH` environment variable to `chrome.exe` (see `CHROME_CANDIDATES` in `scripts/build_report.py`) |
| Deck PDF export fails | Ensure PowerPoint is installed, or build with `--no-pdf` and export the PDF manually |
| Tuning takes very long | It is CPU-bound (≈ 10 min; the 160-point Wiener grid dominates). Use `--skip-tune` to reuse the frozen parameters |
| Validation/test mismatch | Do not edit `configs/tuned_params.json` by hand; re-run `python -m lp_enhance evaluate` after any deliberate retune |
| Non-ASCII characters look wrong in the console | Run with UTF-8: `$env:PYTHONUTF8=1` before the command |
| `python runner.py` fails with `No module named tkinter` | Install Tk: on Windows re-run the python.org installer and enable "tcl/tk and IDLE"; on Linux install `python3-tk` |
| `runner.py` says it "needs a graphical display" | Launch it from a desktop session, not a headless terminal/SSH session without a display |
