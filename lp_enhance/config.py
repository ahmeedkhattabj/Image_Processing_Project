"""Project-wide paths and constants."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
DATA_DIR = ROOT / "data"
SUBSET_DIR = DATA_DIR / "subset"
SUBSET_BLUR_DIR = SUBSET_DIR / "blur"
SUBSET_SHARP_DIR = SUBSET_DIR / "sharp"
MANIFEST_PATH = DATA_DIR / "manifest.csv"
AUDIT_PATH = DATA_DIR / "data_audit.json"
GRAY_DIR = DATA_DIR / "processed" / "gray"
GRAY_BLUR_DIR = GRAY_DIR / "blur"
GRAY_SHARP_DIR = GRAY_DIR / "sharp"
OCR_LABELS_PATH = DATA_DIR / "ocr_ground_truth.csv"

# ---------------------------------------------------------------------------
# Outputs / configuration
# ---------------------------------------------------------------------------
CONFIGS_DIR = ROOT / "configs"
TUNED_PARAMS_PATH = CONFIGS_DIR / "tuned_params.json"
OCR_PROTOCOL_PATH = CONFIGS_DIR / "ocr_protocol.json"

OUTPUT_DIR = ROOT / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
TABLES_DIR = OUTPUT_DIR / "tables"
EXAMPLES_DIR = FIGURES_DIR / "examples"
TUNING_RESULTS_PATH = OUTPUT_DIR / "tuning_results.csv"
TUNING_SUMMARY_PATH = OUTPUT_DIR / "tuning_summary.csv"
METRICS_IMAGE_PATH = OUTPUT_DIR / "metrics_per_image.csv"
METRICS_SUMMARY_PATH = OUTPUT_DIR / "metrics_summary.csv"
METRICS_CONDITION_PATH = OUTPUT_DIR / "metrics_by_condition.csv"
OCR_RESULTS_PATH = OUTPUT_DIR / "ocr_results.csv"
OCR_SUMMARY_PATH = OUTPUT_DIR / "ocr_summary.csv"

DOCS_DIR = ROOT / "docs"

# ---------------------------------------------------------------------------
# Experimental design constants
# ---------------------------------------------------------------------------
SEED = 42
N_SELECTED = 600
LOW_LIGHT_THRESHOLD = 50.0  # mean blurred-image luminance (0-255)
TEST_FRACTION = 0.30
N_EXAMPLES = 10
OCR_IMAGE_SIZE = (350, 150)  # native size of the released LPBlur crops

# Dataset provenance (used in README/report and by the download script).
DATASET_REPO_URL = "https://github.com/haoyGONG/LPDGAN"
DATASET_PAPER_URL = "https://arxiv.org/abs/2404.13677"
DATASET_DRIVE_ID = "1ygdpsYdFVUbDoBtcTpb-D0ag9g-ONi0S"
DATASET_DRIVE_URL = (
    f"https://drive.usercontent.google.com/download?id={DATASET_DRIVE_ID}"
    "&export=download&confirm=t"
)
