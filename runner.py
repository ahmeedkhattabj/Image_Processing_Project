#!/usr/bin/env python3
"""Interactive GUI runner for the grayscale license-plate enhancement methods.

Run from the project root (or anywhere)::

    python runner.py

What it does
------------
* Opens any common image (PNG, JPEG, BMP, TIFF, WebP) and converts it to
  grayscale with the project's BT.601 transform (``lp_enhance.grayscale``).
* Lets you pick any of the ten project methods (plus "No operation"), adjust
  every hyperparameter with sliders / exact entries, and preview the result
  live.  The parameter values start from the frozen validation-tuned config
  (``configs/tuned_params.json``); "Library defaults" restores the package
  defaults and "Use tuned values" restores the project configuration.
* Shows Original / Result side by side, single views and an inspect map
  (local SSIM map when a sharp reference is loaded, otherwise an amplified
  absolute-difference map).
* If a paired sharp reference is available, reports SSIM, PSNR, MSE and MAE
  for the original and the enhanced image plus the change.  Opening a blurred
  LPBlur image from ``data/subset/blur`` automatically attaches the matching
  sharp image from ``data/subset/sharp``.
* Saves the enhanced grayscale image as PNG / JPEG / BMP / TIFF.

The GUI is a thin front end over :func:`lp_enhance.methods.apply_method` and
:mod:`lp_enhance.metrics`; it does not change any pipeline outputs.

Keyboard shortcuts
------------------
Ctrl+O  open image          Ctrl+R  set sharp reference
Ctrl+S  save result         F5      apply current method
"""
from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import tkinter as tk
from PIL import Image, ImageTk
from tkinter import filedialog, messagebox, ttk

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lp_enhance.config import TUNED_PARAMS_PATH  # noqa: E402
from lp_enhance.grayscale import read_rgb, rgb_to_gray  # noqa: E402
from lp_enhance.methods import (  # noqa: E402
    DEFAULT_PARAMS,
    METHOD_LABELS,
    apply_method,
)
from lp_enhance.metrics import mae, mse, psnr, ssim, ssim_map  # noqa: E402

# --------------------------------------------------------------------------- #
# Palette and fonts
# --------------------------------------------------------------------------- #
NAVY = "#12355b"
NAVY_D = "#0c2238"
TEAL = "#0e7c86"
TEAL_ACTIVE = "#0b6971"
TEAL_L = "#8fe0e6"
BG = "#eef2f6"
WHITE = "#ffffff"
INK = "#1d2b3a"
MUTED = "#5b6b7c"
SUBTLE = "#7b8a99"
LINE = "#cfd8e3"
GREEN = "#1b7f4b"
RED = "#b3261e"
ORANGE = "#c96b12"
CANVAS_BG = "#0e1b2c"
CANVAS_FRAME = "#3a5670"

FONT = ("Segoe UI", 10)
FONT_BOLD = ("Segoe UI Semibold", 10)
FONT_SMALL = ("Segoe UI", 9)
FONT_SMALL_BOLD = ("Segoe UI Semibold", 9)
FONT_TIP = ("Segoe UI", 8)
FONT_MONO = ("Consolas", 9)

# --------------------------------------------------------------------------- #
# Method metadata
# --------------------------------------------------------------------------- #
NO_OP = "__none__"
NO_OP_LABEL = "No operation (original)"

# Display order in the method picker (proposed hybrid first, then the classical
# families of the brief, then the extra baseline).
OPTION_ORDER = [
    NO_OP,
    "proposed",
    "clahe",
    "gamma",
    "unsharp",
    "wiener",
    "gaussian",
    "median",
    "msr",
    "clahe_unsharp",
    "hist_eq",
]


def option_label(key: str) -> str:
    return NO_OP_LABEL if key == NO_OP else METHOD_LABELS[key]


OPTION_LABELS = [option_label(k) for k in OPTION_ORDER]
LABEL_TO_KEY = {option_label(k): k for k in OPTION_ORDER}

METHOD_INFO: dict[str, str] = {
    NO_OP: "No operation — shows the original BT.601 grayscale input for comparison.",
    "proposed": (
        "Proposed GD-USM hybrid: Gaussian denoising (σ) followed by an unsharp mask "
        "(amount λ, sigma σ_usm, threshold). Best fidelity on the held-out test set."
    ),
    "clahe": (
        "Contrast-limited adaptive histogram equalisation on a square tile grid. "
        "Local contrast lift controlled by the clip limit and grid size."
    ),
    "gamma": (
        "Power-law intensity transform s = 255 · (r / 255)^γ. "
        "γ < 1 brightens dark regions; γ > 1 darkens them."
    ),
    "unsharp": (
        "Unsharp masking: out = I + λ · (I − G_σ * I). Sharpens edges; the threshold "
        "suppresses differences smaller than the given grey-level margin."
    ),
    "wiener": (
        "Wiener deconvolution with an analytic linear-motion PSF (length, angle) "
        "and noise-to-signal ratio K. Can recover edges but may ring or amplify noise."
    ),
    "gaussian": (
        "Isotropic Gaussian low-pass filter. Suppresses grain and blur halos; "
        "σ controls the smoothing radius. A strong baseline on LPBlur."
    ),
    "median": (
        "Non-linear median filter with an odd k × k kernel. Removes impulsive noise "
        "while keeping strong edges; larger kernels smooth more."
    ),
    "msr": (
        "Multi-scale Retinex (extension): illumination normalisation at three Gaussian "
        "scales, affinely rescaled to the input mean and standard deviation."
    ),
    "clahe_unsharp": (
        "Hybrid baseline: CLAHE local contrast followed by unsharp masking "
        "(clip limit, tile size, amount, sigma, threshold)."
    ),
    "hist_eq": (
        "Global histogram equalisation (OpenCV equalizeHist). Strong contrast remap; "
        "visually dramatic but destructive to tonal fidelity."
    ),
}

# --------------------------------------------------------------------------- #
# Parameter specifications
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ParamSpec:
    """Description of one adjustable method hyperparameter."""

    name: str
    label: str
    kind: str = "float"  # "float" | "int" | "choice"
    lo: float = 0.0
    hi: float = 1.0
    default: float = 0.0
    fmt: str = ".2f"
    choices: tuple[int, ...] = ()


PARAM_SPECS: dict[str, list[ParamSpec]] = {
    NO_OP: [],
    "hist_eq": [],
    "clahe": [
        ParamSpec("clip_limit", "Clip limit", lo=0.1, hi=10.0, default=2.0, fmt=".1f"),
        ParamSpec("tile_size", "Tile grid (N × N)", kind="int", lo=1, hi=32, default=8, fmt="d"),
    ],
    "gamma": [
        ParamSpec("gamma", "Gamma γ", lo=0.1, hi=5.0, default=1.0, fmt=".2f"),
    ],
    "unsharp": [
        ParamSpec("amount", "Amount λ", lo=0.0, hi=5.0, default=1.0, fmt=".2f"),
        ParamSpec("sigma", "Blur radius σ", lo=0.1, hi=10.0, default=1.5, fmt=".1f"),
        ParamSpec("threshold", "Threshold", lo=0.0, hi=50.0, default=0.0, fmt=".1f"),
    ],
    "wiener": [
        ParamSpec("length", "Motion length (px)", lo=0.0, hi=61.0, default=5.0, fmt=".1f"),
        ParamSpec("angle", "Motion angle (°)", lo=-90.0, hi=90.0, default=0.0, fmt=".1f"),
        ParamSpec("k", "Noise / signal ratio K", lo=0.001, hi=1.0, default=0.05, fmt=".3f"),
    ],
    "gaussian": [
        ParamSpec("sigma", "Sigma σ", lo=0.1, hi=10.0, default=0.8, fmt=".1f"),
    ],
    "median": [
        ParamSpec(
            "ksize",
            "Kernel size (odd)",
            kind="choice",
            lo=3,
            hi=15,
            default=3,
            fmt="d",
            choices=(3, 5, 7, 9, 11, 13, 15),
        ),
    ],
    "msr": [
        ParamSpec("sigma_small", "Small σ", lo=1.0, hi=100.0, default=15.0, fmt=".0f"),
        ParamSpec("sigma_mid", "Mid σ", lo=5.0, hi=200.0, default=60.0, fmt=".0f"),
        ParamSpec("sigma_large", "Large σ", lo=20.0, hi=400.0, default=180.0, fmt=".0f"),
        ParamSpec("std_scale", "Std scale", lo=0.2, hi=3.0, default=1.0, fmt=".2f"),
    ],
    "clahe_unsharp": [
        ParamSpec("clip_limit", "CLAHE clip limit", lo=0.1, hi=10.0, default=2.0, fmt=".1f"),
        ParamSpec("tile_size", "CLAHE tile grid (N × N)", kind="int", lo=1, hi=32, default=8, fmt="d"),
        ParamSpec("amount", "USM amount λ", lo=0.0, hi=5.0, default=1.0, fmt=".2f"),
        ParamSpec("sigma", "USM sigma σ", lo=0.1, hi=10.0, default=1.5, fmt=".1f"),
        ParamSpec("threshold", "USM threshold", lo=0.0, hi=50.0, default=0.0, fmt=".1f"),
    ],
    "proposed": [
        ParamSpec("sigma", "Denoise σ", lo=0.1, hi=10.0, default=2.0, fmt=".1f"),
        ParamSpec("amount", "USM amount λ", lo=0.0, hi=5.0, default=0.25, fmt=".2f"),
        ParamSpec("sigma_usm", "USM sigma σ_usm", lo=0.1, hi=10.0, default=2.0, fmt=".1f"),
        ParamSpec("threshold", "USM threshold", lo=0.0, hi=50.0, default=0.0, fmt=".1f"),
    ],
}

IMAGE_FILETYPES = [
    ("Image files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp"),
    ("PNG", "*.png"),
    ("JPEG", "*.jpg *.jpeg"),
    ("BMP", "*.bmp"),
    ("TIFF", "*.tif *.tiff"),
    ("WebP", "*.webp"),
    ("All files", "*.*"),
]

NO_REF_HINT = (
    "No sharp reference loaded. Use “Set sharp reference…” (Ctrl+R) to compute SSIM, PSNR, "
    "MSE and MAE against the paired sharp image. LPBlur pairs opened from data/subset/blur "
    "attach their sharp partner automatically."
)


# --------------------------------------------------------------------------- #
# Pure helpers (no Tk state; easy to test)
# --------------------------------------------------------------------------- #
def fmt_value(spec: ParamSpec, value: float) -> str:
    """Format a parameter value for display."""

    if spec.kind in ("int", "choice"):
        return str(int(round(float(value))))
    return format(float(value), spec.fmt)


def load_tuned_config() -> dict[str, dict[str, Any]]:
    """Read the frozen validation-tuned parameters, or return ``{}`` if absent."""

    try:
        payload = json.loads(TUNED_PARAMS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    methods = payload.get("methods")
    if not isinstance(methods, dict):
        return {}
    tuned: dict[str, dict[str, Any]] = {}
    for key in METHOD_LABELS:
        if key in ("blur", "sharp"):
            continue
        item = methods.get(key)
        if isinstance(item, dict) and isinstance(item.get("params"), dict):
            tuned[key] = {
                "params": dict(item["params"]),
                "val_ssim": item.get("val_ssim"),
                "val_psnr": item.get("val_psnr"),
            }
    return tuned


def find_lpblur_reference(path: Path) -> Path | None:
    """Return the sharp partner of a blurred LPBlur image, if it exists.

    Matches ``.../blur/<name>`` to ``.../sharp/<name>`` (the layout used by both
    the delivered ``data/subset`` and the full LPBlur archive).
    """

    if path.parent.name.lower() != "blur":
        return None
    candidate = path.parent.parent / "sharp" / path.name
    return candidate if candidate.is_file() else None


def format_psnr(value: float) -> str:
    return "∞" if math.isinf(value) else f"{value:.2f}"


def format_delta(kind: str, old: float, new: float, higher_better: bool) -> tuple[str, str | None]:
    """Return ``(text, tag)`` for a metric change; tag is 'better', 'worse' or None."""

    decimals = {"ssim": 4, "psnr": 2, "mse": 2, "mae": 2}[kind]
    if kind == "psnr":
        if math.isinf(old) and math.isinf(new):
            return "0.00", None
        if math.isinf(new):
            return "+∞", "better"
        if math.isinf(old):
            return "-∞", "worse"
    delta = float(new) - float(old)
    if abs(round(delta, decimals)) < 1e-12:
        return f"{0.0:.{decimals}f}", None
    text = f"{delta:+.{decimals}f}"
    better = delta > 0 if higher_better else delta < 0
    return text, ("better" if better else "worse")


# --------------------------------------------------------------------------- #
# Main application
# --------------------------------------------------------------------------- #
class RunnerApp:
    """Tkinter front end for the LPBlur enhancement methods."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.image_path: Path | None = None
        self.ref_path: Path | None = None
        self.ref_auto = False
        self.orig: np.ndarray | None = None
        self.reference: np.ndarray | None = None
        self.result: np.ndarray | None = None
        self._inspect_img: Image.Image | None = None
        self.inspect_caption = ""
        self.method_key = "proposed"
        self._param_specs: list[ParamSpec] = []
        self.param_vars: dict[str, tk.Variable] = {}
        self.tuned = load_tuned_config()
        self._apply_job: str | None = None
        self._redraw_job: str | None = None
        self._last_dir = self._default_dir()

        self.root.title("LPBlur Runner — Grayscale License Plate Enhancement")
        self.root.geometry("1340x860")
        self.root.minsize(1080, 740)
        self.root.configure(bg=BG)
        self._setup_style()
        self._build_ui()
        self._bind_shortcuts()
        self._on_method_changed()

    # ------------------------------------------------------------------ #
    # Setup
    # ------------------------------------------------------------------ #
    @staticmethod
    def _default_dir() -> Path:
        candidate = ROOT / "data" / "subset" / "blur"
        return candidate if candidate.is_dir() else ROOT

    def _setup_style(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(".", font=FONT)
        style.configure("TFrame", background=BG)
        style.configure("Card.TFrame", background=WHITE)
        style.configure("Bar.TFrame", background=NAVY)
        style.configure("Status.TFrame", background=NAVY_D)
        style.configure("TLabel", background=BG, foreground=INK, font=FONT)
        style.configure("Kicker.TLabel", background=WHITE, foreground=TEAL, font=FONT_SMALL_BOLD)
        style.configure("Card.TLabel", background=WHITE, foreground=INK, font=FONT)
        style.configure("CardMuted.TLabel", background=WHITE, foreground=MUTED, font=FONT_SMALL)
        style.configure("CardAccent.TLabel", background=WHITE, foreground=TEAL, font=FONT_SMALL_BOLD)
        style.configure("CardTip.TLabel", background=WHITE, foreground=SUBTLE, font=FONT_TIP)
        style.configure("BarTitle.TLabel", background=NAVY, foreground=WHITE, font=("Segoe UI Semibold", 11))
        style.configure("Status.TLabel", background=NAVY_D, foreground="#cfe2ee", font=FONT_SMALL)

        style.configure(
            "Accent.TButton",
            background=TEAL,
            foreground=WHITE,
            font=FONT_BOLD,
            padding=(13, 6),
            borderwidth=0,
            focuscolor=TEAL,
        )
        style.map(
            "Accent.TButton",
            background=[("disabled", "#8fb0bf"), ("pressed", "#09585f"), ("active", TEAL_ACTIVE)],
            foreground=[("disabled", "#eef4f7")],
        )
        style.configure(
            "TButton",
            background="#e3ebf2",
            foreground=INK,
            font=FONT_SMALL,
            padding=(9, 5),
            borderwidth=0,
            focuscolor="#e3ebf2",
        )
        style.map("TButton", background=[("active", "#d3e0ea"), ("pressed", "#c5d5e2")])
        style.configure(
            "Bar.TButton",
            background="#1d4a75",
            foreground=WHITE,
            font=FONT_SMALL,
            padding=(10, 6),
            borderwidth=0,
            focuscolor="#1d4a75",
        )
        style.map(
            "Bar.TButton",
            background=[("active", "#2a5d8c")],
            foreground=[("disabled", "#7e9ab4")],
        )
        style.configure("Card.TCheckbutton", background=WHITE, foreground=INK, font=FONT_SMALL)
        style.map("Card.TCheckbutton", background=[("active", WHITE)])
        style.configure("Card.Horizontal.TScale", background=WHITE, troughcolor="#dbe5ee")
        style.configure(
            "TCombobox",
            fieldbackground=WHITE,
            background="#e3ebf2",
            foreground=INK,
            arrowcolor=NAVY,
            padding=4,
            borderwidth=1,
        )
        style.map(
            "TCombobox",
            fieldbackground=[("readonly", WHITE), ("disabled", "#eef2f6")],
            selectbackground=[("readonly", WHITE)],
            selectforeground=[("readonly", INK)],
            background=[("active", "#d3e0ea"), ("readonly", "#e3ebf2")],
            arrowcolor=[("active", TEAL)],
        )
        style.configure("TEntry", padding=3)
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure(
            "TNotebook.Tab",
            padding=(14, 7),
            font=FONT_SMALL_BOLD,
            background="#dbe5ee",
            foreground=INK,
        )
        style.map(
            "TNotebook.Tab",
            background=[("selected", TEAL)],
            foreground=[("selected", WHITE)],
            padding=[("selected", (14, 7))],
        )
        style.configure("TSeparator", background=LINE)

    def _build_ui(self) -> None:
        # ---- top toolbar ------------------------------------------------ #
        bar = ttk.Frame(self.root, style="Bar.TFrame", padding=(14, 9))
        bar.pack(side="top", fill="x")
        open_btn = ttk.Button(
            bar, text="Open image…", style="Accent.TButton", command=self.open_image
        )
        open_btn.pack(side="left")
        self.save_btn = ttk.Button(bar, text="Save result…", style="Accent.TButton", command=self.save_result)
        self.save_btn.pack(side="right")
        self.save_btn.state(["disabled"])
        self.clear_ref_btn = ttk.Button(
            bar, text="Clear reference", style="Bar.TButton", command=self.clear_reference
        )
        self.clear_ref_btn.pack(side="right", padx=(0, 8))
        self.clear_ref_btn.state(["disabled"])
        ttk.Button(bar, text="Set sharp reference…", style="Bar.TButton", command=self.open_reference).pack(
            side="right", padx=(0, 8)
        )
        self.file_var = tk.StringVar(value="No image loaded")
        ttk.Label(bar, textvariable=self.file_var, style="BarTitle.TLabel").pack(
            side="left", padx=(12, 0), fill="x", expand=True
        )

        # ---- status bar (packed before body so it stays at the bottom) --- #
        status = ttk.Frame(self.root, style="Status.TFrame", padding=(14, 5))
        status.pack(side="bottom", fill="x")
        self.status_var = tk.StringVar(value="Open an image to start (Ctrl+O).")
        self.timing_var = tk.StringVar(value="")
        ttk.Label(status, textvariable=self.timing_var, style="Status.TLabel").pack(side="right")
        ttk.Label(status, textvariable=self.status_var, style="Status.TLabel").pack(
            side="left", fill="x", expand=True
        )

        # ---- body -------------------------------------------------------- #
        body = ttk.Frame(self.root, style="TFrame", padding=(12, 10, 12, 6))
        body.pack(side="top", fill="both", expand=True)
        body.columnconfigure(0, weight=0)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        left = ttk.Frame(body, style="Card.TFrame", padding=(14, 12), width=364)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        left.grid_propagate(False)
        right = ttk.Frame(body, style="TFrame")
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(0, weight=1)

        self._build_left(left)
        self._build_right(right)

    def _build_left(self, left: ttk.Frame) -> None:
        ttk.Label(left, text="ENHANCEMENT METHOD", style="Kicker.TLabel").pack(anchor="w")
        self.method_label_var = tk.StringVar(value=option_label("proposed"))
        self.method_combo = ttk.Combobox(
            left,
            textvariable=self.method_label_var,
            values=OPTION_LABELS,
            state="readonly",
            width=34,
            font=FONT,
        )
        self.method_combo.pack(fill="x", pady=(6, 6))
        self.method_combo.bind("<<ComboboxSelected>>", self._on_method_changed)

        self.method_info_var = tk.StringVar()
        ttk.Label(
            left,
            textvariable=self.method_info_var,
            style="CardMuted.TLabel",
            wraplength=336,
            justify="left",
        ).pack(anchor="w")
        self.tuned_info_var = tk.StringVar()
        ttk.Label(
            left,
            textvariable=self.tuned_info_var,
            style="CardAccent.TLabel",
            wraplength=336,
            justify="left",
        ).pack(anchor="w", pady=(4, 0))

        ttk.Separator(left, orient="horizontal").pack(fill="x", pady=(10, 8))
        ttk.Label(left, text="PARAMETERS", style="Kicker.TLabel").pack(anchor="w")
        self.param_frame = ttk.Frame(left, style="Card.TFrame")
        self.param_frame.pack(fill="x", pady=(4, 4))
        self.param_frame.columnconfigure(0, weight=1)

        actions = ttk.Frame(left, style="Card.TFrame")
        actions.pack(fill="x", pady=(4, 0))
        self.apply_btn = ttk.Button(actions, text="Apply  (F5)", style="Accent.TButton", command=self._apply_now)
        self.apply_btn.pack(side="left")
        self.live_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            actions,
            text="Live preview",
            variable=self.live_var,
            style="Card.TCheckbutton",
        ).pack(side="left", padx=(10, 0))

        actions2 = ttk.Frame(left, style="Card.TFrame")
        actions2.pack(fill="x", pady=(8, 0))
        ttk.Button(actions2, text="Use tuned values", command=self.use_tuned_values).pack(side="left")
        ttk.Button(actions2, text="Library defaults", command=self.use_library_defaults).pack(
            side="left", padx=(8, 0)
        )

        ttk.Separator(left, orient="horizontal").pack(fill="x", pady=(10, 8))
        ttk.Label(left, text="IMAGE", style="Kicker.TLabel").pack(anchor="w")
        self.image_info_var = tk.StringVar(value="No image loaded.")
        ttk.Label(
            left,
            textvariable=self.image_info_var,
            style="Card.TLabel",
            justify="left",
            wraplength=336,
        ).pack(anchor="w", pady=(4, 0))
        self.ref_info_var = tk.StringVar(value="Sharp reference: none")
        ttk.Label(
            left,
            textvariable=self.ref_info_var,
            style="CardMuted.TLabel",
            justify="left",
            wraplength=336,
        ).pack(anchor="w", pady=(3, 0))

        tip = ttk.Label(
            left,
            text=(
                "Tip: open a blurred LPBlur image from data/subset/blur and its sharp partner "
                "in data/subset/sharp is attached automatically as the reference."
            ),
            style="CardTip.TLabel",
            wraplength=336,
            justify="left",
        )
        tip.pack(anchor="w", side="bottom")

    def _build_right(self, right: ttk.Frame) -> None:
        # ---- preview notebook ------------------------------------------- #
        self.notebook = ttk.Notebook(right)
        self.notebook.grid(row=0, column=0, sticky="nsew")
        self.canvases: list[tk.Canvas] = []
        for title in ("Side by side", "Original", "Result", "Inspect map"):
            canvas = tk.Canvas(self.notebook, bg=CANVAS_BG, highlightthickness=0, bd=0)
            self.notebook.add(canvas, text=title)
            canvas.bind("<Configure>", lambda e: self._schedule_redraw(70))
            self.canvases.append(canvas)
        self.notebook.bind("<<NotebookTabChanged>>", lambda e: self._schedule_redraw(20))
        self.notebook.select(0)

        # ---- fidelity metrics card -------------------------------------- #
        card = ttk.Frame(right, style="Card.TFrame", padding=(14, 10))
        card.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        card.columnconfigure(0, weight=1)
        ttk.Label(card, text="FIDELITY VS SHARP REFERENCE", style="Kicker.TLabel").grid(
            row=0, column=0, sticky="w"
        )
        self.metrics_hint = ttk.Label(
            card,
            text=NO_REF_HINT,
            style="CardMuted.TLabel",
            wraplength=640,
            justify="left",
        )
        self.metrics_hint.grid(row=1, column=0, sticky="ew", pady=(4, 0))
        card.bind(
            "<Configure>",
            lambda e: self.metrics_hint.configure(wraplength=max(240, e.width - 32)),
        )

        self.metrics_grid = ttk.Frame(card, style="Card.TFrame")
        self.metrics_grid.grid(row=2, column=0, sticky="ew", pady=(4, 0))
        self.metrics_grid.columnconfigure(0, weight=0, minsize=120)
        for col in (1, 2, 3):
            self.metrics_grid.columnconfigure(col, weight=1)
        headers = ("Metric", "Original", "Result", "Change")
        for j, heading in enumerate(headers):
            tk.Label(
                self.metrics_grid,
                text=heading,
                bg=WHITE,
                fg=MUTED,
                font=FONT_SMALL,
                anchor="w" if j == 0 else "center",
            ).grid(row=0, column=j, sticky="w" if j == 0 else "ew", padx=(0 if j == 0 else 14, 0), pady=(0, 2))

        self.metric_cells: dict[tuple[str, int], tk.Label] = {}
        self.metric_change: dict[str, tk.Label] = {}
        for i, metric_name in enumerate(("SSIM", "PSNR (dB)", "MSE", "MAE"), start=1):
            tk.Label(
                self.metrics_grid,
                text=metric_name,
                bg=WHITE,
                fg=INK,
                font=FONT_BOLD,
                anchor="w",
            ).grid(row=i, column=0, sticky="w", pady=1)
            for j in (1, 2, 3):
                label = tk.Label(
                    self.metrics_grid,
                    text="—",
                    bg=WHITE,
                    fg=INK,
                    font=FONT,
                    anchor="center",
                )
                label.grid(row=i, column=j, sticky="ew", padx=(14, 0), pady=1)
                self.metric_cells[(metric_name, j)] = label
            self.metric_change[metric_name] = self.metric_cells[(metric_name, 3)]
        self.metrics_grid.grid_remove()

    def _bind_shortcuts(self) -> None:
        self.root.bind_all("<Control-o>", lambda e: self._shortcut(self.open_image))
        self.root.bind_all("<Control-r>", lambda e: self._shortcut(self.open_reference))
        self.root.bind_all("<Control-s>", lambda e: self._shortcut(self.save_result))
        self.root.bind_all("<F5>", lambda e: self._shortcut(self._apply_now))

    @staticmethod
    def _shortcut(callback: Any) -> str:
        callback()
        return "break"

    # ------------------------------------------------------------------ #
    # Method and parameter state
    # ------------------------------------------------------------------ #
    def _defaults_for(self, key: str) -> dict[str, Any]:
        tuned = self.tuned.get(key, {}).get("params")
        if tuned:
            return dict(tuned)
        return dict(DEFAULT_PARAMS.get(key, {}))

    def _on_method_changed(self, _event: Any = None) -> None:
        self.method_key = LABEL_TO_KEY.get(self.method_label_var.get(), "proposed")
        self._build_param_widgets()
        self._update_method_info()
        if self.orig is not None:
            self._apply_now()
        else:
            self._schedule_redraw(20)

    def _update_method_info(self) -> None:
        self.method_info_var.set(METHOD_INFO.get(self.method_key, ""))
        entry = self.tuned.get(self.method_key, {})
        if self.method_key != NO_OP and entry.get("val_ssim") is not None:
            self.tuned_info_var.set(
                f"Tuned on 420 validation pairs: SSIM {entry['val_ssim']:.4f} · "
                f"PSNR {entry['val_psnr']:.2f} dB"
            )
        else:
            self.tuned_info_var.set("")

    def _build_param_widgets(self) -> None:
        for child in self.param_frame.winfo_children():
            child.destroy()
        self.param_vars = {}
        specs = PARAM_SPECS.get(self.method_key, [])
        self._param_specs = specs
        if not specs:
            ttk.Label(
                self.param_frame,
                text="This method has no adjustable parameters.",
                style="CardMuted.TLabel",
            ).grid(row=0, column=0, sticky="w", pady=(2, 2))
            return

        defaults = self._defaults_for(self.method_key)
        for i, spec in enumerate(specs):
            default = float(defaults.get(spec.name, spec.default))
            default = min(max(default, spec.lo), spec.hi)
            ttk.Label(self.param_frame, text=spec.label, style="Card.TLabel").grid(
                row=i * 2, column=0, columnspan=2, sticky="w", pady=(7 if i else 2, 0)
            )
            if spec.kind == "choice":
                values = [str(int(c)) for c in spec.choices]
                initial = str(int(round(default)))
                if initial not in values:
                    initial = values[0]
                var = tk.StringVar(value=initial)
                combo = ttk.Combobox(
                    self.param_frame,
                    textvariable=var,
                    values=values,
                    state="readonly",
                    width=8,
                )
                combo.grid(row=i * 2 + 1, column=0, sticky="w", pady=(2, 0))
                combo.bind("<<ComboboxSelected>>", lambda e: self._on_param_changed())
                self.param_vars[spec.name] = var
                continue

            var = tk.DoubleVar(value=default)
            text_var = tk.StringVar(value=fmt_value(spec, default))
            scale = ttk.Scale(
                self.param_frame,
                from_=spec.lo,
                to=spec.hi,
                orient="horizontal",
                variable=var,
                style="Card.Horizontal.TScale",
            )
            scale.grid(row=i * 2 + 1, column=0, sticky="ew", pady=(2, 0))
            entry = ttk.Entry(
                self.param_frame,
                textvariable=text_var,
                width=7,
                justify="right",
                font=FONT_MONO,
            )
            entry.grid(row=i * 2 + 1, column=1, sticky="e", padx=(8, 0), pady=(2, 0))

            def _trace(*_args: Any, _s: ParamSpec = spec, _v: tk.DoubleVar = var, _t: tk.StringVar = text_var) -> None:
                _t.set(fmt_value(_s, _v.get()))
                self._on_param_changed()

            def _commit(
                _event: Any = None,
                _s: ParamSpec = spec,
                _v: tk.DoubleVar = var,
                _t: tk.StringVar = text_var,
            ) -> None:
                raw = _t.get().strip()
                try:
                    value = float(raw)
                except ValueError:
                    _t.set(fmt_value(_s, _v.get()))
                    return
                value = min(max(value, _s.lo), _s.hi)
                if _s.kind == "int":
                    value = float(int(round(value)))
                _v.set(value)
                _t.set(fmt_value(_s, _v.get()))

            var.trace_add("write", _trace)
            entry.bind("<Return>", _commit)
            entry.bind("<FocusOut>", _commit)
            self.param_vars[spec.name] = var

    def _current_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {}
        for spec in self._param_specs:
            raw = self.param_vars[spec.name].get()
            if spec.kind in ("int", "choice"):
                params[spec.name] = int(round(float(raw)))
            else:
                params[spec.name] = float(raw)
        return params

    def _set_param_values(self, values: dict[str, Any]) -> None:
        for spec in self._param_specs:
            if spec.name not in values or spec.name not in self.param_vars:
                continue
            value = float(values[spec.name])
            value = min(max(value, spec.lo), spec.hi)
            var = self.param_vars[spec.name]
            if spec.kind == "choice":
                iv = int(round(value))
                if iv in spec.choices:
                    var.set(str(iv))
            elif spec.kind == "int":
                var.set(float(int(round(value))))
            else:
                var.set(value)

    def use_tuned_values(self) -> None:
        if self.method_key == NO_OP:
            return
        values = self.tuned.get(self.method_key, {}).get("params", {})
        if not values:
            values = DEFAULT_PARAMS.get(self.method_key, {})
        self._set_param_values(values)
        if self.orig is not None:
            self._apply_now()

    def use_library_defaults(self) -> None:
        if self.method_key == NO_OP:
            return
        self._set_param_values(DEFAULT_PARAMS.get(self.method_key, {}))
        if self.orig is not None:
            self._apply_now()

    # ------------------------------------------------------------------ #
    # File actions
    # ------------------------------------------------------------------ #
    def _initial_dir(self) -> str:
        return str(self._last_dir if self._last_dir.is_dir() else ROOT)

    def open_image(self) -> None:
        filename = filedialog.askopenfilename(
            title="Open image",
            initialdir=self._initial_dir(),
            filetypes=IMAGE_FILETYPES,
        )
        if filename:
            self.load_image(Path(filename))

    def load_image(self, path: Path) -> None:
        path = Path(path)
        try:
            orig = rgb_to_gray(read_rgb(path))
        except Exception as exc:  # noqa: BLE001 - report any decoder error to the user
            messagebox.showerror("Cannot open image", f"{path}\n\n{exc}")
            return

        self.image_path = path
        self.orig = orig
        self._last_dir = path.parent
        self.result = None
        self._inspect_img = None
        self.save_btn.state(["disabled"])

        auto_note = ""
        self.reference = None
        self.ref_path = None
        self.ref_auto = False
        ref_path = find_lpblur_reference(path)
        if ref_path is not None:
            try:
                ref = rgb_to_gray(read_rgb(ref_path))
            except Exception:  # noqa: BLE001 - auto-reference is optional
                ref = None
            if ref is not None and ref.shape == orig.shape:
                self.reference = ref
                self.ref_path = ref_path
                self.ref_auto = True
                auto_note = f" Sharp reference auto-loaded: {ref_path.name}."

        self.clear_ref_btn.state(["!disabled"] if self.reference is not None else ["disabled"])
        self.file_var.set(path.name)
        self._update_title()
        self._update_image_info()
        self._apply_now()
        self._update_metrics()
        self._schedule_redraw(20)
        self.status_var.set(
            f"Loaded {path.name} ({orig.shape[1]}×{orig.shape[0]} px, BT.601 grayscale).{auto_note}"
        )

    def open_reference(self) -> None:
        if self.orig is None:
            messagebox.showinfo(
                "Open an image first",
                "Open the image you want to enhance, then attach its sharp reference.",
            )
            return
        filename = filedialog.askopenfilename(
            title="Choose the sharp reference image",
            initialdir=self._initial_dir(),
            filetypes=IMAGE_FILETYPES,
        )
        if not filename:
            return
        path = Path(filename)
        try:
            ref = rgb_to_gray(read_rgb(path))
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Cannot open reference", f"{path}\n\n{exc}")
            return
        if self.orig is not None and ref.shape != self.orig.shape:
            messagebox.showwarning(
                "Reference size mismatch",
                f"The reference is {ref.shape[1]}×{ref.shape[0]} px, but the image is "
                f"{self.orig.shape[1]}×{self.orig.shape[0]} px.\n\nSSIM, PSNR, MSE and MAE "
                "require identical dimensions, so the reference was not loaded.",
            )
            return
        self.reference = ref
        self.ref_path = path
        self.ref_auto = False
        self._last_dir = path.parent
        self.clear_ref_btn.state(["!disabled"])
        self._update_image_info()
        if self.result is not None:
            self._inspect_img, self.inspect_caption = self._make_inspect()
            self._update_metrics()
            self._schedule_redraw(20)
        self.status_var.set(f"Sharp reference set: {path.name}.")

    def clear_reference(self) -> None:
        if self.reference is None:
            return
        self.reference = None
        self.ref_path = None
        self.ref_auto = False
        self.clear_ref_btn.state(["disabled"])
        self._update_image_info()
        if self.result is not None and self.orig is not None:
            self._inspect_img, self.inspect_caption = self._make_inspect()
            self._schedule_redraw(20)
        self._update_metrics()
        self.status_var.set("Sharp reference cleared — fidelity metrics disabled.")

    def save_result(self) -> None:
        if self.result is None or self.image_path is None:
            self.status_var.set("Nothing to save yet — open an image first (Ctrl+O).")
            return
        suffix = "original" if self.method_key == NO_OP else self.method_key
        initial = f"{self.image_path.stem}_{suffix}.png"
        filename = filedialog.asksaveasfilename(
            title="Save enhanced image",
            initialdir=self._initial_dir(),
            initialfile=initial,
            defaultextension=".png",
            filetypes=[
                ("PNG image", "*.png"),
                ("JPEG image", "*.jpg *.jpeg"),
                ("TIFF image", "*.tif *.tiff"),
                ("BMP image", "*.bmp"),
            ],
        )
        if not filename:
            return
        out = Path(filename)
        try:
            image = Image.fromarray(np.ascontiguousarray(self.result))
            if out.suffix.lower() in {".jpg", ".jpeg"}:
                image.save(out, quality=95)
            else:
                image.save(out)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Could not save image", f"{out}\n\n{exc}")
            return
        self._last_dir = out.parent
        self.status_var.set(
            f"Saved {out.name} ({self.result.shape[1]}×{self.result.shape[0]} px, grayscale)."
        )

    # ------------------------------------------------------------------ #
    # Applying methods and computing metrics
    # ------------------------------------------------------------------ #
    def _apply_now(self) -> None:
        if self._apply_job is not None:
            try:
                self.root.after_cancel(self._apply_job)
            except Exception:  # noqa: BLE001
                pass
            self._apply_job = None
        if self.orig is None:
            self.status_var.set("Open an image first (Ctrl+O).")
            return

        key = self.method_key
        label = option_label(key)
        params = {} if key == NO_OP else self._current_params()
        t0 = time.perf_counter()
        try:
            result = (
                self.orig.copy()
                if key == NO_OP
                else apply_method(key, self.orig, params)
            )
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Enhancement failed", f"{type(exc).__name__}: {exc}")
            return
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        self.result = result
        self._inspect_img, self.inspect_caption = self._make_inspect()
        self._update_metrics()
        self._schedule_redraw(20)
        self.save_btn.state(["!disabled"])
        h, w = self.orig.shape[:2]
        if key == NO_OP:
            self.timing_var.set(f"{label} · {elapsed_ms:.1f} ms")
            self.status_var.set(f"No operation — showing the original {w}×{h} px grayscale image.")
        else:
            self.timing_var.set(f"{label} · {elapsed_ms:.1f} ms")
            param_text = f" · {len(params)} parameter(s)" if params else ""
            self.status_var.set(
                f"{label} applied — {w}×{h} px{param_text} · {elapsed_ms:.1f} ms"
            )

    def _on_param_changed(self) -> None:
        if self.orig is None:
            return
        if not self.live_var.get():
            self.status_var.set("Parameters changed — press Apply (F5) to update the result.")
            return
        if self._apply_job is not None:
            try:
                self.root.after_cancel(self._apply_job)
            except Exception:  # noqa: BLE001
                pass
        self._apply_job = self.root.after(170, self._apply_now)

    def _update_title(self) -> None:
        if self.image_path is not None:
            self.root.title(f"LPBlur Runner — {self.image_path.name}")
        else:
            self.root.title("LPBlur Runner — Grayscale License Plate Enhancement")

    def _update_image_info(self) -> None:
        if self.orig is None or self.image_path is None:
            self.image_info_var.set("No image loaded.")
            self.ref_info_var.set("Sharp reference: none")
            return
        h, w = self.orig.shape[:2]
        self.image_info_var.set(
            f"{self.image_path.name}  ·  {w}×{h} px\n"
            f"Grayscale (BT.601) · mean {float(self.orig.mean()):.1f} · std {float(self.orig.std()):.1f}"
        )
        if self.reference is not None and self.ref_path is not None:
            how = "auto-matched pair" if self.ref_auto else "loaded manually"
            self.ref_info_var.set(f"Sharp reference: {self.ref_path.name} ({how})")
        else:
            self.ref_info_var.set("Sharp reference: none")

    def _reference_ready(self) -> bool:
        return (
            self.reference is not None
            and self.orig is not None
            and self.reference.shape == self.orig.shape
        )

    @staticmethod
    def _metric_values(reference: np.ndarray, image: np.ndarray) -> dict[str, float]:
        return {
            "ssim": float(ssim(reference, image)),
            "psnr": float(psnr(reference, image)),
            "mse": float(mse(reference, image)),
            "mae": float(mae(reference, image)),
        }

    def _update_metrics(self) -> None:
        if not self._reference_ready() or self.result is None or self.orig is None or self.reference is None:
            self.metrics_grid.grid_remove()
            self.metrics_hint.configure(text=NO_REF_HINT)
            self.metrics_hint.grid()
            return

        try:
            original = self._metric_values(self.reference, self.orig)
            enhanced = self._metric_values(self.reference, self.result)
        except Exception as exc:  # noqa: BLE001
            self.metrics_grid.grid_remove()
            self.metrics_hint.configure(text=f"Could not compute metrics: {exc}")
            self.metrics_hint.grid()
            return

        spec = [
            ("SSIM", "ssim", True, 4),
            ("PSNR (dB)", "psnr", True, 2),
            ("MSE", "mse", False, 2),
            ("MAE", "mae", False, 2),
        ]
        for name, key, higher_better, decimals in spec:
            old, new = original[key], enhanced[key]
            old_text = format_psnr(old) if key == "psnr" else f"{old:.{decimals}f}"
            new_text = format_psnr(new) if key == "psnr" else f"{new:.{decimals}f}"
            delta_text, tag = format_delta(key, old, new, higher_better)
            self.metric_cells[(name, 1)].configure(text=old_text)
            self.metric_cells[(name, 2)].configure(text=new_text)
            change = self.metric_change[name]
            change.configure(
                text=delta_text,
                fg={"better": GREEN, "worse": RED}.get(tag, MUTED),
            )

        ref_name = self.ref_path.name if self.ref_path is not None else "reference"
        self.metrics_hint.configure(
            text=(
                f"Reference: {ref_name} · Δ = result − original · "
                "green = better, red = worse (SSIM/PSNR higher is better; MSE/MAE lower is better)."
            )
        )
        self.metrics_hint.grid()
        self.metrics_grid.grid()

    def _make_inspect(self) -> tuple[Image.Image | None, str]:
        if self.result is None or self.orig is None:
            return None, "Inspect map — open an image first"
        if self._reference_ready() and self.reference is not None:
            sm = ssim_map(self.reference, self.result)
            u8 = np.clip(sm * 255.0 + 0.5, 0, 255).astype(np.uint8)
            colour = cv2.applyColorMap(u8, cv2.COLORMAP_MAGMA)
            image = Image.fromarray(cv2.cvtColor(colour, cv2.COLOR_BGR2RGB))
            return image, (
                "Local SSIM map — result vs sharp reference "
                "(bright = closer to the reference; clipped to [0, 1])"
            )
        diff = np.abs(self.result.astype(np.float32) - self.orig.astype(np.float32)) * 4.0
        u8 = np.clip(diff, 0.0, 255.0).astype(np.uint8)
        colour = cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)
        image = Image.fromarray(cv2.cvtColor(colour, cv2.COLOR_BGR2RGB))
        return image, (
            "No sharp reference — showing |result − original| × 4 "
            "(dark = unchanged, bright = changed)"
        )

    # ------------------------------------------------------------------ #
    # Drawing
    # ------------------------------------------------------------------ #
    @staticmethod
    def _fit(width: int, height: int, max_w: int, max_h: int) -> tuple[int, int]:
        if width <= 0 or height <= 0 or max_w <= 0 or max_h <= 0:
            return 0, 0
        scale = min(max_w / width, max_h / height)
        return max(1, int(round(width * scale))), max(1, int(round(height * scale)))

    def _schedule_redraw(self, delay: int = 60) -> None:
        if self._redraw_job is not None:
            try:
                self.root.after_cancel(self._redraw_job)
            except Exception:  # noqa: BLE001
                pass
        self._redraw_job = self.root.after(delay, self._redraw)

    def _redraw(self) -> None:
        self._redraw_job = None
        try:
            tab = self.notebook.index(self.notebook.select())
        except Exception:  # noqa: BLE001
            tab = 0
        if tab == 0:
            self._draw_side(self.canvases[0])
        elif tab == 1:
            self._draw_single(self.canvases[1], self.orig, "ORIGINAL — grayscale (BT.601)")
        elif tab == 2:
            if self.result is None:
                self._draw_empty(self.canvases[2], "Press Apply (F5) to compute the result")
            else:
                label = (
                    "No operation — original"
                    if self.method_key == NO_OP
                    else f"RESULT — {METHOD_LABELS.get(self.method_key, self.method_key)}"
                )
                self._draw_single(self.canvases[2], self.result, label)
        else:
            if self._inspect_img is None:
                self._draw_empty(self.canvases[3], "Inspect map — open an image first")
            else:
                self._draw_single(self.canvases[3], self._inspect_img, self.inspect_caption)

    def _draw_empty(self, canvas: tk.Canvas, message: str) -> None:
        cw, ch = canvas.winfo_width(), canvas.winfo_height()
        if cw <= 2 or ch <= 2:
            return
        canvas.delete("all")
        canvas.create_text(
            cw // 2,
            ch // 2,
            text=message,
            fill="#9db8cd",
            font=("Segoe UI", 12),
            justify="center",
            width=max(200, cw - 80),
        )

    def _draw_single(
        self,
        canvas: tk.Canvas,
        image: np.ndarray | Image.Image | None,
        caption: str,
    ) -> None:
        canvas.delete("all")
        cw, ch = canvas.winfo_width(), canvas.winfo_height()
        if cw <= 2 or ch <= 2:
            return
        if image is None:
            self._draw_empty(canvas, "Open an image to start (Ctrl+O)")
            return
        if isinstance(image, np.ndarray):
            pil = Image.fromarray(np.ascontiguousarray(image))
        else:
            pil = image
        top = 48 if len(caption) > 74 else 36
        pad = 14
        avail_w = max(1, cw - 2 * pad)
        avail_h = max(1, ch - top - pad)
        tw, th = self._fit(pil.width, pil.height, avail_w, avail_h)
        if (tw, th) != (pil.width, pil.height):
            pil = pil.resize((tw, th), Image.Resampling.LANCZOS)
        else:
            pil = pil.copy()
        photo = ImageTk.PhotoImage(pil)
        canvas._photo = photo  # type: ignore[attr-defined]
        x0 = (cw - tw) // 2
        y0 = top + (avail_h - th) // 2
        canvas.create_rectangle(x0 - 1, y0 - 1, x0 + tw, y0 + th, outline=CANVAS_FRAME)
        canvas.create_image(x0, y0, image=photo, anchor="nw")
        canvas.create_text(
            cw // 2,
            8,
            text=caption,
            fill="#d6e6f2",
            font=("Segoe UI Semibold", 10),
            anchor="n",
            justify="center",
            width=max(160, cw - 24),
        )

    def _draw_side(self, canvas: tk.Canvas) -> None:
        canvas.delete("all")
        cw, ch = canvas.winfo_width(), canvas.winfo_height()
        if cw <= 2 or ch <= 2:
            return
        if self.orig is None:
            self._draw_empty(canvas, "Open an image to start (Ctrl+O)")
            return
        if self.result is None:
            self._draw_empty(canvas, "Press Apply (F5) to compute the result")
            return

        top, pad, gap = 38, 14, 16
        pane_w = max(1, (cw - 2 * pad - gap) // 2)
        avail_h = max(1, ch - top - pad)
        orig_pil = Image.fromarray(np.ascontiguousarray(self.orig))
        res_pil = Image.fromarray(np.ascontiguousarray(self.result))

        tw1, th1 = self._fit(orig_pil.width, orig_pil.height, pane_w, avail_h)
        tw2, th2 = self._fit(res_pil.width, res_pil.height, pane_w, avail_h)
        photo1 = ImageTk.PhotoImage(orig_pil.resize((tw1, th1), Image.Resampling.LANCZOS))
        photo2 = ImageTk.PhotoImage(res_pil.resize((tw2, th2), Image.Resampling.LANCZOS))
        canvas._photo1 = photo1  # type: ignore[attr-defined]
        canvas._photo2 = photo2  # type: ignore[attr-defined]

        left_cx = pad + pane_w // 2
        right_cx = pad + pane_w + gap + pane_w // 2
        x1 = left_cx - tw1 // 2
        y1 = top + (avail_h - th1) // 2
        x2 = right_cx - tw2 // 2
        y2 = top + (avail_h - th2) // 2
        canvas.create_rectangle(x1 - 1, y1 - 1, x1 + tw1, y1 + th1, outline=CANVAS_FRAME)
        canvas.create_rectangle(x2 - 1, y2 - 1, x2 + tw2, y2 + th2, outline=CANVAS_FRAME)
        canvas.create_image(x1, y1, image=photo1, anchor="nw")
        canvas.create_image(x2, y2, image=photo2, anchor="nw")
        canvas.create_text(
            left_cx,
            17,
            text="ORIGINAL — grayscale (BT.601)",
            fill="#d6e6f2",
            font=("Segoe UI Semibold", 10),
            anchor="center",
        )
        label = (
            "no operation"
            if self.method_key == NO_OP
            else METHOD_LABELS.get(self.method_key, self.method_key)
        )
        canvas.create_text(
            right_cx,
            17,
            text=f"RESULT — {label}",
            fill=TEAL_L,
            font=("Segoe UI Semibold", 10),
            anchor="center",
        )
        canvas.create_line(cw // 2, 34, cw // 2, ch - 10, fill="#243b52")


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main() -> int:
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        print(f"runner.py needs a graphical display: {exc}", file=sys.stderr)
        return 1
    RunnerApp(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
