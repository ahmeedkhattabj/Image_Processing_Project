"""Figures for dataset analysis, tuning, held-out test results and OCR.

All figures are written with the non-interactive Agg backend under
``outputs/figures/``.  Colour is used only in plots: every processed image is
grayscale, and image tiles use Matplotlib's ``gray`` colormap.  Dataset
exploration figures show the original RGB JPEGs for illustration (the
grayscale conversion is described in the report).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from . import config  # noqa: E402
from .dataset import load_manifest  # noqa: E402
from .evaluation import format_markdown_table, per_image_winners  # noqa: E402
from .grayscale import read_gray, read_rgb  # noqa: E402
from .methods import METHOD_ORDER, SHORT_LABELS, apply_method  # noqa: E402
from .metrics import ReferenceStats  # noqa: E402
from .tuning import load_tuned_params  # noqa: E402

# ---------------------------------------------------------------------------
# Shared plotting style
# ---------------------------------------------------------------------------
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    }
)

METHOD_COLORS: dict[str, str] = {
    "blur": "#6b7280",
    "sharp": "#111827",
    "hist_eq": "#ef4444",
    "clahe": "#f97316",
    "gamma": "#ca8a04",
    "unsharp": "#a855f7",
    "wiener": "#3b82f6",
    "gaussian": "#0d9488",
    "median": "#0284c7",
    "msr": "#db2777",
    "clahe_unsharp": "#7c3aed",
    "proposed": "#16a34a",
}

# Methods shown on every qualitative example plate (12 tiles, 3 x 4).
COMPARISON_METHODS: list[str] = [
    "blur", "hist_eq", "clahe", "gamma",
    "unsharp", "wiener", "gaussian", "median",
    "msr", "clahe_unsharp", "proposed", "sharp",
]

_TILE_METHODS = ["blur", "hist_eq", "clahe", "gaussian", "proposed", "sharp"]


def _save(fig: plt.Figure, path: str | Path, dpi: int = 160) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def _condition_name(illumination: str) -> str:
    return "low-light proxy" if illumination == "low" else "normal-light proxy"


def _compact_params(method: str, params: dict[str, Any]) -> str:
    names = {
        "gamma": "γ", "sigma": "σ", "sigma_usm": "σ_usm", "amount": "amount",
        "clip_limit": "clip", "tile_size": "tile", "length": "L", "angle": "θ", "k": "K",
        "ksize": "ksize", "threshold": "thr",
    }
    if not params:
        return "no parameters"
    return ", ".join(f"{names.get(key, key)}={value:g}" if isinstance(value, (int, float)) else f"{key}={value}"
                     for key, value in params.items())


# ---------------------------------------------------------------------------
# 1. Dataset examples
# ---------------------------------------------------------------------------
def plot_dataset_examples(
    manifest: pd.DataFrame,
    out_path: str | Path = config.FIGURES_DIR / "fig01_dataset_examples.png",
    *,
    n_per_stratum: int = 3,
    seed: int = config.SEED,
) -> Path:
    """Blurred/sharp RGB pairs illustrating the degradation in the raw data."""

    rng = np.random.default_rng(seed)
    candidates = manifest[manifest["split"] == "tune"]
    chosen_rows = []
    for stratum in ("low", "normal"):
        pool = candidates[candidates["illumination"] == stratum].sort_values("id")
        count = min(n_per_stratum, len(pool))
        indices = sorted(rng.choice(len(pool), size=count, replace=False).tolist())
        chosen_rows.append(pool.iloc[indices])
    rows = pd.concat(chosen_rows, ignore_index=True)
    n = len(rows)

    fig, axes = plt.subplots(2, n, figsize=(3.05 * n, 4.1), gridspec_kw={"hspace": 0.28, "wspace": 0.05})
    axes = np.atleast_2d(axes)
    for col, row in enumerate(rows.itertuples(index=False)):
        blur_rgb = read_rgb(config.SUBSET_DIR / "blur" / row.filename)
        sharp_rgb = read_rgb(config.SUBSET_DIR / "sharp" / row.filename)
        for r, (image, kind) in enumerate(((blur_rgb, "Blurred input"), (sharp_rgb, "Sharp reference"))):
            ax = axes[r, col]
            ax.imshow(image)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if r == 0:
                ax.set_title(f"{row.id}  ·  {row.illumination}-light proxy", fontsize=10, pad=5)
                ax.text(
                    0.5, -0.055,
                    f"mean {row.mean_blur:.1f}   std {row.std_blur:.1f}   gradient {row.gradient_blur:.2f}",
                    transform=ax.transAxes, ha="center", va="top", fontsize=8.6, color="#374151",
                )
            else:
                ax.text(
                    0.5, -0.055,
                    f"mean {row.mean_sharp:.1f}   std {row.std_sharp:.1f}   gradient {row.gradient_sharp:.2f}",
                    transform=ax.transAxes, ha="center", va="top", fontsize=8.6, color="#374151",
                )
            if col == 0:
                ax.set_ylabel(kind, fontsize=11, fontweight="bold", labelpad=8)
    fig.suptitle(
        "LPBlur subset examples (original RGB crops, 350 × 150): blurred inputs (top) and aligned sharp references (bottom)",
        fontsize=12.5, fontweight="bold", y=1.0,
    )
    return _save(fig, out_path)


# ---------------------------------------------------------------------------
# 2. Intensity and sharpness statistics
# ---------------------------------------------------------------------------
def _gray_path(split_dir: str, fid: str) -> Path:
    return Path(split_dir) / f"{fid}.png"


def plot_intensity_analysis(
    manifest: pd.DataFrame,
    out_path: str | Path = config.FIGURES_DIR / "fig02_intensity_analysis.png",
    *,
    blur_gray_dir: str | Path = config.GRAY_BLUR_DIR,
    sharp_gray_dir: str | Path = config.GRAY_SHARP_DIR,
    threshold: float = config.LOW_LIGHT_THRESHOLD,
) -> Path:
    """Intensity histograms, luminance proxy strata and sharpness comparison."""

    bins = np.linspace(0, 256, 65)
    centres = 0.5 * (bins[:-1] + bins[1:])
    blur_hist = np.zeros(len(centres), dtype=np.float64)
    sharp_hist = np.zeros(len(centres), dtype=np.float64)
    for row in manifest.itertuples(index=False):
        blur_png = _gray_path(blur_gray_dir, row.id)
        sharp_png = _gray_path(sharp_gray_dir, row.id)
        if blur_png.is_file() and sharp_png.is_file():
            with Image.open(blur_png) as image:
                b = np.asarray(image, dtype=np.float64)
            with Image.open(sharp_png) as image:
                s = np.asarray(image, dtype=np.float64)
        else:
            b = read_gray(config.SUBSET_DIR / "blur" / row.filename).astype(np.float64)
            s = read_gray(config.SUBSET_DIR / "sharp" / row.filename).astype(np.float64)
        blur_hist += np.histogram(b, bins=bins)[0] / b.size
        sharp_hist += np.histogram(s, bins=bins)[0] / s.size
    blur_hist /= len(manifest)
    sharp_hist /= len(manifest)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.2))
    ax = axes[0, 0]
    ax.plot(centres, blur_hist, color="#2563eb", lw=2.2, label="Blurred input")
    ax.plot(centres, sharp_hist, color="#dc2626", lw=2.2, label="Sharp reference")
    ax.fill_between(centres, blur_hist, color="#2563eb", alpha=0.12)
    ax.fill_between(centres, sharp_hist, color="#dc2626", alpha=0.08)
    ax.set_xlabel("Grayscale intensity (0–255)")
    ax.set_ylabel("Mean per-image probability")
    ax.set_title("(a) Average intensity histogram: blur vs sharp")
    ax.set_xlim(0, 255)
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)

    ax = axes[0, 1]
    low = manifest["mean_blur"] < threshold
    ax.hist(manifest.loc[low, "mean_blur"], bins=np.linspace(0, 180, 37), color="#1d4ed8", alpha=0.85,
            label=f"low-light proxy (n={int(low.sum())})")
    ax.hist(manifest.loc[~low, "mean_blur"], bins=np.linspace(0, 180, 37), color="#f59e0b", alpha=0.85,
            label=f"normal-light proxy (n={int((~low).sum())})")
    ax.axvline(threshold, color="#111827", ls="--", lw=1.6)
    ax.text(threshold + 3, ax.get_ylim()[1] * 0.92, f"threshold = {threshold:g}", fontsize=9.5, color="#111827")
    ax.set_xlabel("Per-image mean grayscale luminance of the blurred input")
    ax.set_ylabel("Number of image pairs")
    ax.set_title(f"(b) Illumination proxy strata (selected subset, n={len(manifest)})")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(alpha=0.25, axis="y")

    ax = axes[1, 0]
    colors = np.where(manifest["illumination"] == "low", "#1d4ed8", "#f59e0b")
    ax.scatter(manifest["gradient_sharp"], manifest["gradient_blur"], s=14, alpha=0.65, c=colors, edgecolors="none")
    lim = [0, max(manifest["gradient_sharp"].max(), manifest["gradient_blur"].max()) * 1.05]
    ax.plot(lim, lim, color="#111827", ls="--", lw=1.2, label="equal sharpness (y = x)")
    share_sharper = 100.0 * float((manifest["gradient_sharp"] > manifest["gradient_blur"]).mean())
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Sharp reference gradient energy")
    ax.set_ylabel("Blurred input gradient energy")
    ax.set_title(f"(c) Sharpness proxy: sharp vs blur ({share_sharper:.1f}% of pairs above y = x)")
    ax.scatter([], [], c="#1d4ed8", label="low-light proxy")
    ax.scatter([], [], c="#f59e0b", label="normal-light proxy")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=0.25)

    ax = axes[1, 1]
    labels = ["blur\nlow", "sharp\nlow", "blur\nnormal", "sharp\nnormal"]
    values = [
        manifest.loc[low, "gradient_blur"].mean(),
        manifest.loc[low, "gradient_sharp"].mean(),
        manifest.loc[~low, "gradient_blur"].mean(),
        manifest.loc[~low, "gradient_sharp"].mean(),
    ]
    bar_colors = ["#60a5fa", "#1d4ed8", "#fbbf24", "#b45309"]
    ax.bar(range(4), values, color=bar_colors, width=0.65)
    for i, value in enumerate(values):
        ax.text(i, value + 0.08, f"{value:.2f}", ha="center", va="bottom", fontsize=9.5)
    ax.set_xticks(range(4), labels)
    ax.set_ylabel("Mean gradient energy")
    ax.set_title("(d) Mean gradient energy by stratum (blur vs sharp)")
    ax.grid(alpha=0.25, axis="y")
    fig.suptitle(
        "LPBlur degradation analysis: intensity distributions and sharpness statistics (grayscale, BT.601)",
        fontsize=13, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return _save(fig, out_path)


# ---------------------------------------------------------------------------
# 3. Tuning curves
# ---------------------------------------------------------------------------
def plot_tuning_curves(
    tuning_results_path: str | Path = config.TUNING_RESULTS_PATH,
    out_path: str | Path = config.FIGURES_DIR / "fig03_tuning_curves.png",
) -> Path:
    """Validation SSIM of every candidate configuration, ranked per method."""

    results = pd.read_csv(tuning_results_path)
    methods = [m for m in METHOD_ORDER if m in set(results["method"]) and m != "blur"]
    ncols = 5
    nrows = int(np.ceil(len(methods) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(19, 3.9 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax_index, method in enumerate(methods):
        ax = axes[ax_index]
        part = results[results["method"] == method].sort_values("rank")
        color = METHOD_COLORS.get(method, "#2563eb")
        ax.plot(part["rank"], part["val_ssim"], color=color, lw=1.6, marker="o", ms=3.2, alpha=0.85)
        best = part.iloc[0]
        ax.scatter([best["rank"]], [best["val_ssim"]], marker="*", s=150, color="#111827", zorder=5)
        try:
            params = json.loads(best["params_json"])
        except (TypeError, ValueError):
            params = {}
        ax.set_title(f"{SHORT_LABELS.get(method, method)}  ·  best SSIM = {best['val_ssim']:.4f}", fontsize=10.5)
        ax.text(
            0.98, 0.04, _compact_params(method, params), transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8.4, color="#111827",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#d1d5db", "alpha": 0.9},
        )
        ax.grid(alpha=0.25)
        if ax_index // ncols == nrows - 1:
            ax.set_xlabel("Candidate rank (validation SSIM)")
        if ax_index % ncols == 0:
            ax.set_ylabel("Mean validation SSIM")
    for ax in axes[len(methods):]:
        ax.axis("off")
    fig.suptitle(
        "Validation-split tuning (420 images): every candidate configuration ranked by mean SSIM "
        "(star = selected; rank 1)",
        fontsize=13, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _save(fig, out_path)


# ---------------------------------------------------------------------------
# 4./5. Overall and per-condition metric bars
# ---------------------------------------------------------------------------
def plot_overall_metrics(
    summary: pd.DataFrame,
    out_path: str | Path = config.FIGURES_DIR / "fig04_test_metrics_overall.png",
) -> Path:
    """Horizontal bar charts of test-split mean SSIM, PSNR and MSE with 95% CIs."""

    methods = [m for m in METHOD_ORDER if m in set(summary["method"])]
    table = summary.set_index("method").loc[methods]
    colors = [METHOD_COLORS.get(m, "#2563eb") for m in methods]
    labels = [SHORT_LABELS.get(m, m) for m in methods]
    y = np.arange(len(methods))

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4), sharey=True)
    specs = [
        ("ssim", "SSIM (higher is better)", "{:.3f}"),
        ("psnr", "PSNR in dB (higher is better)", "{:.2f}"),
        ("mse", "MSE (lower is better)", "{:.1f}"),
    ]
    for ax, (metric, title, fmt) in zip(axes, specs):
        means = table[f"{metric}_mean"].to_numpy(dtype=float)
        half_ci = 0.5 * (table[f"{metric}_ci_high"] - table[f"{metric}_ci_low"]).to_numpy(dtype=float)
        ax.barh(y, means, xerr=half_ci, color=colors, alpha=0.92, height=0.68,
                error_kw={"ecolor": "#111827", "capsize": 2.5, "lw": 1.0})
        ax.set_title(title)
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.grid(alpha=0.25, axis="x")
        right_edge = float(np.max(means + half_ci))
        offset = right_edge * 0.018
        for yi, mean, half in zip(y, means, half_ci):
            ax.text(mean + half + offset, yi, fmt.format(mean), va="center", ha="left",
                    fontsize=8.8, color="#111827")
        ax.set_xlim(0, right_edge * 1.24)
    fig.suptitle(
        "Held-out test split (n = 180): mean metric ± 95% CI against the sharp reference",
        fontsize=13, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save(fig, out_path)


def plot_condition_metrics(
    by_condition: pd.DataFrame,
    out_path: str | Path = config.FIGURES_DIR / "fig05_test_metrics_by_condition.png",
) -> Path:
    """Grouped bars comparing low-light and normal-light proxy strata."""

    methods = [m for m in METHOD_ORDER if m in set(by_condition["method"])]
    pivots = {
        metric: by_condition.pivot(index="method", columns="illumination", values=f"{metric}_mean").loc[methods]
        for metric in ("ssim", "psnr")
    }
    x = np.arange(len(methods))
    width = 0.38
    condition_colors = {"low": "#1d4ed8", "normal": "#f59e0b"}
    condition_labels = {"low": "low-light proxy (n=90)", "normal": "normal-light proxy (n=90)"}

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.2), sharey=False)
    for ax, (metric, title, fmt) in zip(
        axes,
        [("ssim", "SSIM (higher is better)", "{:.3f}"), ("psnr", "PSNR in dB (higher is better)", "{:.1f}")],
    ):
        pivot = pivots[metric]
        for offset, condition in zip((-width / 2, width / 2), ("low", "normal")):
            values = pivot[condition].to_numpy(dtype=float)
            ax.bar(x + offset, values, width=width, color=condition_colors[condition], alpha=0.9,
                   label=condition_labels[condition])
            for xi, value in zip(x + offset, values):
                ax.text(xi, value + (0.015 if metric == "ssim" else 0.25), fmt.format(value),
                        ha="center", va="bottom", fontsize=7.2, rotation=90, color="#111827")
        ax.set_xticks(x, [SHORT_LABELS.get(m, m) for m in methods], rotation=30, ha="right")
        ax.set_title(title)
        ax.grid(alpha=0.25, axis="y")
        ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=8.4)
        if metric == "ssim":
            ax.set_ylim(0, 1.12)
        else:
            ax.set_ylim(0, max(pivots[metric].to_numpy().max() * 1.3, 5))
    fig.suptitle(
        "Held-out test results by illumination proxy stratum (mean SSIM / PSNR against the sharp reference)",
        fontsize=13, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save(fig, out_path)


def plot_per_image_winners(
    per_image: pd.DataFrame,
    out_path: str | Path = config.FIGURES_DIR / "fig06_per_image_winners.png",
    *,
    metric: str = "ssim",
) -> Path:
    """How often each method attains the best score on an individual test image."""

    winners = per_image_winners(per_image, metric)
    ordered = sorted(
        ((m, info) for m, info in winners.items() if info["wins"] > 0),
        key=lambda item: (-item[1]["wins"], METHOD_ORDER.index(item[0]) if item[0] in METHOD_ORDER else 99),
    )
    n_images = next(iter(winners.values()))["n"] if winners else 0
    methods = [m for m, _ in ordered]
    counts = [info["wins"] for _, info in ordered]
    pcts = [100.0 * info["wins"] / max(info["n"], 1) for _, info in ordered]
    colors = [METHOD_COLORS.get(m, "#2563eb") for m in methods]
    y = np.arange(len(methods))
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    ax.barh(y, counts, color=colors, alpha=0.92, height=0.66)
    for yi, count, pct in zip(y, counts, pcts):
        ax.text(count + n_images * 0.012, yi, f"{count} images ({pct:.1f}%)", va="center", ha="left", fontsize=9.2)
    ax.set_yticks(y, [SHORT_LABELS.get(m, m) for m in methods])
    ax.invert_yaxis()
    ax.set_xlim(0, max(counts) * 1.30)
    ax.set_xlabel(f"Number of test images where the method is a winner (n = {n_images})")
    ax.grid(alpha=0.25, axis="x")
    ax.set_title(
        f"Per-image winners by {metric.upper()}: no single method dominates "
        f"(ties, e.g. identical outputs, are credited to each method)",
        fontsize=11.5,
    )
    fig.tight_layout()
    return _save(fig, out_path)


# ---------------------------------------------------------------------------
# 6. Qualitative comparison panels (>= 10 examples)
# ---------------------------------------------------------------------------
def select_showcase_examples(
    per_image: pd.DataFrame,
    *,
    n_per_stratum: int = 5,
    methods: Sequence[str] = ("proposed",),
) -> list[dict[str, Any]]:
    """Deterministically choose showcase images from the test-split metrics.

    For each illumination stratum, images are ranked by the SSIM gain of the
    proposed hybrid over the blurred baseline.  The selection keeps the
    largest gain, 2nd largest gain, largest loss, 2nd largest loss and the
    median-gain image.  This deliberately includes success, typical and
    failure cases instead of only flattering examples.  Selection uses only
    the *scores* of held-out images for reporting, never for tuning.
    """

    reference = methods[0]
    pivot = per_image.pivot(index="id", columns="method", values="ssim")
    meta = per_image.drop_duplicates("id").set_index("id")[["filename", "illumination"]]
    chosen: list[dict[str, Any]] = []
    for stratum in ("low", "normal"):
        ids = [fid for fid in pivot.index if meta.at[fid, "illumination"] == stratum]
        if not ids:
            continue
        delta = (pivot.loc[ids, reference] - pivot.loc[ids, "blur"]).sort_values(ascending=False)
        n = len(delta)
        k = min(n_per_stratum, n)
        if k == n:
            picked = list(delta.index)
        else:
            ordered_positions = [0, 1, n - 1, n - 2]
            picked = []
            for pos in ordered_positions:
                if len(picked) < k and delta.index[pos] not in picked:
                    picked.append(delta.index[pos])
            # Add the image(s) closest to the median gain if more are needed.
            median_positions = sorted(range(n), key=lambda p: abs(p - n // 2))
            for pos in median_positions:
                if len(picked) >= k:
                    break
                if delta.index[pos] not in picked:
                    picked.append(delta.index[pos])
            picked = picked[:k]
            picked.sort(key=lambda fid: -float(delta[fid]))
        for fid in picked:
            rank = int(np.where(delta.index == fid)[0][0]) + 1
            chosen.append(
                {
                    "id": fid,
                    "filename": meta.at[fid, "filename"],
                    "illumination": stratum,
                    "stratum_n": n,
                    "gain_rank": rank,
                    "delta_ssim": float(delta[fid]),
                    "ssim_gain_note": _gain_note(rank, n, k),
                }
            )
    return chosen


def _gain_note(rank: int, n: int, k: int) -> str:
    if rank == 1:
        return f"largest gain in stratum (rank 1/{n})"
    if rank == 2:
        return f"2nd largest gain in stratum (rank 2/{n})"
    if rank == n:
        return f"largest loss in stratum (rank {rank}/{n})"
    if rank == n - 1:
        return f"2nd largest loss in stratum (rank {rank}/{n})"
    if abs(rank - (n + 1) / 2) <= max(1, n // 10):
        return f"median-gain image in stratum (rank {rank}/{n})"
    return f"rank {rank}/{n} by proposed gain in stratum"


def render_comparison_panel(
    record: dict[str, Any],
    tuned_params: dict[str, dict[str, Any]],
    out_path: str | Path,
    *,
    index: int | None = None,
    total: int | None = None,
    ground_truth: str | None = None,
) -> Path:
    """Render one example plate: blurred input, all methods and the sharp reference."""

    blur, sharp = record["blur"], record["sharp"]
    reference = ReferenceStats.from_image(sharp)
    ncols = 4
    nrows = int(np.ceil(len(COMPARISON_METHODS) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(15.6, 2.55 * nrows + 0.95),
                             gridspec_kw={"wspace": 0.05, "hspace": 0.30})
    axes = np.atleast_1d(axes).ravel()
    cache: dict[str, np.ndarray] = {}
    for ax, method in zip(axes, COMPARISON_METHODS):
        if method == "blur":
            out, metrics = blur, reference.evaluate(blur)
        elif method == "sharp":
            out, metrics = sharp, None
        else:
            if method not in cache:
                cache[method] = apply_method(method, blur, tuned_params.get(method, {}))
            out = cache[method]
            metrics = reference.evaluate(out)
        ax.imshow(out, cmap="gray", vmin=0, vmax=255)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        if metrics is None:
            title = "Sharp reference (GT)"
            color = "#111827"
        else:
            name = "Blurred input (baseline)" if method == "blur" else SHORT_LABELS.get(method, method)
            title = f"{name}\nSSIM {metrics.ssim:.3f}  ·  PSNR {metrics.psnr:.2f} dB"
            color = "#16a34a" if method == "proposed" else ("#374151" if method == "blur" else "#111827")
        ax.set_title(title, fontsize=9.0, color=color, pad=4,
                     fontweight="bold" if method == "proposed" else "normal")
    header = "Qualitative comparison"
    if index is not None and total is not None:
        header = f"Example {index:02d}/{total:02d}"
    header += (
        f"  ·  {record['id']}  ·  {_condition_name(record['illumination'])}"
        f" (mean blur luminance {float(blur.mean()):.1f})"
    )
    if ground_truth:
        header += f"  ·  plate GT: {ground_truth}"
    fig.suptitle(header, fontsize=12.5, fontweight="bold", y=0.995)
    fig.text(
        0.5, 0.008,
        "Grayscale 8-bit images; SSIM/PSNR measured against the sharp reference (bottom-right tile). "
        "Green title = proposed GD-USM hybrid.",
        ha="center", fontsize=8.8, color="#4b5563",
    )
    fig.subplots_adjust(top=0.885, bottom=0.045, left=0.012, right=0.988)
    return _save(fig, out_path)


def render_all_examples(
    test_records: list[dict[str, Any]],
    per_image: pd.DataFrame,
    tuned_params: dict[str, dict[str, Any]],
    *,
    n_per_stratum: int = 5,
    examples_dir: str | Path = config.EXAMPLES_DIR,
    ground_truth: dict[str, str] | None = None,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Create ``comparison_01.png`` ... (>= 10 plates) plus an index table."""

    examples_dir = Path(examples_dir)
    examples_dir.mkdir(parents=True, exist_ok=True)
    ground_truth = ground_truth or {}
    by_id = {record["id"]: record for record in test_records}
    chosen = select_showcase_examples(per_image, n_per_stratum=n_per_stratum)
    total = len(chosen)
    rows: list[dict[str, Any]] = []
    for number, item in enumerate(chosen, start=1):
        record = by_id[item["id"]]
        filename = f"comparison_{number:02d}.png"
        render_comparison_panel(
            record, tuned_params, examples_dir / filename,
            index=number, total=total, ground_truth=ground_truth.get(item["id"]),
        )
        rows.append(
            {
                "example": number,
                "figure": f"figures/examples/{filename}",
                **item,
                "mean_blur_luminance": round(float(record["blur"].mean()), 2),
                "ocr_ground_truth": ground_truth.get(item["id"], ""),
            }
        )
        if verbose:
            print(
                f"  example {number:02d}/{total}: {item['id']} ({item['illumination']}, "
                f"proposed delta-SSIM {item['delta_ssim']:+.4f}, {item['ssim_gain_note']})",
                flush=True,
            )
    index = pd.DataFrame(rows)
    index.to_csv(examples_dir / "examples_index.csv", index=False)
    columns = [
        "example", "figure", "id", "illumination", "gain_rank", "stratum_n", "delta_ssim",
        "mean_blur_luminance", "ssim_gain_note",
    ]
    headers = {
        "example": "#", "figure": "Figure", "id": "Image ID", "illumination": "Stratum",
        "gain_rank": "Gain rank", "stratum_n": "Stratum n", "delta_ssim": "Proposed ΔSSIM",
        "mean_blur_luminance": "Mean blur luminance", "ssim_gain_note": "Selection rationale",
    }
    markdown = (
        "# Visual comparison examples (held-out test split, n = 180)\n\n"
        "Ten examples selected deterministically per stratum by the SSIM gain of the proposed hybrid over the "
        "blurred input: two largest gains, two largest losses and the median-gain image in each stratum.\n\n"
        + format_markdown_table(index, columns, headers, float_digits=4)
        + "\nEach figure shows the blurred input, all ten enhancement methods and the sharp reference with "
        "per-tile SSIM and PSNR.\n"
    )
    (examples_dir / "examples_index.md").write_text(markdown, encoding="utf-8")
    return rows


# ---------------------------------------------------------------------------
# 7. Local SSIM maps
# ---------------------------------------------------------------------------
def choose_ssim_map_example(per_image: pd.DataFrame, reference: str = "proposed") -> str:
    """Pick the low-light test image with median proposed SSIM gain."""

    pivot = per_image.pivot(index="id", columns="method", values="ssim")
    meta = per_image.drop_duplicates("id").set_index("id")["illumination"]
    low_ids = [fid for fid in pivot.index if meta.at[fid] == "low"]
    delta = (pivot.loc[low_ids, reference] - pivot.loc[low_ids, "blur"]).sort_values()
    ordered = delta.sort_values(ascending=False).index
    return str(ordered[len(ordered) // 2])


def plot_ssim_maps(
    record: dict[str, Any],
    tuned_params: dict[str, dict[str, Any]],
    out_path: str | Path = config.FIGURES_DIR / "fig07_ssim_maps.png",
    *,
    methods: Sequence[str] = _TILE_METHODS,
) -> Path:
    """Image tiles (top) and their local SSIM maps (bottom) for one example."""

    blur, sharp = record["blur"], record["sharp"]
    reference = ReferenceStats.from_image(sharp)
    ncols = len(methods)
    fig, axes = plt.subplots(2, ncols, figsize=(3.0 * ncols, 4.9),
                             gridspec_kw={"wspace": 0.05, "hspace": 0.30})
    image_axes, map_axes = axes
    for ax_img, ax_map, method in zip(image_axes, map_axes, methods):
        if method == "blur":
            out = blur
        elif method == "sharp":
            out = sharp
        else:
            out = apply_method(method, blur, tuned_params.get(method, {}))
        ax_img.imshow(out, cmap="gray", vmin=0, vmax=255)
        ax_img.set_xticks([])
        ax_img.set_yticks([])
        for spine in ax_img.spines.values():
            spine.set_visible(False)
        if method == "sharp":
            ax_img.set_title("Sharp reference\n(SSIM = 1 by definition)", fontsize=9.2, pad=4)
            local = np.ones_like(sharp, dtype=np.float64)
        else:
            metrics = reference.evaluate(out)
            name = "Blurred input" if method == "blur" else SHORT_LABELS.get(method, method)
            ax_img.set_title(f"{name}\nSSIM {metrics.ssim:.3f}  ·  PSNR {metrics.psnr:.2f} dB", fontsize=9.2, pad=4,
                             color="#16a34a" if method == "proposed" else "#111827",
                             fontweight="bold" if method == "proposed" else "normal")
            local = reference.ssim_map(out)
        image = ax_map.imshow(local, cmap="magma", vmin=-0.2, vmax=1.0)
        ax_map.set_xticks([])
        ax_map.set_yticks([])
        for spine in ax_map.spines.values():
            spine.set_visible(False)
        ax_map.set_xlabel("local SSIM map", fontsize=8.8, labelpad=3)
    fig.subplots_adjust(top=0.86, bottom=0.11, left=0.012, right=0.935)
    cax = fig.add_axes([0.95, 0.20, 0.011, 0.40])
    cbar = fig.colorbar(image, cax=cax, ticks=[-0.2, 0.0, 0.25, 0.5, 0.75, 1.0])
    cbar.set_label("local SSIM", fontsize=9.6, labelpad=8)
    cbar.ax.tick_params(labelsize=8.5)
    fig.suptitle(
        f"Where do the metrics come from? {record['id']} · {_condition_name(record['illumination'])} · "
        "local SSIM maps against the sharp reference",
        fontsize=12.5, fontweight="bold", y=0.98,
    )
    return _save(fig, out_path)


# ---------------------------------------------------------------------------
# 8. OCR figures
# ---------------------------------------------------------------------------
_OCR_ORDER = ["blur", "clahe", "gamma", "gaussian", "median", "unsharp", "wiener",
              "msr", "hist_eq", "clahe_unsharp", "proposed", "sharp"]


def plot_ocr_summary(
    ocr_summary: pd.DataFrame,
    out_path: str | Path = config.FIGURES_DIR / "fig08_ocr_summary.png",
    *,
    n_total: int | None = None,
    protocol: str | None = None,
) -> Path:
    """Coverage, exact-match rate and character error rate of OCR before/after enhancement."""

    summary = ocr_summary.set_index("method")
    methods = [m for m in _OCR_ORDER if m in summary.index]
    summary = summary.loc[methods]
    colors = [METHOD_COLORS.get(m, "#2563eb") for m in methods]
    x = np.arange(len(methods))
    tick_labels = ["Sharp GT" if m == "sharp" else SHORT_LABELS.get(m, m) for m in methods]
    n_label = f"n = {n_total} labelled test images" if n_total else f"n = {int(summary['n'].iloc[0])} labelled test images"

    fig, axes = plt.subplots(2, 3, figsize=(19.5, 9.6))

    # Row 1: overall detection coverage, exact-match rate and CER.
    overall_specs = [
        ("coverage", None, None,
         "(a) Detection coverage: share of images with any OCR text", "{:.2f}"),
        ("exact_match_rate", "exact_match_ci_low", "exact_match_ci_high",
         "(b) Exact plate match rate (95% bootstrap CI)", "{:.2f}"),
        ("mean_cer", "cer_ci_low", "cer_ci_high",
         "(c) Mean character error rate, CER (lower is better)", "{:.2f}"),
    ]
    for ax, (metric, low_col, high_col, title, fmt) in zip(axes[0], overall_specs):
        means = summary[metric].to_numpy(dtype=float)
        if low_col and high_col:
            half = 0.5 * (summary[high_col] - summary[low_col]).to_numpy(dtype=float)
        else:
            half = None
        bars = ax.bar(x, means, yerr=half, color=colors, alpha=0.92, width=0.72,
                      error_kw={"ecolor": "#111827", "capsize": 2.5, "lw": 1.0})
        for i, method in enumerate(methods):
            if method == "sharp":
                bars[i].set_hatch("//")
                bars[i].set_edgecolor("#111827")
        for xi, value in zip(x, means):
            ax.text(xi, value + 0.03, fmt.format(value), ha="center", va="bottom", fontsize=7.8)
        ax.set_xticks(x, tick_labels, rotation=35, ha="right")
        ax.set_ylim(0, 1.14)
        ax.set_title(title, fontsize=10.6)
        ax.grid(alpha=0.25, axis="y")

    # Row 2: the same three measures split by illumination proxy stratum.
    width = 0.38
    condition_specs = [
        ("coverage_low", "coverage_normal", "(d) Detection coverage by stratum"),
        ("exact_match_low", "exact_match_normal", "(e) Exact plate match rate by stratum"),
        ("cer_low", "cer_normal", "(f) Mean CER by stratum (lower is better)"),
    ]
    for ax, (low_col, normal_col, title) in zip(axes[1], condition_specs):
        ax.bar(x - width / 2, summary[low_col].to_numpy(dtype=float), width, color="#1d4ed8", alpha=0.9,
               label="low-light proxy (n=17)")
        ax.bar(x + width / 2, summary[normal_col].to_numpy(dtype=float), width, color="#f59e0b", alpha=0.9,
               label="normal-light proxy (n=19)")
        ax.set_xticks(x, tick_labels, rotation=35, ha="right")
        ax.set_ylim(0, 1.34)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_title(title, fontsize=10.6)
        ax.grid(alpha=0.25, axis="y")
        ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=8.4,
                  handlelength=1.3, columnspacing=1.0)
    fig.suptitle(
        f"OCR readability probe (RapidOCR, fixed front-end '{protocol or 'fixed'}'): {n_label}; "
        "bars compare against hand-verified plate transcriptions",
        fontsize=12.5, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _save(fig, out_path)


def _select_ocr_showcase(results: pd.DataFrame, n_examples: int = 3) -> list[str]:
    """Labelled images where the blurred input is misread but enhancement helps."""

    methods = set(results["method"])
    helpful = [m for m in ("gaussian", "proposed", "clahe", "gamma", "unsharp") if m in methods]
    scored: list[tuple[float, str]] = []
    for fid, part in results[~results["method"].isin(["blur", "sharp"])].groupby("id"):
        blur_row = results[(results["id"] == fid) & (results["method"] == "blur")]
        sharp_row = results[(results["id"] == fid) & (results["method"] == "sharp")]
        if blur_row.empty:
            continue
        blur = blur_row.iloc[0]
        if bool(blur["exact_match"]):
            continue
        by_method = part.set_index("method")
        any_exact = sum(1 for m in helpful if m in by_method.index and bool(by_method.at[m, "exact_match"]))
        proposed_ok = int("proposed" in by_method.index and bool(by_method.at["proposed", "exact_match"]))
        gaussian_ok = int("gaussian" in by_method.index and bool(by_method.at["gaussian", "exact_match"]))
        sharp_ok = int(not sharp_row.empty and bool(sharp_row.iloc[0]["exact_match"]))
        any_reading = int(part["recognised"].astype(bool).any())
        best_distance = int(part["edit_distance"].min())
        reduction = float(blur["edit_distance"] - best_distance)
        score = (
            3.0 * any_exact + 2.0 * sharp_ok + 1.5 * proposed_ok + 1.0 * gaussian_ok
            + 1.5 * any_reading + 0.5 * reduction
        )
        scored.append((score, fid))
    scored.sort(key=lambda item: (-item[0], item[1]))
    picked = [fid for _, fid in scored[:n_examples]]
    if len(picked) < n_examples:
        # Fallback: add labelled images with the largest edit-distance reduction.
        rest = []
        for fid, part in results[~results["method"].isin(["blur", "sharp"])].groupby("id"):
            if fid in picked:
                continue
            blur_row = results[(results["id"] == fid) & (results["method"] == "blur")]
            if blur_row.empty:
                continue
            blur = blur_row.iloc[0]
            reduction = float(blur["edit_distance"] - part["edit_distance"].min())
            rest.append((reduction, fid))
        rest.sort(key=lambda item: (-item[0], item[1]))
        for _, fid in rest:
            if len(picked) >= n_examples:
                break
            picked.append(fid)
    return picked


def plot_ocr_showcase(
    test_records: list[dict[str, Any]],
    tuned_params: dict[str, dict[str, Any]],
    ocr_results: pd.DataFrame,
    out_path: str | Path = config.FIGURES_DIR / "fig09_ocr_showcase.png",
    *,
    n_examples: int = 3,
    methods: Sequence[str] = ("blur", "clahe", "wiener", "proposed", "sharp"),
    seed: int = config.SEED,
) -> Path:
    """Qualitative OCR examples: plate tiles with the recognised text and ground truth."""

    by_id = {record["id"]: record for record in test_records}
    results = ocr_results[ocr_results["id"].isin(by_id)]
    picked = [fid for fid in _select_ocr_showcase(results, n_examples) if fid in by_id]
    if not picked:
        picked = list(dict.fromkeys(results["id"]))[:n_examples]
    methods = list(methods)
    nrows = len(picked)
    fig, axes = plt.subplots(nrows, len(methods), figsize=(3.05 * len(methods), 2.55 * nrows),
                             gridspec_kw={"wspace": 0.05, "hspace": 0.55})
    axes = np.atleast_2d(axes)
    for r, fid in enumerate(picked):
        record = by_id[fid]
        part = results[results["id"] == fid].set_index("method")
        label = str(part["label"].iloc[0])
        for c, method in enumerate(methods):
            ax = axes[r, c]
            if method == "blur":
                image = record["blur"]
            elif method == "sharp":
                image = record["sharp"]
            else:
                image = apply_method(method, record["blur"], tuned_params.get(method, {}))
            ax.imshow(image, cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            name = "Sharp GT" if method == "sharp" else ("Blur" if method == "blur" else SHORT_LABELS.get(method, method))
            if method in part.index:
                row = part.loc[method]
                text = str(row["text"]) if bool(row["recognised"]) else "(no text)"
                correct = bool(row["exact_match"])
                verdict = "correct" if correct else f"wrong, edit distance {int(row['edit_distance'])}"
                ax.set_title(f"{name} · {verdict}", fontsize=9.3, pad=4,
                             color="#15803d" if correct else "#b91c1c",
                             fontweight="bold" if method == "proposed" else "normal")
                ax.set_xlabel(f"OCR: {text}   (conf {float(row['confidence']):.2f})", fontsize=9.0, labelpad=4)
            else:
                ax.set_title(name, fontsize=9.3, pad=4)
        axes[r, 0].set_ylabel(f"{fid}\nGT: {label}", fontsize=10.0, labelpad=10, fontweight="bold")
    fig.suptitle(
        "OCR readability examples: recognised plate strings before and after enhancement "
        f"(ground truth from sharp reference; OCR protocol '{str(ocr_results['protocol'].iloc[0])}')",
        fontsize=12.5, fontweight="bold",
    )
    return _save(fig, out_path)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
def run_visualizations(
    *,
    manifest_path: str | Path = config.MANIFEST_PATH,
    tuned_params_path: str | Path = config.TUNED_PARAMS_PATH,
    include_ocr: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Regenerate every figure from the saved CSV outputs and frozen parameters."""

    manifest = load_manifest(manifest_path)
    tuned_params = load_tuned_params(tuned_params_path)
    per_image = pd.read_csv(config.METRICS_IMAGE_PATH)
    summary = pd.read_csv(config.METRICS_SUMMARY_PATH)
    by_condition = pd.read_csv(config.METRICS_CONDITION_PATH)

    outputs: dict[str, Any] = {}
    outputs["dataset_examples"] = plot_dataset_examples(manifest)
    outputs["intensity_analysis"] = plot_intensity_analysis(manifest)
    outputs["tuning_curves"] = plot_tuning_curves()
    outputs["overall_metrics"] = plot_overall_metrics(summary)
    outputs["condition_metrics"] = plot_condition_metrics(by_condition)
    outputs["per_image_winners"] = plot_per_image_winners(per_image)
    if verbose:
        print("Saved overview figures (dataset, tuning, metrics)", flush=True)

    from .preprocessing import load_split

    test_records = load_split(manifest, "test")
    label_map: dict[str, str] = {}
    if config.OCR_LABELS_PATH.is_file():
        labels = pd.read_csv(config.OCR_LABELS_PATH, comment="#", dtype=str)
        label_map = dict(zip(labels["id"], labels["label"]))

    outputs["examples"] = render_all_examples(
        test_records, per_image, tuned_params, ground_truth=label_map, verbose=verbose
    )
    by_id = {record["id"]: record for record in test_records}
    map_id = choose_ssim_map_example(per_image)
    outputs["ssim_maps"] = plot_ssim_maps(by_id[map_id], tuned_params)
    if verbose:
        print(f"Saved SSIM map figure for {map_id}", flush=True)

    if include_ocr and config.OCR_SUMMARY_PATH.is_file() and config.OCR_RESULTS_PATH.is_file():
        ocr_summary = pd.read_csv(config.OCR_SUMMARY_PATH)
        ocr_results = pd.read_csv(config.OCR_RESULTS_PATH)
        protocol = str(ocr_results["protocol"].iloc[0]) if "protocol" in ocr_results.columns else None
        outputs["ocr_summary"] = plot_ocr_summary(
            ocr_summary, n_total=int(ocr_results["id"].nunique()), protocol=protocol
        )
        outputs["ocr_showcase"] = plot_ocr_showcase(test_records, tuned_params, ocr_results)
        if verbose:
            print("Saved OCR figures", flush=True)
    return outputs


if __name__ == "__main__":  # pragma: no cover
    run_visualizations()
