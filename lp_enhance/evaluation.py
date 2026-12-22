"""Held-out test-split evaluation of the frozen enhancement pipeline.

The test split is loaded only here and only after hyperparameters have been
selected on the validation (``tune``) split by :mod:`lp_enhance.tuning`.
For every test image this module records:

* full-reference metrics against the sharp reference: MSE, PSNR, SSIM and MAE,
* for the blurred baseline and for every tuned enhancement method,
* wall-clock processing time per image (method call only, excluding I/O).

It then aggregates overall results, results per illumination proxy stratum
(``low`` / ``normal``), paired improvements over the blurred baseline with
bootstrap confidence intervals, and pairwise comparisons of the proposed
hybrid against every other method.  Tables are written both as CSV and as
Markdown under ``outputs/`` and ``outputs/tables/``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from . import config
from .dataset import load_manifest, split_manifest
from .methods import DEFAULT_PARAMS, METHOD_LABELS, METHOD_ORDER, apply_method
from .metrics import ReferenceStats, bootstrap_ci, mean_ci
from .tuning import load_tuned_params

# Metric directions: True = higher is better.
HIGHER_IS_BETTER = {"mse": False, "psnr": True, "ssim": True, "mae": False}

# Compact column order used in the main paper-style table.
MAIN_COLUMNS = ["method", "label", "ssim_mean", "ssim_std", "psnr_mean", "psnr_std", "mse_mean", "mse_std", "mae_mean"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _ensure_frozen_protocol(tuned_params_path: str | Path) -> None:
    """Refuse to evaluate if tuning metadata indicates test-split leakage."""

    payload = json.loads(Path(tuned_params_path).read_text(encoding="utf-8"))
    protocol = payload.get("protocol", {})
    if protocol.get("test_split_used_for_tuning") is True:
        raise RuntimeError(
            "Tuning metadata reports that the test split was used for tuning; "
            "refusing to treat the test split as held-out. Re-run tuning first."
        )
    if protocol.get("selection_split") != "tune":
        raise RuntimeError("Tuned parameters were not selected on the 'tune' split.")


def _bootstrap_ci(values: np.ndarray, seed: int = config.SEED) -> tuple[float, float]:
    return bootstrap_ci(values, seed=seed)


def _method_params(
    method: str, tuned_params: dict[str, dict[str, Any]], override: dict[str, dict[str, Any]] | None = None
) -> dict[str, Any]:
    if override and method in override:
        return dict(override[method])
    if method in tuned_params:
        return dict(tuned_params[method])
    if method in DEFAULT_PARAMS:
        return dict(DEFAULT_PARAMS[method])
    return {}


# ---------------------------------------------------------------------------
# Per-image evaluation
# ---------------------------------------------------------------------------
def evaluate_records(
    records: list[dict[str, Any]],
    tuned_params: dict[str, dict[str, Any]],
    *,
    methods: Iterable[str] | None = None,
    override: dict[str, dict[str, Any]] | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Compute per-image metrics for the blurred baseline and every method.

    Parameters
    ----------
    records:
        Test records as returned by :func:`lp_enhance.preprocessing.load_split`.
    tuned_params:
        Frozen parameters loaded from ``configs/tuned_params.json``.
    methods:
        Enhancement methods to evaluate.  Defaults to every registered method
        in display order.  The blurred baseline is always included.
    override:
        Optional per-method parameter overrides (used by tests/ablation).
    """

    method_order = list(methods) if methods is not None else [m for m in METHOD_ORDER if m != "sharp"]
    if "blur" not in method_order:
        method_order = ["blur", *method_order]

    rows: list[dict[str, Any]] = []
    for index, record in enumerate(records, start=1):
        sharp = record["sharp"]
        blur = record["blur"]
        stats = ReferenceStats.from_image(sharp)
        blur_metrics = stats.evaluate(blur)
        row_base = {
            "id": record["id"],
            "filename": record["filename"],
            "split": record.get("split", "test"),
            "illumination": record["illumination"],
        }
        for method in method_order:
            if method == "blur":
                out = blur
                metrics = blur_metrics
                runtime_ms = 0.0
            else:
                params = _method_params(method, tuned_params, override)
                started = time.perf_counter()
                out = apply_method(method, blur, params)
                runtime_ms = (time.perf_counter() - started) * 1000.0
                metrics = stats.evaluate(out)
            rows.append(
                {
                    **row_base,
                    "method": method,
                    "label": METHOD_LABELS.get(method, method),
                    "mse": metrics.mse,
                    "psnr": metrics.psnr,
                    "ssim": metrics.ssim,
                    "mae": metrics.mae,
                    "runtime_ms": runtime_ms,
                    "delta_psnr_vs_blur": metrics.psnr - blur_metrics.psnr,
                    "delta_ssim_vs_blur": metrics.ssim - blur_metrics.ssim,
                    "mse_reduction_pct_vs_blur": 100.0
                    * (blur_metrics.mse - metrics.mse)
                    / max(blur_metrics.mse, 1e-12),
                }
            )
        if verbose and (index % 30 == 0 or index == len(records)):
            print(f"  evaluated {index}/{len(records)} test images", flush=True)

    frame = pd.DataFrame(rows)
    # Preserve display order and record the frozen parameters used per method.
    order = {name: i for i, name in enumerate(method_order)}
    frame["_order"] = frame["method"].map(order)
    frame = frame.sort_values(["id", "_order"]).drop(columns="_order").reset_index(drop=True)
    return frame


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def _aggregate_block(frame: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for keys, part in frame.groupby(group_cols, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row: dict[str, Any] = dict(zip(group_cols, keys))
        row["label"] = METHOD_LABELS.get(row.get("method", ""), row.get("method", ""))
        row["n"] = int(len(part))
        for metric in ("mse", "psnr", "ssim", "mae"):
            values = part[metric].to_numpy(dtype=float)
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            row[f"{metric}_median"] = float(np.median(values))
            low, high = mean_ci(values)
            row[f"{metric}_ci_low"] = low
            row[f"{metric}_ci_high"] = high
        for metric in ("psnr", "ssim"):
            values = part[f"delta_{metric}_vs_blur"].to_numpy(dtype=float)
            low, high = _bootstrap_ci(values)
            row[f"delta_{metric}_mean"] = float(values.mean())
            row[f"delta_{metric}_ci_low"] = low
            row[f"delta_{metric}_ci_high"] = high
            row[f"{metric}_win_rate"] = float(np.mean(values > 0))
        reductions = part["mse_reduction_pct_vs_blur"].to_numpy(dtype=float)
        low, high = _bootstrap_ci(reductions)
        row["mse_reduction_pct_mean"] = float(reductions.mean())
        row["mse_reduction_pct_ci_low"] = low
        row["mse_reduction_pct_ci_high"] = high
        row["mse_win_rate"] = float(np.mean(reductions > 0))
        row["runtime_ms_mean"] = float(part["runtime_ms"].mean())
        row["runtime_ms_std"] = float(part["runtime_ms"].std(ddof=1)) if len(part) > 1 else 0.0
        # Image-level "oracle" counts: how often a method is the best of all methods.
        rows.append(row)
    return pd.DataFrame(rows)


def summarise_overall(per_image: pd.DataFrame) -> pd.DataFrame:
    """Overall mean/std/median/CI per method plus improvement and win statistics."""

    summary = _aggregate_block(per_image, ["method"])
    order = {name: i for i, name in enumerate(METHOD_ORDER)}
    summary["_order"] = summary["method"].map(lambda m: order.get(m, len(order)))
    summary = summary.sort_values("_order").drop(columns="_order").reset_index(drop=True)

    # Overall rank by mean SSIM (baseline excluded); negative ranks for baseline.
    methods_only = summary[summary["method"] != "blur"].copy()
    methods_only = methods_only.sort_values("ssim_mean", ascending=False).reset_index(drop=True)
    rank = {method: i + 1 for i, method in enumerate(methods_only["method"])}
    summary["ssim_rank"] = summary["method"].map(rank).astype("Int64")
    return summary


def summarise_by_condition(per_image: pd.DataFrame) -> pd.DataFrame:
    """Same statistics within each illumination proxy stratum (low / normal)."""

    condition = _aggregate_block(per_image, ["method", "illumination"])
    order = {name: i for i, name in enumerate(METHOD_ORDER)}
    condition["_order"] = condition["method"].map(lambda m: order.get(m, len(order)))
    condition = condition.sort_values(["illumination", "_order"]).drop(columns="_order").reset_index(drop=True)
    return condition


def paired_improvements(per_image: pd.DataFrame) -> pd.DataFrame:
    """Paired improvements over the blurred baseline with bootstrap 95% CIs."""

    rows: list[dict[str, Any]] = []
    for method in [m for m in METHOD_ORDER if m in set(per_image["method"]) and m != "blur"]:
        part = per_image[per_image["method"] == method]
        d_ssim = part["delta_ssim_vs_blur"].to_numpy(dtype=float)
        d_psnr = part["delta_psnr_vs_blur"].to_numpy(dtype=float)
        red = part["mse_reduction_pct_vs_blur"].to_numpy(dtype=float)
        ssim_lo, ssim_hi = _bootstrap_ci(d_ssim)
        psnr_lo, psnr_hi = _bootstrap_ci(d_psnr)
        red_lo, red_hi = _bootstrap_ci(red)
        rows.append(
            {
                "method": method,
                "label": METHOD_LABELS.get(method, method),
                "n": int(len(part)),
                "delta_ssim_mean": float(d_ssim.mean()),
                "delta_ssim_ci_low": ssim_lo,
                "delta_ssim_ci_high": ssim_hi,
                "ssim_improved_pct": 100.0 * float(np.mean(d_ssim > 0)),
                "delta_psnr_mean": float(d_psnr.mean()),
                "delta_psnr_ci_low": psnr_lo,
                "delta_psnr_ci_high": psnr_hi,
                "psnr_improved_pct": 100.0 * float(np.mean(d_psnr > 0)),
                "mse_reduction_pct_mean": float(red.mean()),
                "mse_reduction_pct_ci_low": red_lo,
                "mse_reduction_pct_ci_high": red_hi,
                "mse_improved_pct": 100.0 * float(np.mean(red > 0)),
            }
        )
    return pd.DataFrame(rows)


def pairwise_against(per_image: pd.DataFrame, reference_method: str = "proposed") -> pd.DataFrame:
    """Paired comparison of ``reference_method`` against every other method."""

    pivot_ssim = per_image.pivot(index="id", columns="method", values="ssim")
    pivot_psnr = per_image.pivot(index="id", columns="method", values="psnr")
    if reference_method not in pivot_ssim.columns:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for method in [m for m in METHOD_ORDER if m in pivot_ssim.columns and m not in {"blur", reference_method}]:
        d_ssim = (pivot_ssim[reference_method] - pivot_ssim[method]).to_numpy(dtype=float)
        d_psnr = (pivot_psnr[reference_method] - pivot_psnr[method]).to_numpy(dtype=float)
        ssim_lo, ssim_hi = _bootstrap_ci(d_ssim)
        psnr_lo, psnr_hi = _bootstrap_ci(d_psnr)
        rows.append(
            {
                "reference_method": reference_method,
                "other_method": method,
                "other_label": METHOD_LABELS.get(method, method),
                "n": int(len(d_ssim)),
                "delta_ssim_mean": float(d_ssim.mean()),
                "delta_ssim_ci_low": ssim_lo,
                "delta_ssim_ci_high": ssim_hi,
                "ssim_reference_better_pct": 100.0 * float(np.mean(d_ssim > 0)),
                "ssim_other_better_pct": 100.0 * float(np.mean(d_ssim < 0)),
                "delta_psnr_mean": float(d_psnr.mean()),
                "delta_psnr_ci_low": psnr_lo,
                "delta_psnr_ci_high": psnr_hi,
            }
        )
    return pd.DataFrame(rows)


def per_image_winners(per_image: pd.DataFrame, metric: str = "ssim") -> dict[str, dict[str, Any]]:
    """For every image, which non-baseline method attains the best value."""

    higher = HIGHER_IS_BETTER[metric]
    methods = per_image[per_image["method"] != "blur"]
    grouped = methods.groupby("id")[metric].apply(list)
    best_by_id = {
        fid: (max(values) if higher else min(values)) for fid, values in grouped.items()
    }
    winners: dict[str, dict[str, Any]] = {}
    for method, part in methods.groupby("method"):
        lookup = dict(zip(part["id"], part[metric].to_numpy(dtype=float)))
        count = sum(
            1
            for fid, best_value in best_by_id.items()
            if np.isclose(lookup[fid], best_value, rtol=1e-12, atol=1e-12)
        )
        winners[method] = {"metric": metric, "wins": int(count), "n": int(len(part))}
    return winners


# ---------------------------------------------------------------------------
# Markdown formatting
# ---------------------------------------------------------------------------
def format_markdown_table(
    frame: pd.DataFrame, columns: list[str], headers: dict[str, str] | None = None, float_digits: int = 3
) -> str:
    """Render a compact GitHub-flavoured Markdown table."""

    headers = headers or {}
    lines = [
        "| " + " | ".join(headers.get(col, col) for col in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in frame[columns].itertuples(index=False):
        cells: list[str] = []
        for value in row:
            if value is None or (isinstance(value, float) and not np.isfinite(value)):
                cells.append("-")
            elif isinstance(value, (float, np.floating)):
                cells.append(f"{float(value):.{float_digits}f}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _main_table(summary: pd.DataFrame) -> pd.DataFrame:
    table = summary.copy()
    table["rank"] = table["ssim_rank"].apply(lambda value: "" if pd.isna(value) else str(int(value)))
    table["runtime_ms"] = table["runtime_ms_mean"]
    return table


def write_tables(
    summary: pd.DataFrame,
    by_condition: pd.DataFrame,
    improvements: pd.DataFrame,
    pairwise: pd.DataFrame,
    winners: dict[str, dict[str, Any]],
) -> None:
    """Write CSV and Markdown result tables under ``outputs/`` and ``outputs/tables/``."""

    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    main = _main_table(summary)
    main_columns = [
        "rank", "method", "label", "ssim_mean", "ssim_std", "psnr_mean", "psnr_std",
        "mse_mean", "mse_std", "mae_mean", "runtime_ms",
    ]
    main[[c for c in main_columns if c in main.columns]].to_csv(config.TABLES_DIR / "table_main_results.csv", index=False)
    headers = {
        "rank": "Rank", "method": "Method", "label": "Name", "ssim_mean": "SSIM mean", "ssim_std": "SSIM std",
        "psnr_mean": "PSNR mean (dB)", "psnr_std": "PSNR std", "mse_mean": "MSE mean", "mse_std": "MSE std",
        "mae_mean": "MAE mean", "runtime_ms": "Time (ms/img)",
    }
    main_md = (
        "# Table 1. Overall test-split results (n = 180; higher SSIM/PSNR, lower MSE/MAE is better)\n\n"
        + format_markdown_table(main, main_columns, headers, float_digits=3)
        + "\nRank is by mean SSIM among the enhancement methods (blurred input is the baseline, not ranked).\n"
    )
    (config.TABLES_DIR / "table_main_results.md").write_text(main_md, encoding="utf-8")

    cond_columns = [
        "illumination", "method", "label", "n", "ssim_mean", "psnr_mean", "mse_mean", "mae_mean",
        "delta_psnr_mean", "delta_ssim_mean",
    ]
    by_condition[[c for c in cond_columns if c in by_condition.columns]].to_csv(
        config.TABLES_DIR / "table_by_condition.csv", index=False
    )
    cond_headers = {
        "illumination": "Stratum", "method": "Method", "label": "Name", "n": "n", "ssim_mean": "SSIM mean",
        "psnr_mean": "PSNR mean (dB)", "mse_mean": "MSE mean", "mae_mean": "MAE mean",
        "delta_psnr_mean": "ΔPSNR vs blur", "delta_ssim_mean": "ΔSSIM vs blur",
    }
    cond_md = (
        "# Table 2. Test-split results by illumination proxy stratum\n\n"
        "`low` = mean blurred-image luminance < 50/255, `normal` otherwise (balanced 50/50 selection; "
        "the test split contains 90 images per stratum).\n\n"
        + format_markdown_table(by_condition, cond_columns, cond_headers, float_digits=3)
        + "\nΔPSNR/ΔSSIM are paired mean differences against the blurred input of the same image.\n"
    )
    (config.TABLES_DIR / "table_by_condition.md").write_text(cond_md, encoding="utf-8")

    improvements.to_csv(config.TABLES_DIR / "paired_improvements_vs_blur.csv", index=False)
    imp_columns = [
        "method", "label", "delta_ssim_mean", "delta_ssim_ci_low", "delta_ssim_ci_high", "ssim_improved_pct",
        "delta_psnr_mean", "delta_psnr_ci_low", "delta_psnr_ci_high", "psnr_improved_pct",
        "mse_reduction_pct_mean", "mse_reduction_pct_ci_low", "mse_reduction_pct_ci_high", "mse_improved_pct",
    ]
    imp_headers = {
        "method": "Method", "label": "Name", "delta_ssim_mean": "ΔSSIM", "delta_ssim_ci_low": "CI low",
        "delta_ssim_ci_high": "CI high", "ssim_improved_pct": "SSIM better (%)", "delta_psnr_mean": "ΔPSNR (dB)",
        "delta_psnr_ci_low": "CI low", "delta_psnr_ci_high": "CI high", "psnr_improved_pct": "PSNR better (%)",
        "mse_reduction_pct_mean": "MSE reduction (%)", "mse_reduction_pct_ci_low": "CI low",
        "mse_reduction_pct_ci_high": "CI high", "mse_improved_pct": "MSE better (%)",
    }
    imp_md = (
        "# Table 3. Paired improvements over the blurred baseline (95% bootstrap CI, 4000 resamples)\n\n"
        + format_markdown_table(improvements, imp_columns, imp_headers, float_digits=4)
        + "\n"
    )
    (config.TABLES_DIR / "table_paired_improvements_vs_blur.md").write_text(imp_md, encoding="utf-8")

    if not pairwise.empty:
        pairwise.to_csv(config.TABLES_DIR / "pairwise_vs_proposed.csv", index=False)
        pair_columns = [
            "other_method", "other_label", "delta_ssim_mean", "delta_ssim_ci_low", "delta_ssim_ci_high",
            "ssim_reference_better_pct", "delta_psnr_mean", "delta_psnr_ci_low", "delta_psnr_ci_high",
        ]
        pair_headers = {
            "other_method": "Other method", "other_label": "Name", "delta_ssim_mean": "ΔSSIM (proposed − other)",
            "delta_ssim_ci_low": "CI low", "delta_ssim_ci_high": "CI high",
            "ssim_reference_better_pct": "Proposed better (%)", "delta_psnr_mean": "ΔPSNR (dB)",
            "delta_psnr_ci_low": "CI low", "delta_psnr_ci_high": "CI high",
        }
        pair_md = (
            "# Table 4. Paired comparison: proposed GD-USM hybrid vs every other method\n\n"
            + format_markdown_table(pairwise, pair_columns, pair_headers, float_digits=4)
            + "\nPositive ΔSSIM/ΔPSNR means the proposed hybrid scores higher on average; "
            "“Proposed better (%)” is the share of test images on which it has the higher SSIM.\n"
        )
        (config.TABLES_DIR / "table_pairwise_vs_proposed.md").write_text(pair_md, encoding="utf-8")

    # ``winners`` may be either {metric: {method: info}} (as returned by
    # run_evaluation) or {method: info} for a single metric.
    flat: list[dict[str, Any]] = []
    if winners and all(isinstance(value, dict) and "wins" in value for value in winners.values()):
        for method, info in winners.items():
            flat.append({"metric": info.get("metric", "ssim"), "method": method, **info})
    else:
        for metric, per_method in winners.items():
            for method, info in per_method.items():
                flat.append({"metric": metric, "method": method, **info})
    winner_rows = [
        {"metric": info["metric"], "method": info["method"], "label": METHOD_LABELS.get(info["method"], info["method"]),
         "wins": info["wins"], "n": info["n"], "win_pct": round(100.0 * info["wins"] / max(info["n"], 1), 2)}
        for info in flat
    ]
    pd.DataFrame(winner_rows).to_csv(config.TABLES_DIR / "per_image_winners.csv", index=False)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def run_evaluation(
    *,
    manifest_path: str | Path = config.MANIFEST_PATH,
    tuned_params_path: str | Path = config.TUNED_PARAMS_PATH,
    methods: Iterable[str] | None = None,
    save: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Evaluate the frozen pipeline on the held-out test split.

    Returns a dictionary with ``per_image``, ``summary``, ``by_condition``,
    ``improvements``, ``pairwise`` and ``winners`` entries.
    """

    _ensure_frozen_protocol(tuned_params_path)
    tuned_params = load_tuned_params(tuned_params_path)
    manifest = load_manifest(manifest_path)
    test_meta = split_manifest(manifest, "test")

    # Lazy import avoids a circular import at module load time.
    from .preprocessing import load_split

    records = load_split(manifest, "test")
    for record, row in zip(records, test_meta.itertuples(index=False)):
        record["split"] = "test"
        if record["id"] != row.id:
            raise RuntimeError("Test record order does not match the manifest")

    if verbose:
        print(
            f"Evaluating {len(records)} held-out test images "
            f"({int((test_meta['illumination'] == 'low').sum())} low-light proxy, "
            f"{int((test_meta['illumination'] == 'normal').sum())} normal-light proxy)",
            flush=True,
        )
    per_image = evaluate_records(records, tuned_params, methods=methods, verbose=verbose)
    summary = summarise_overall(per_image)
    by_condition = summarise_by_condition(per_image)
    improvements = paired_improvements(per_image)
    pairwise = pairwise_against(per_image, "proposed")
    winners = {metric: per_image_winners(per_image, metric) for metric in ("ssim", "psnr")}

    if save:
        config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        per_image.to_csv(config.METRICS_IMAGE_PATH, index=False)
        summary.to_csv(config.METRICS_SUMMARY_PATH, index=False)
        by_condition.to_csv(config.METRICS_CONDITION_PATH, index=False)
        write_tables(summary, by_condition, improvements, pairwise, winners)
        if verbose:
            print(f"Saved {config.METRICS_IMAGE_PATH} ({len(per_image)} rows)")
            print(f"Saved {config.METRICS_SUMMARY_PATH}")
            print(f"Saved {config.METRICS_CONDITION_PATH}")
            print(f"Saved tables under {config.TABLES_DIR}")

    return {
        "per_image": per_image,
        "summary": summary,
        "by_condition": by_condition,
        "improvements": improvements,
        "pairwise": pairwise,
        "winners": winners,
        "n_test": len(records),
    }
