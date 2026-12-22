"""Validation-only hyperparameter tuning.

Protocol (no test image is ever loaded here)
-------------------------------------------
1. Every single method is scored on the ``tune`` split for every parameter
   combination in its grid.
2. Candidates are ranked by mean SSIM (primary), then mean PSNR (higher),
   then mean MSE (lower).
3. The two hybrid methods are tuned in a second stage by recombining the
   top-ranked configurations of their component methods on the same ``tune``
   split.
4. The selected parameters and validation scores are written to
   ``configs/tuned_params.json`` and ``outputs/tuning_*.csv``.

The selected parameters are frozen before the ``test`` split is evaluated by
:mod:`lp_enhance.evaluation`.
"""

from __future__ import annotations

import itertools
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import pandas as pd

from . import config
from .methods import apply_method, motion_psf
from .metrics import ReferenceStats

# ---------------------------------------------------------------------------
# Search spaces
# ---------------------------------------------------------------------------


def _grid(**axes: Iterable[Any]) -> list[dict[str, Any]]:
    keys = list(axes)
    return [dict(zip(keys, values)) for values in itertools.product(*(axes[k] for k in keys))]


SINGLE_GRIDS: dict[str, list[dict[str, Any]]] = {
    "hist_eq": [{}],
    "clahe": _grid(clip_limit=[0.5, 0.75, 1.0, 1.5, 2.0, 3.0], tile_size=[4, 8, 16]),
    "gamma": _grid(gamma=[0.8, 0.85, 0.9, 0.95, 1.05, 1.1, 1.2]),
    "unsharp": _grid(
        amount=[0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5],
        sigma=[0.5, 0.8, 1.0, 1.5, 2.0],
        threshold=[0.0],
    ),
    # Motion lengths cover weak (2 px) up to realistic plate motion (37 px),
    # with a fan of orientations around the dominant horizontal direction.
    "wiener": _grid(
        length=[2.0, 5.0, 11.0, 15.0, 21.0, 25.0, 31.0, 37.0],
        angle=[-15.0, -7.5, 0.0, 7.5, 15.0],
        k=[0.003, 0.03, 0.1, 0.3],
    ),
    "gaussian": _grid(sigma=[0.5, 0.8, 1.0, 1.2, 1.5, 1.8, 2.0, 2.3, 2.6, 3.0]),
    "median": _grid(ksize=[3, 5, 7, 9]),
    "msr": [
        {
            "sigma_small": small,
            "sigma_mid": mid,
            "sigma_large": large,
            "std_scale": std_scale,
        }
        for (small, mid, large) in [(10.0, 40.0, 120.0), (15.0, 60.0, 180.0), (30.0, 100.0, 250.0)]
        for std_scale in [1.0, 1.15]
    ],
}

# Hybrid stage 2: the top-k CLAHE and Gaussian configurations from stage 1 are
# recombined with a compact unsharp grid, because the best sharpening strength
# depends on the preceding stage.
HYBRID_TOP_K = {"clahe": 3, "gaussian": 3}
HYBRID_USM_GRID: list[dict[str, Any]] = _grid(
    amount=[0.1, 0.25, 0.5, 0.75, 1.0],
    sigma=[0.5, 0.8, 1.5, 2.0],
    threshold=[0.0],
)

PARAM_KEYS_BY_METHOD: dict[str, list[str]] = {
    "hist_eq": [],
    "clahe": ["clip_limit", "tile_size"],
    "gamma": ["gamma"],
    "unsharp": ["amount", "sigma", "threshold"],
    "wiener": ["length", "angle", "k"],
    "gaussian": ["sigma"],
    "median": ["ksize"],
    "msr": ["sigma_small", "sigma_mid", "sigma_large", "std_scale"],
    "clahe_unsharp": ["clip_limit", "tile_size", "amount", "sigma", "threshold"],
    "proposed": ["sigma", "amount", "sigma_usm", "threshold"],
}


def params_to_json(params: dict[str, Any]) -> str:
    return json.dumps(params, sort_keys=True, separators=(",", ":"))


@dataclass
class _Score:
    mse: float = 0.0
    psnr: float = 0.0
    ssim: float = 0.0
    mae: float = 0.0

    def add(self, values: dict[str, float]) -> None:
        self.mse += values["mse"]
        self.psnr += values["psnr"]
        self.ssim += values["ssim"]
        self.mae += values["mae"]

    def mean(self, count: int) -> dict[str, float]:
        return {
            "val_mse": self.mse / count,
            "val_psnr": self.psnr / count,
            "val_ssim": self.ssim / count,
            "val_mae": self.mae / count,
        }


def _rank_key(row: dict[str, Any]) -> tuple[float, float, float]:
    # Higher SSIM, higher PSNR, lower MSE.
    return (row["val_ssim"], row["val_psnr"], -row["val_mse"])


def _sample_indices(records: list[dict[str, Any]], limit: int | None, seed: int) -> list[int]:
    if limit is None or limit >= len(records):
        return list(range(len(records)))
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(len(records), size=limit, replace=False).tolist())


# ---------------------------------------------------------------------------
# Generic scoring
# ---------------------------------------------------------------------------
def _reference_caches(records: list[dict[str, Any]]) -> list[ReferenceStats]:
    return [ReferenceStats.from_image(record["sharp"]) for record in records]


def score_method_config(
    method: str,
    params: dict[str, Any],
    records: list[dict[str, Any]],
    caches: list[ReferenceStats] | None = None,
) -> dict[str, float]:
    """Score one method configuration on the records (mean validation metrics)."""

    if caches is None:
        caches = _reference_caches(records)
    acc = _Score()
    for record, cache in zip(records, caches):
        out = apply_method(method, record["blur"], params)
        acc.add(cache.evaluate(out).as_dict())
    return acc.mean(len(records))


def score_blur_baseline(
    records: list[dict[str, Any]], caches: list[ReferenceStats] | None = None
) -> dict[str, float]:
    """Validation metrics of the unenhanced blurred input (reference point)."""

    if caches is None:
        caches = _reference_caches(records)
    acc = _Score()
    for record, cache in zip(records, caches):
        acc.add(cache.evaluate(record["blur"]).as_dict())
    return acc.mean(len(records))


def _rows_with_ranks(method: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = sorted(rows, key=_rank_key, reverse=True)
    for rank, row in enumerate(ordered, start=1):
        row["rank"] = rank
        row["selected"] = bool(rank == 1)
    return ordered


def tune_single_methods(
    records: list[dict[str, Any]],
    *,
    limit: int | None = None,
    seed: int = config.SEED,
    verbose: bool = True,
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    """Grid-search all single methods on the validation records.

    Returns ranked rows per method and a flat list of all tuning-result rows.
    """

    indices = _sample_indices(records, limit, seed)
    subset = [records[i] for i in indices]
    image_shape = subset[0]["blur"].shape
    if any(r["blur"].shape != image_shape for r in subset):
        raise ValueError("Fast Wiener tuning assumes a single common image shape")

    results: dict[str, list[dict[str, Any]]] = {}
    all_rows: list[dict[str, Any]] = []

    for method, grid in SINGLE_GRIDS.items():
        started = time.perf_counter()
        if verbose:
            print(f"  tuning {method:<8s} ({len(grid)} configs x {len(subset)} images)", flush=True)
        if method == "wiener":
            ranked = _tune_wiener(subset, grid, image_shape, verbose=verbose)
        else:
            caches = _reference_caches(subset)
            rows = []
            for params in grid:
                scored = score_method_config(method, params, subset, caches)
                rows.append({"method": method, **params, "params_json": params_to_json(params), **scored})
            ranked = _rows_with_ranks(method, rows)
        results[method] = ranked
        all_rows.extend(
            {
                "method": method,
                "rank": row["rank"],
                "selected": row["selected"],
                "params_json": row["params_json"],
                "val_mse": row["val_mse"],
                "val_psnr": row["val_psnr"],
                "val_ssim": row["val_ssim"],
                "val_mae": row["val_mae"],
            }
            for row in ranked
        )
        if verbose:
            best = ranked[0]
            print(
                f"    best: {best['params_json']} -> SSIM={best['val_ssim']:.4f}, "
                f"PSNR={best['val_psnr']:.2f} dB, MSE={best['val_mse']:.2f} "
                f"[{time.perf_counter() - started:.1f}s]",
                flush=True,
            )
    return results, all_rows


def _wiener_frequency_masks(
    image_shape: tuple[int, int], pad: int, grid: list[dict[str, Any]]
) -> list[np.ndarray]:
    """Precompute OpenCV-complex Wiener masks for one padded image shape."""

    padded_shape = (image_shape[0] + 2 * pad, image_shape[1] + 2 * pad)
    masks: list[np.ndarray] = []
    grouped: dict[tuple[float, float], tuple[np.ndarray, np.ndarray]] = {}

    for params in grid:
        key = (float(params["length"]), float(params["angle"]))
        if key not in grouped:
            psf = motion_psf(*key)
            kernel = np.zeros(padded_shape, dtype=np.float32)
            kh, kw = psf.shape
            kernel[:kh, :kw] = psf
            kernel = np.roll(kernel, shift=(-(kh // 2), -(kw // 2)), axis=(0, 1))
            h_fft = cv2.dft(kernel, flags=cv2.DFT_COMPLEX_OUTPUT)
            grouped[key] = (h_fft[..., 0].copy(), h_fft[..., 1].copy())
        hr, hi = grouped[key]
        k = float(params["k"])
        denominator = hr * hr + hi * hi + k
        # W = conj(H) / (|H|^2 + k), stored as a two-channel (real, imag) array.
        masks.append(np.dstack((hr / denominator, -hi / denominator)).astype(np.float32))
    return masks


def _tune_wiener(
    records: list[dict[str, Any]],
    grid: list[dict[str, Any]],
    image_shape: tuple[int, int],
    pad: int = 24,
    verbose: bool = False,
) -> list[dict[str, Any]]:
    """Fast equivalent of scoring the Wiener grid (input DFT computed once)."""

    masks = _wiener_frequency_masks(image_shape, pad, grid)
    padded_shape = (image_shape[0] + 2 * pad, image_shape[1] + 2 * pad)
    accum = [_Score() for _ in grid]
    caches = _reference_caches(records)
    report_every = max(1, len(records) // 6)
    product = np.empty((*padded_shape, 2), dtype=np.float32)

    for index, (record, cache) in enumerate(zip(records, caches), start=1):
        padded = cv2.copyMakeBorder(
            record["blur"].astype(np.float32),
            pad,
            pad,
            pad,
            pad,
            borderType=cv2.BORDER_REFLECT_101,
        )
        g_fft = cv2.dft(padded, flags=cv2.DFT_COMPLEX_OUTPUT)
        gr, gi = g_fft[..., 0], g_fft[..., 1]
        for j, mask in enumerate(masks):
            mr, mi = mask[..., 0], mask[..., 1]
            product[..., 0] = gr * mr - gi * mi
            product[..., 1] = gr * mi + gi * mr
            restored = cv2.idft(product, flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT)
            out = np.clip(np.rint(restored[pad:-pad, pad:-pad]), 0, 255).astype(np.uint8)
            accum[j].add(cache.evaluate(out).as_dict())
        if verbose and (index % report_every == 0 or index == len(records)):
            print(f"    Wiener FFT scoring: {index}/{len(records)} images", flush=True)

    rows = []
    for params, score in zip(grid, accum):
        rows.append(
            {
                **params,
                "params_json": params_to_json(params),
                **score.mean(len(records)),
            }
        )
    return _rows_with_ranks("wiener", rows)


# ---------------------------------------------------------------------------
# Hybrid tuning (stage 2)
# ---------------------------------------------------------------------------
def _top_configs(ranked: list[dict[str, Any]], key_names: list[str], top_k: int) -> list[dict[str, Any]]:
    """Return the top-k distinct parameter dictionaries for one method."""

    seen: set[str] = set()
    chosen: list[dict[str, Any]] = []
    for row in ranked:
        params = {key: row[key] for key in key_names}
        signature = params_to_json(params)
        if signature in seen:
            continue
        seen.add(signature)
        chosen.append(params)
        if len(chosen) >= top_k:
            break
    return chosen


def tune_hybrids(
    records: list[dict[str, Any]],
    single_results: dict[str, list[dict[str, Any]]],
    *,
    top_k: dict[str, int] | None = None,
    limit: int | None = None,
    seed: int = config.SEED,
    verbose: bool = True,
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    """Tune the two hybrids in a second validation-only stage.

    * ``clahe_unsharp``: top-k CLAHE configurations x a compact USM grid.
    * ``proposed`` (GD-USM): top-k Gaussian configurations x the same USM grid.

    The USM search is repeated inside each hybrid because the optimal amount
    and radius of sharpening depend on the preceding contrast/denoising stage.
    """

    top_k = top_k or HYBRID_TOP_K
    indices = _sample_indices(records, limit, seed)
    subset = [records[i] for i in indices]
    caches = _reference_caches(subset)

    clahe_candidates = _top_configs(
        single_results["clahe"], ["clip_limit", "tile_size"], top_k["clahe"]
    )
    gaussian_candidates = _top_configs(single_results["gaussian"], ["sigma"], top_k["gaussian"])
    usm_candidates = HYBRID_USM_GRID

    hybrids: dict[str, list[dict[str, Any]]] = {}
    all_rows: list[dict[str, Any]] = []

    # --- CLAHE + unsharp ---------------------------------------------------
    started = time.perf_counter()
    if verbose:
        print(
            f"  tuning clahe_unsharp ({len(clahe_candidates)}x{len(usm_candidates)} combos x {len(subset)} images)",
            flush=True,
        )
    rows = []
    for c_params, u_params in itertools.product(clahe_candidates, usm_candidates):
        params = {**c_params, **u_params}
        scored = score_method_config("clahe_unsharp", params, subset, caches)
        rows.append({"method": "clahe_unsharp", **params, "params_json": params_to_json(params), **scored})
    hybrids["clahe_unsharp"] = _rows_with_ranks("clahe_unsharp", rows)
    if verbose:
        best = hybrids["clahe_unsharp"][0]
        print(
            f"    best: {best['params_json']} -> SSIM={best['val_ssim']:.4f}, PSNR={best['val_psnr']:.2f} dB "
            f"[{time.perf_counter() - started:.1f}s]",
            flush=True,
        )

    # --- Proposed: Gaussian denoise -> unsharp edge restoration ------------
    started = time.perf_counter()
    if verbose:
        print(
            f"  tuning proposed ({len(gaussian_candidates)}x{len(usm_candidates)} combos x {len(subset)} images)",
            flush=True,
        )
    # Apply each Gaussian pre-filter once per image, then sweep the USM grid.
    denoised: dict[str, list[np.ndarray]] = {}
    for g_params in gaussian_candidates:
        denoised[params_to_json(g_params)] = [
            apply_method("gaussian", record["blur"], g_params) for record in subset
        ]

    rows = []
    for g_params, u_params in itertools.product(gaussian_candidates, usm_candidates):
        acc = _Score()
        for cache, denoised_img in zip(caches, denoised[params_to_json(g_params)]):
            out = apply_method("unsharp", denoised_img, u_params)
            acc.add(cache.evaluate(out).as_dict())
        params = {
            "sigma": g_params["sigma"],
            "amount": u_params["amount"],
            "sigma_usm": u_params["sigma"],
            "threshold": u_params["threshold"],
        }
        rows.append(
            {
                "method": "proposed",
                **params,
                "params_json": params_to_json(params),
                **acc.mean(len(subset)),
            }
        )
    hybrids["proposed"] = _rows_with_ranks("proposed", rows)
    if verbose:
        best = hybrids["proposed"][0]
        print(
            f"    best: {best['params_json']} -> SSIM={best['val_ssim']:.4f}, PSNR={best['val_psnr']:.2f} dB "
            f"[{time.perf_counter() - started:.1f}s]",
            flush=True,
        )

    for method, ranked in hybrids.items():
        all_rows.extend(
            {
                "method": method,
                "rank": row["rank"],
                "selected": row["selected"],
                "params_json": row["params_json"],
                "val_mse": row["val_mse"],
                "val_psnr": row["val_psnr"],
                "val_ssim": row["val_ssim"],
                "val_mae": row["val_mae"],
            }
            for row in ranked
        )
    return hybrids, all_rows


def run_tuning(
    tune_records: list[dict[str, Any]],
    *,
    limit: int | None = None,
    seed: int = config.SEED,
    save: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run the full validation-only tuning protocol and optionally persist it."""

    started = time.perf_counter()
    if verbose:
        print(
            f"Stage 1: tuning single methods on {len(tune_records)} validation images"
            + (f" (subsample limit={limit})" if limit else ""),
            flush=True,
        )
    single_results, rows = tune_single_methods(tune_records, limit=limit, seed=seed, verbose=verbose)

    if verbose:
        print("Stage 2: tuning hybrid combinations on validation images", flush=True)
    hybrid_results, hybrid_rows = tune_hybrids(
        tune_records, single_results, limit=limit, seed=seed, verbose=verbose
    )
    rows.extend(hybrid_rows)

    all_results = {**single_results, **hybrid_results}
    selected: dict[str, dict[str, Any]] = {}
    summary_rows: list[dict[str, Any]] = []
    for method in PARAM_KEYS_BY_METHOD:
        ranked = all_results[method]
        best = ranked[0]
        params = {key: best[key] for key in PARAM_KEYS_BY_METHOD[method]}
        selected[method] = {
            "params": params,
            "val_ssim": float(best["val_ssim"]),
            "val_psnr": float(best["val_psnr"]),
            "val_mse": float(best["val_mse"]),
            "val_mae": float(best["val_mae"]),
            "n_candidates": len(ranked),
        }
        summary_rows.append(
            {
                "method": method,
                "n_candidates": len(ranked),
                "selected_rank": 1,
                "params_json": params_to_json(params),
                **{k: float(best[k]) for k in ("val_mse", "val_psnr", "val_ssim", "val_mae")},
            }
        )

    # Validation score of the unenhanced blurred input (not a candidate).
    tune_subset = [tune_records[i] for i in _sample_indices(tune_records, limit, seed)]
    baseline = score_blur_baseline(tune_subset)

    payload: dict[str, Any] = {
        "protocol": {
            "selection_split": "tune",
            "selection_metric": "mean SSIM (tie-break: mean PSNR, then mean MSE)",
            "test_split_used_for_tuning": False,
            "seed": int(seed),
            "n_tune_images_available": len(tune_records),
            "n_tune_images_used": len(tune_subset),
            "hybrid_top_k": HYBRID_TOP_K,
            "search_space_sizes": {m: len(g) for m, g in SINGLE_GRIDS.items()},
            "elapsed_seconds": round(time.perf_counter() - started, 2),
        },
        "baseline_blur": {
            "val_ssim": float(baseline["val_ssim"]),
            "val_psnr": float(baseline["val_psnr"]),
            "val_mse": float(baseline["val_mse"]),
            "val_mae": float(baseline["val_mae"]),
        },
        "methods": selected,
    }

    if save:
        config.TUNED_PARAMS_PATH.parent.mkdir(parents=True, exist_ok=True)
        config.TUNED_PARAMS_PATH.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        results_df = pd.DataFrame(rows)
        results_df.to_csv(config.TUNING_RESULTS_PATH, index=False)
        summary_df = pd.DataFrame(summary_rows)
        summary_df.to_csv(config.TUNING_SUMMARY_PATH, index=False)
        if verbose:
            print(f"Saved {config.TUNED_PARAMS_PATH}")
            print(f"Saved {config.TUNING_RESULTS_PATH} ({len(results_df)} candidate rows)")
            print(f"Saved {config.TUNING_SUMMARY_PATH}")

    if verbose:
        print(f"Tuning finished in {time.perf_counter() - started:.1f}s")
        print(
            f"  {'blur':<14s} SSIM={baseline['val_ssim']:.4f} PSNR={baseline['val_psnr']:.2f} "
            f"(unenhanced baseline)"
        )
        for method, info in selected.items():
            print(
                f"  {method:<14s} SSIM={info['val_ssim']:.4f} PSNR={info['val_psnr']:.2f} "
                f"params={json.dumps(info['params'])}"
            )
    return payload


def load_tuned_params(path: str | Path = config.TUNED_PARAMS_PATH) -> dict[str, dict[str, Any]]:
    """Load the frozen per-method parameter dictionaries from JSON."""

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    methods = data["methods"]
    return {name: dict(info["params"]) for name, info in methods.items()}
