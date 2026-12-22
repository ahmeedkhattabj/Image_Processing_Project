"""Tests for the validation-only tuning utilities and protocol invariants."""

from __future__ import annotations

import json

import numpy as np
import pytest

from lp_enhance import tuning
from lp_enhance.tuning import (
    PARAM_KEYS_BY_METHOD,
    SINGLE_GRIDS,
    _rank_key,
    _rows_with_ranks,
    _sample_indices,
    _top_configs,
    load_tuned_params,
    params_to_json,
    run_tuning,
    score_method_config,
    tune_hybrids,
    tune_single_methods,
)


def test_search_spaces_cover_all_methods_and_parameters() -> None:
    assert set(SINGLE_GRIDS) == set(PARAM_KEYS_BY_METHOD) - {"clahe_unsharp", "proposed"}
    for method, grid in SINGLE_GRIDS.items():
        assert len(grid) >= 1
        expected = set(PARAM_KEYS_BY_METHOD[method])
        for params in grid:
            assert set(params) == expected, method
            assert params_to_json(params) == json.dumps(params, sort_keys=True, separators=(",", ":"))
    # A hyperparameter-free method (HE) is represented by one empty configuration.
    assert SINGLE_GRIDS["hist_eq"] == [{}]
    # No identity gamma=1.0 in the search grid: gamma=1.0 would be a no-op.
    assert all(p["gamma"] != 1.0 for p in SINGLE_GRIDS["gamma"])
    # The required techniques are all searched.
    for required in ("hist_eq", "clahe", "gamma", "unsharp", "wiener", "gaussian", "median"):
        assert required in SINGLE_GRIDS


def test_every_grid_configuration_runs_on_a_small_image(plate_pair) -> None:
    blur, _ = plate_pair
    small = blur[:48, :64]
    for method, grid in SINGLE_GRIDS.items():
        for params in grid[:3]:
            out = tuning.apply_method(method, small, params)
            assert out.shape == small.shape and out.dtype == np.uint8


def test_rank_key_and_ranking_order() -> None:
    rows = [
        {"name": "a", "val_ssim": 0.80, "val_psnr": 25.0, "val_mse": 400.0},
        {"name": "b", "val_ssim": 0.80, "val_psnr": 26.0, "val_mse": 410.0},
        {"name": "c", "val_ssim": 0.79, "val_psnr": 30.0, "val_mse": 300.0},
        {"name": "d", "val_ssim": 0.80, "val_psnr": 26.0, "val_mse": 390.0},
    ]
    ranked = _rows_with_ranks("toy", rows)
    assert [r["name"] for r in ranked] == ["d", "b", "a", "c"]
    assert [r["rank"] for r in ranked] == [1, 2, 3, 4]
    assert [r["selected"] for r in ranked] == [True, False, False, False]
    assert _rank_key(rows[0]) > _rank_key(rows[2])


def test_sample_indices_is_deterministic_and_sorted() -> None:
    records = [{"i": i} for i in range(50)]
    first = _sample_indices(records, 10, 42)
    second = _sample_indices(records, 10, 42)
    assert first == second == sorted(first)
    assert len(set(first)) == 10
    assert _sample_indices(records, None, 42) == list(range(50))
    assert _sample_indices(records, 100, 42) == list(range(50))


def test_top_configs_returns_distinct_configurations() -> None:
    ranked = [
        {"name": "a", "clip_limit": 1.0, "tile_size": 8},
        {"name": "b", "clip_limit": 1.0, "tile_size": 8},
        {"name": "c", "clip_limit": 2.0, "tile_size": 8},
        {"name": "d", "clip_limit": 3.0, "tile_size": 4},
    ]
    top = _top_configs(ranked, ["clip_limit", "tile_size"], 2)
    assert top == [{"clip_limit": 1.0, "tile_size": 8}, {"clip_limit": 2.0, "tile_size": 8}]


def test_score_method_config_uses_caches(plate_pair) -> None:
    blur, sharp = plate_pair
    records = [{"blur": blur, "sharp": sharp}] * 3
    caches = [tuning.ReferenceStats.from_image(sharp) for _ in records]
    without = score_method_config("gaussian", {"sigma": 1.0}, records)
    with_cache = score_method_config("gaussian", {"sigma": 1.0}, records, caches)
    assert without == pytest.approx(with_cache)
    assert without["val_mse"] > 0 and without["val_psnr"] > 0


@pytest.fixture()
def tiny_grids(monkeypatch):
    """Shrink the search grids so the full protocol runs in under a second."""

    monkeypatch.setattr(
        tuning,
        "SINGLE_GRIDS",
        {
            "hist_eq": [{}],
            "clahe": tuning._grid(clip_limit=[1.0, 2.0], tile_size=[8]),
            "gamma": tuning._grid(gamma=[0.9, 1.1]),
            "unsharp": tuning._grid(amount=[0.25, 1.0], sigma=[1.0], threshold=[0.0]),
            "wiener": tuning._grid(length=[3.0], angle=[0.0], k=[0.1]),
            "gaussian": tuning._grid(sigma=[1.0, 2.0]),
            "median": tuning._grid(ksize=[3, 5]),
            "msr": [{"sigma_small": 5.0, "sigma_mid": 15.0, "sigma_large": 40.0, "std_scale": 1.0}],
        },
    )
    monkeypatch.setattr(
        tuning,
        "HYBRID_USM_GRID",
        tuning._grid(amount=[0.25, 1.0], sigma=[1.0], threshold=[0.0]),
    )
    monkeypatch.setattr(tuning, "HYBRID_TOP_K", {"clahe": 2, "gaussian": 2})
    return tuning


def _small_records(plate_pair, n: int = 4):
    blur, sharp = plate_pair
    small_blur = blur[:32, :48].copy()
    small_sharp = sharp[:32, :48].copy()
    return [
        {
            "id": f"tune{i}",
            "filename": f"tune{i}.jpg",
            "illumination": "low" if i % 2 == 0 else "normal",
            "blur": np.roll(small_blur, i, axis=1),
            "sharp": np.roll(small_sharp, i, axis=1),
        }
        for i in range(n)
    ]


def test_full_tuning_protocol_with_tiny_grids(tiny_grids, plate_pair) -> None:
    records = _small_records(plate_pair, n=4)
    payload = run_tuning(records, save=False, verbose=False)
    protocol = payload["protocol"]
    assert protocol["selection_split"] == "tune"
    assert protocol["test_split_used_for_tuning"] is False
    assert protocol["n_tune_images_available"] == 4
    assert protocol["n_tune_images_used"] == 4
    assert protocol["seed"] == 42
    methods = payload["methods"]
    assert set(methods) == set(PARAM_KEYS_BY_METHOD)
    for method, info in methods.items():
        assert set(info["params"]) == set(PARAM_KEYS_BY_METHOD[method])
        assert info["val_ssim"] == info["val_ssim"]  # finite
        assert info["n_candidates"] >= 1
    # The proposed hybrid is whatever the joint validation search selected.
    assert methods["proposed"]["n_candidates"] == 4  # 2 Gaussian x 2 USM


def test_tune_single_and_hybrids_directly(tiny_grids, plate_pair) -> None:
    records = _small_records(plate_pair, n=4)
    single, rows = tune_single_methods(records, verbose=False)
    assert len(rows) == sum(len(tuning.SINGLE_GRIDS[m]) for m in tuning.SINGLE_GRIDS)
    assert all(row["selected"] for row in rows if row["rank"] == 1)
    hybrids, hybrid_rows = tune_hybrids(records, single, verbose=False)
    assert set(hybrids) == {"clahe_unsharp", "proposed"}
    assert len(hybrid_rows) == len(hybrids["clahe_unsharp"]) + len(hybrids["proposed"])
    # Best row is rank 1 and has the highest SSIM.
    best = hybrids["proposed"][0]
    assert best["rank"] == 1
    assert all(best["val_ssim"] >= row["val_ssim"] for row in hybrids["proposed"])


def test_load_tuned_params_roundtrip(tmp_path) -> None:
    payload = {
        "protocol": {"selection_split": "tune", "test_split_used_for_tuning": False},
        "methods": {"gamma": {"params": {"gamma": 0.95}, "val_ssim": 0.8}},
    }
    path = tmp_path / "tuned.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert load_tuned_params(path) == {"gamma": {"gamma": 0.95}}
