"""Tests for test-split evaluation, aggregation, comparisons and tables."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from lp_enhance import evaluation
from lp_enhance.methods import DEFAULT_PARAMS
from lp_enhance.metrics import evaluate_image


def test_evaluate_records_counts_and_metric_consistency(synthetic_records) -> None:
    methods = ["gaussian", "gamma", "clahe", "proposed"]
    params = {m: DEFAULT_PARAMS[m] for m in methods}
    frame = evaluation.evaluate_records(synthetic_records, params, methods=methods, verbose=False)
    # Baseline + one row per requested method for every record.
    assert len(frame) == len(synthetic_records) * (1 + len(methods))
    assert set(frame["method"]) == {"blur", *methods}
    assert set(frame["id"]) == {r["id"] for r in synthetic_records}
    assert frame.groupby("method")["id"].nunique().eq(len(synthetic_records)).all()

    # Baseline metrics equal direct metric computation on the test set.
    record = synthetic_records[0]
    blur_row = frame[(frame["id"] == record["id"]) & (frame["method"] == "blur")].iloc[0]
    direct = evaluate_image(record["sharp"], record["blur"])
    assert blur_row["mse"] == pytest.approx(direct.mse)
    assert blur_row["psnr"] == pytest.approx(direct.psnr)
    assert blur_row["ssim"] == pytest.approx(direct.ssim)
    assert blur_row["mae"] == pytest.approx(direct.mae)
    assert blur_row["delta_ssim_vs_blur"] == 0.0 and blur_row["delta_psnr_vs_blur"] == 0.0
    assert blur_row["mse_reduction_pct_vs_blur"] == 0.0

    # Baseline rows have zero runtime; method runtimes are non-negative and finite.
    assert (frame.loc[frame["method"] == "blur", "runtime_ms"] == 0.0).all()
    improved = frame[frame["method"] != "blur"]
    assert (improved["runtime_ms"] > 0.0).all()
    assert np.isfinite(improved["delta_ssim_vs_blur"]).all()
    assert np.isfinite(improved["delta_psnr_vs_blur"]).all()
    # delta columns are internally consistent.
    merged = frame.merge(frame[frame["method"] == "blur"][["id", "psnr", "ssim", "mse"]], on="id", suffixes=("", "_base"))
    assert np.allclose(merged["delta_psnr_vs_blur"], merged["psnr"] - merged["psnr_base"])
    assert np.allclose(merged["delta_ssim_vs_blur"], merged["ssim"] - merged["ssim_base"])
    expected_reduction = 100.0 * (merged["mse_base"] - merged["mse"]) / merged["mse_base"]
    assert np.allclose(merged["mse_reduction_pct_vs_blur"], expected_reduction)


def test_override_parameters_change_results(synthetic_records) -> None:
    baseline = evaluation.evaluate_records(synthetic_records[:2], {"gamma": {"gamma": 0.95}}, methods=["gamma"], verbose=False)
    override = evaluation.evaluate_records(
        synthetic_records[:2], {"gamma": {"gamma": 0.95}}, methods=["gamma"], override={"gamma": {"gamma": 1.5}}, verbose=False
    )
    gamma_base = baseline[baseline["method"] == "gamma"]["mse"].mean()
    gamma_override = override[override["method"] == "gamma"]["mse"].mean()
    assert gamma_base != pytest.approx(gamma_override)


@pytest.fixture()
def toy_per_image() -> pd.DataFrame:
    """Small synthetic per-image metric table used by aggregation tests."""

    rng = np.random.default_rng(0)
    rows = []
    ids = ["a", "b", "c", "d"]
    for i, fid in enumerate(ids):
        blur_ssim, blur_psnr, blur_mse = 0.50 + 0.02 * i, 20.0 + i, 500.0 - 20 * i
        rows.append(
            {
                "id": fid, "filename": fid + ".jpg", "split": "test",
                "illumination": "low" if i < 2 else "normal", "method": "blur",
                "label": "Blur", "mse": blur_mse, "psnr": blur_psnr, "ssim": blur_ssim, "mae": 10.0,
                "runtime_ms": 0.0, "delta_psnr_vs_blur": 0.0, "delta_ssim_vs_blur": 0.0,
                "mse_reduction_pct_vs_blur": 0.0,
            }
        )
        for offset, method in enumerate(["clahe", "gamma", "gaussian"]):
            gain_ssim = 0.05 * (offset + 1) + rng.normal(0, 0.002)
            gain_psnr = 1.0 * (offset + 1) + rng.normal(0, 0.05)
            mse_red = 100.0 * (1.0 - 1.0 / (1.0 + 0.25 * (offset + 1)))
            rows.append(
                {
                    "id": fid, "filename": fid + ".jpg", "split": "test",
                    "illumination": "low" if i < 2 else "normal", "method": method,
                    "label": method.title(), "mse": blur_mse * (1.0 - mse_red / 100.0),
                    "psnr": blur_psnr + gain_psnr, "ssim": blur_ssim + gain_ssim, "mae": 9.0 - offset,
                    "runtime_ms": 1.0 + offset, "delta_psnr_vs_blur": gain_psnr,
                    "delta_ssim_vs_blur": gain_ssim, "mse_reduction_pct_vs_blur": mse_red,
                }
            )
    return pd.DataFrame(rows)


def test_summaries_and_ranks(toy_per_image) -> None:
    summary = evaluation.summarise_overall(toy_per_image)
    # Display order follows METHOD_ORDER (clahe, gamma, gaussian ...), not alphabet.
    assert list(summary["method"]) == ["blur", "clahe", "gamma", "gaussian"]
    assert summary["n"].eq(4).all()
    blur = summary.set_index("method").loc["blur"]
    assert pd.isna(blur["ssim_rank"])
    # gaussian has the largest SSIM gain -> rank 1, gamma rank 2, clahe rank 3.
    ranks = {
        method: (None if pd.isna(value) else int(value))
        for method, value in summary.set_index("method")["ssim_rank"].items()
    }
    assert ranks == {"blur": None, "clahe": 3, "gamma": 2, "gaussian": 1}
    clahe = summary.set_index("method").loc["clahe"]
    expected = toy_per_image[toy_per_image["method"] == "clahe"]["ssim"].mean()
    assert clahe["ssim_mean"] == pytest.approx(expected)
    assert clahe["ssim_ci_low"] < clahe["ssim_mean"] < clahe["ssim_ci_high"]
    assert clahe["ssim_win_rate"] == 1.0 and clahe["psnr_win_rate"] == 1.0
    assert clahe["mse_win_rate"] == 1.0

    by_cond = evaluation.summarise_by_condition(toy_per_image)
    assert set(by_cond["illumination"]) == {"low", "normal"}
    assert (by_cond["n"] == 2).all()
    assert set(by_cond["method"]) == {"blur", "clahe", "gamma", "gaussian"}


def test_paired_improvements_and_pairwise(toy_per_image) -> None:
    imp = evaluation.paired_improvements(toy_per_image)
    assert list(imp["method"]) == ["clahe", "gamma", "gaussian"]
    gaussian = imp.set_index("method").loc["gaussian"]
    assert gaussian["delta_ssim_mean"] > 0.14
    assert gaussian["delta_ssim_ci_low"] <= gaussian["delta_ssim_mean"] <= gaussian["delta_ssim_ci_high"]
    assert gaussian["ssim_improved_pct"] == 100.0
    assert gaussian["mse_reduction_pct_mean"] > 0

    pairwise = evaluation.pairwise_against(toy_per_image, "gaussian")
    assert len(pairwise) == 2
    row = pairwise.set_index("other_method").loc["clahe"]
    assert row["delta_ssim_mean"] > 0
    assert row["ssim_reference_better_pct"] == 100.0
    assert evaluation.pairwise_against(toy_per_image, "missing").empty


def test_per_image_winners(toy_per_image) -> None:
    winners = evaluation.per_image_winners(toy_per_image, "ssim")
    assert winners["gaussian"]["wins"] == 4
    assert winners["clahe"]["wins"] == 0
    assert all(info["n"] == 4 for info in winners.values())


def test_markdown_table_formatting() -> None:
    frame = pd.DataFrame(
        [{"method": "gamma", "ssim": 0.91234, "psnr": float("inf"), "note": None}]
    )
    text = evaluation.format_markdown_table(
        frame, ["method", "ssim", "psnr", "note"], {"ssim": "SSIM"}, float_digits=2
    )
    lines = text.strip().splitlines()
    assert lines[0] == "| method | SSIM | psnr | note |"
    assert lines[1] == "| --- | --- | --- | --- |"
    assert lines[2] == "| gamma | 0.91 | - | - |"


def test_write_tables_creates_files(tmp_path, monkeypatch, toy_per_image) -> None:
    monkeypatch.setattr(evaluation.config, "TABLES_DIR", tmp_path)
    summary = evaluation.summarise_overall(toy_per_image)
    by_cond = evaluation.summarise_by_condition(toy_per_image)
    imp = evaluation.paired_improvements(toy_per_image)
    pairwise = evaluation.pairwise_against(toy_per_image, "gaussian")
    winners = {"ssim": {"gaussian": {"metric": "ssim", "wins": 4, "n": 4}}}
    evaluation.write_tables(summary, by_cond, imp, pairwise, winners)
    for name in (
        "table_main_results.csv", "table_main_results.md", "table_by_condition.csv",
        "table_by_condition.md", "paired_improvements_vs_blur.csv",
        "table_paired_improvements_vs_blur.md", "pairwise_vs_proposed.csv",
        "table_pairwise_vs_proposed.md", "per_image_winners.csv",
    ):
        assert (tmp_path / name).is_file(), name
    assert "Table 1" in (tmp_path / "table_main_results.md").read_text(encoding="utf-8")


def test_ensure_frozen_protocol(tmp_path) -> None:
    good = {"protocol": {"selection_split": "tune", "test_split_used_for_tuning": False}}
    path = tmp_path / "good.json"
    path.write_text(json.dumps(good), encoding="utf-8")
    evaluation._ensure_frozen_protocol(path)

    bad = {"protocol": {"selection_split": "tune", "test_split_used_for_tuning": True}}
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(RuntimeError):
        evaluation._ensure_frozen_protocol(bad_path)

    wrong_split = {"protocol": {"selection_split": "test", "test_split_used_for_tuning": False}}
    wrong_path = tmp_path / "wrong.json"
    wrong_path.write_text(json.dumps(wrong_split), encoding="utf-8")
    with pytest.raises(RuntimeError):
        evaluation._ensure_frozen_protocol(wrong_path)


def test_project_tuned_params_are_frozen_and_complete() -> None:
    from lp_enhance import config
    from lp_enhance.evaluation import _ensure_frozen_protocol
    from lp_enhance.methods import METHOD_REGISTRY
    from lp_enhance.tuning import PARAM_KEYS_BY_METHOD

    if not config.TUNED_PARAMS_PATH.is_file():  # pragma: no cover - before tuning has run
        pytest.skip("tuned parameters not generated yet")
    _ensure_frozen_protocol(config.TUNED_PARAMS_PATH)
    payload = json.loads(config.TUNED_PARAMS_PATH.read_text(encoding="utf-8"))
    assert payload["protocol"]["selection_split"] == "tune"
    assert payload["protocol"]["test_split_used_for_tuning"] is False
    assert payload["protocol"]["n_tune_images_used"] == 420
    assert set(payload["methods"]) == set(METHOD_REGISTRY)
    for method, info in payload["methods"].items():
        assert set(info["params"]) == set(PARAM_KEYS_BY_METHOD[method])
        assert math.isfinite(info["val_ssim"]) and math.isfinite(info["val_psnr"])
