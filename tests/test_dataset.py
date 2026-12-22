"""Tests for dataset auditing, balanced subset selection and manifest I/O."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from lp_enhance.dataset import (
    audit_dataset,
    build_manifest,
    discover_pairs,
    load_manifest,
    materialize_subset,
    save_manifest,
    split_manifest,
    write_audit_json,
)


def _make_archive(root, n_low: int = 8, n_normal: int = 8, size=(90, 40)):
    """Create a tiny synthetic LPBlur-style archive with RGB JPEGs."""

    w, h = size
    blur_dir, sharp_dir = root / "blur", root / "sharp"
    blur_dir.mkdir(parents=True)
    sharp_dir.mkdir(parents=True)
    index = 0
    for level, count in ((20, n_low), (150, n_normal)):
        for _ in range(count):
            index += 1
            name = f"grab{index * 7}.jpg"
            xs = np.linspace(0, 1, w, dtype=np.float32)[None, :]
            ys = np.linspace(0, 1, h, dtype=np.float32)[:, None]
            ramp = xs * (0.5 + 0.5 * ys)
            blur = np.clip(level + ramp * 60, 0, 255).astype(np.uint8)
            sharp = np.clip(level + ramp * 120, 0, 255).astype(np.uint8)
            blur_rgb = np.dstack([blur, blur, blur])
            sharp_rgb = np.dstack([sharp, sharp, sharp])
            Image.fromarray(blur_rgb, mode="RGB").save(blur_dir / name, quality=95)
            Image.fromarray(sharp_rgb, mode="RGB").save(sharp_dir / name, quality=95)
    return blur_dir, sharp_dir


def test_discover_pairs_reports_unpaired_files(tmp_path) -> None:
    blur_dir, sharp_dir = _make_archive(tmp_path)
    (blur_dir / "grab999.jpg").write_bytes((blur_dir / "grab7.jpg").read_bytes())
    (sharp_dir / "grab888.jpg").write_bytes((sharp_dir / "grab7.jpg").read_bytes())
    common, blur_only, sharp_only = discover_pairs(blur_dir, sharp_dir)
    assert len(common) == 16
    assert common[0] == "grab7.jpg"
    assert blur_only == ["grab999.jpg"] and sharp_only == ["grab888.jpg"]
    with pytest.raises(FileNotFoundError):
        discover_pairs(tmp_path / "missing", sharp_dir)


def test_audit_dataset_counts_resolution_and_luminance(tmp_path) -> None:
    blur_dir, sharp_dir = _make_archive(tmp_path, n_low=6, n_normal=10, size=(90, 40))
    audit = audit_dataset(blur_dir, sharp_dir, low_light_threshold=50.0)
    assert audit["paired_images"] == 16
    assert audit["unpaired_blur_only"] == 0 and audit["unpaired_sharp_only"] == 0
    assert audit["resolution_counts"] == {"90x40": 32}
    assert audit["mode_counts"] == {"RGB": 32}
    assert audit["blur_luminance"]["min"] < 50 < audit["blur_luminance"]["max"]
    low_percent = audit["blur_luminance"]["low_light_proxy_percent"]
    assert 0 < low_percent < 100
    # JSON round-trip.
    out = tmp_path / "audit.json"
    write_audit_json(audit, out)
    assert json.loads(out.read_text(encoding="utf-8"))["paired_images"] == 16


def test_build_manifest_is_balanced_deterministic_and_disjoint(tmp_path) -> None:
    blur_dir, sharp_dir = _make_archive(tmp_path, n_low=8, n_normal=8)
    first = build_manifest(blur_dir, sharp_dir, n_total=8, seed=42, low_light_threshold=50.0, test_fraction=0.30)
    second = build_manifest(blur_dir, sharp_dir, n_total=8, seed=42, low_light_threshold=50.0, test_fraction=0.30)
    other_seed = build_manifest(blur_dir, sharp_dir, n_total=8, seed=7, low_light_threshold=50.0, test_fraction=0.30)

    assert len(first) == 8
    assert first["id"].tolist() == second["id"].tolist()
    assert first["split"].tolist() == second["split"].tolist()
    assert first["id"].nunique() == 8
    assert len(other_seed) == 8
    assert other_seed.groupby("illumination").size().to_dict() == {"low": 4, "normal": 4}
    # Balanced strata overall, and each stratum split independently.
    assert first.groupby("illumination").size().to_dict() == {"low": 4, "normal": 4}
    for _, part in first.groupby("illumination"):
        assert set(part["split"]) == {"tune", "test"}
        assert (part["split"] == "test").sum() == 1  # round(4 * 0.3) = 1
    # Split membership is disjoint by construction and covers the subset.
    tune_ids = set(split_manifest(first, "tune")["id"])
    test_ids = set(split_manifest(first, "test")["id"])
    assert tune_ids.isdisjoint(test_ids)
    assert tune_ids | test_ids == set(first["id"])
    # Statistics columns are filled and consistent with the grayscale formula.
    row = first.iloc[0]
    assert 0 <= row["mean_blur"] <= 255 and row["gradient_sharp"] >= 0
    assert row["height"] == 40 and row["width"] == 90


def test_build_manifest_validation(tmp_path) -> None:
    blur_dir, sharp_dir = _make_archive(tmp_path, n_low=2, n_normal=4)
    with pytest.raises(ValueError):
        build_manifest(blur_dir, sharp_dir, n_total=5)
    with pytest.raises(ValueError):
        build_manifest(blur_dir, sharp_dir, n_total=8, test_fraction=1.0)
    with pytest.raises(ValueError):
        # Only 2 low-light images exist, cannot fill 4 low-light slots.
        build_manifest(blur_dir, sharp_dir, n_total=8, seed=1)


def test_manifest_roundtrip_and_materialize(tmp_path) -> None:
    blur_dir, sharp_dir = _make_archive(tmp_path, n_low=4, n_normal=4)
    manifest = build_manifest(blur_dir, sharp_dir, n_total=4, seed=3)
    path = tmp_path / "manifest.csv"
    save_manifest(manifest, path, seed=3, low_light_threshold=50.0, n_pool_low=4, n_pool_normal=4)
    loaded = load_manifest(path)
    assert loaded["id"].tolist() == manifest["id"].tolist()
    assert loaded["split"].tolist() == manifest["split"].tolist()
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# LPBlur selected subset manifest")
    assert "# seed=3" in text and "# sampling_pool_low_light=4" in text

    out_dir = tmp_path / "subset"
    counts = materialize_subset(manifest, blur_dir, sharp_dir, out_dir)
    assert counts == {"blur": 4, "sharp": 4}
    for name in manifest["filename"]:
        assert (out_dir / "blur" / name).is_file() and (out_dir / "sharp" / name).is_file()

    with pytest.raises(ValueError):
        split_manifest(loaded, "train")


def test_project_manifest_has_expected_splits() -> None:
    from lp_enhance import config

    manifest = load_manifest(config.MANIFEST_PATH)
    assert len(manifest) == 600
    assert manifest["id"].is_unique
    assert manifest.groupby(["split", "illumination"]).size().to_dict() == {
        ("test", "low"): 90,
        ("test", "normal"): 90,
        ("tune", "low"): 210,
        ("tune", "normal"): 210,
    }
    assert set(manifest["illumination"]) == {"low", "normal"}
    assert ((manifest["mean_blur"] < 50) == (manifest["illumination"] == "low")).all()


def test_ocr_ground_truth_matches_manifest() -> None:
    from lp_enhance import config
    from lp_enhance.ocr import load_ground_truth, normalize_plate_text

    manifest = load_manifest(config.MANIFEST_PATH)
    test = manifest[manifest["split"] == "test"].set_index("id")
    labels = load_ground_truth()
    assert len(labels) == 36
    assert labels["id"].is_unique
    assert labels.groupby("illumination").size().to_dict() == {"low": 17, "normal": 19}
    for row in labels.itertuples(index=False):
        assert row.id in test.index
        assert test.at[row.id, "illumination"] == row.illumination
        assert row.label == normalize_plate_text(row.label)
        assert 7 <= len(row.label) <= 8
