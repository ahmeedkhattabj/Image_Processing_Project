"""Tests for grayscale conversion and full-reference metrics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from lp_enhance.grayscale import LUMA_WEIGHTS, rgb_to_gray
from lp_enhance.metrics import (
    ReferenceStats,
    bootstrap_ci,
    evaluate_image,
    image_statistics,
    mae,
    mean_ci,
    mse,
    psnr,
    ssim,
    ssim_map,
)


def test_luma_weights_are_bt601() -> None:
    assert LUMA_WEIGHTS == (0.299, 0.587, 0.114)


def test_rgb_to_gray_known_values() -> None:
    rgb = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255], [0, 0, 0]]], dtype=np.uint8)
    gray = rgb_to_gray(rgb)
    assert gray.shape == (1, 5)
    assert gray.dtype == np.uint8
    assert gray.tolist() == [[76, 150, 29, 255, 0]]


def test_rgb_to_gray_is_identical_for_blur_and_sharp_and_roundtrips_gray() -> None:
    rgb = np.array([[[10, 200, 30], [40, 50, 60]]], dtype=np.uint8)
    a, b = rgb_to_gray(rgb), rgb_to_gray(rgb.copy())
    assert np.array_equal(a, b)
    already_gray = np.array([[1, 2], [3, 4]], dtype=np.uint8)
    assert np.array_equal(rgb_to_gray(already_gray), already_gray)
    with pytest.raises(ValueError):
        rgb_to_gray(np.zeros((4, 4, 2), dtype=np.uint8))


def test_identity_metrics() -> None:
    image = np.arange(256, dtype=np.uint8).reshape(16, 16)
    assert mse(image, image) == 0.0
    assert mae(image, image) == 0.0
    assert math.isinf(psnr(image, image))
    assert ssim(image, image) == pytest.approx(1.0, abs=1e-12)
    result = evaluate_image(image, image)
    assert result.mse == 0.0 and result.mae == 0.0
    assert math.isinf(result.psnr)
    assert result.ssim == pytest.approx(1.0, abs=1e-12)


def test_known_mse_and_psnr() -> None:
    ref = np.zeros((4, 4), dtype=np.uint8)
    proc = np.full((4, 4), 10, dtype=np.uint8)
    assert mse(ref, proc) == 100.0
    assert mae(ref, proc) == 10.0
    assert psnr(ref, proc) == pytest.approx(10.0 * math.log10(255.0**2 / 100.0))
    assert psnr(ref, proc, data_range=255.0) == pytest.approx(psnr(ref, proc))


def test_ssim_symmetry_and_bounds(rng: np.random.Generator) -> None:
    a = rng.integers(0, 256, size=(64, 96), dtype=np.uint8)
    b = rng.integers(0, 256, size=(64, 96), dtype=np.uint8)
    ab, ba = ssim(a, b), ssim(b, a)
    assert ab == pytest.approx(ba, abs=1e-12)
    assert -1.0 <= ab <= 1.0
    assert ssim(a, a) == pytest.approx(1.0, abs=1e-12)
    assert ab < 0.5


def test_ssim_constant_images_and_contrast_change() -> None:
    flat = np.full((32, 32), 120, dtype=np.uint8)
    assert ssim(flat, flat) == pytest.approx(1.0, abs=1e-12)
    darker = np.clip(flat.astype(int) - 30, 0, 255).astype(np.uint8)
    # Both images are locally constant: SSIM compares luminance only.
    expected = (2 * 120 * 90 + (0.01 * 255) ** 2) / (120**2 + 90**2 + (0.01 * 255) ** 2)
    assert ssim(flat, darker) == pytest.approx(expected, rel=1e-10)


def test_ssim_map_shape_and_mean(rng: np.random.Generator) -> None:
    a = rng.integers(0, 256, size=(48, 70), dtype=np.uint8)
    b = rng.integers(0, 256, size=(48, 70), dtype=np.uint8)
    smap = ssim_map(a, b)
    assert smap.shape == a.shape
    assert smap.mean() == pytest.approx(ssim(a, b), abs=1e-12)


def test_reference_stats_matches_direct_functions(rng: np.random.Generator) -> None:
    ref = rng.integers(0, 256, size=(50, 80), dtype=np.uint8)
    proc = np.clip(ref.astype(int) + rng.integers(-20, 21, size=ref.shape), 0, 255).astype(np.uint8)
    stats = ReferenceStats.from_image(ref)
    fast = stats.evaluate(proc)
    direct = evaluate_image(ref, proc)
    assert fast.mse == pytest.approx(direct.mse, abs=1e-12)
    assert fast.mae == pytest.approx(direct.mae, abs=1e-12)
    assert fast.psnr == pytest.approx(direct.psnr, abs=1e-12)
    assert fast.ssim == pytest.approx(direct.ssim, abs=1e-12)


def test_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        mse(np.zeros((4, 4), dtype=np.uint8), np.zeros((4, 5), dtype=np.uint8))
    with pytest.raises(ValueError):
        ssim(np.zeros((4, 4), dtype=np.uint8), np.zeros((5, 4), dtype=np.uint8))


def test_image_statistics() -> None:
    image = np.zeros((10, 10), dtype=np.uint8)
    image[:, 5:] = 200
    stats = image_statistics(image)
    assert stats["mean"] == pytest.approx(100.0)
    assert stats["min"] == 0 and stats["max"] == 200
    assert stats["gradient_energy"] > 0


def test_intervals() -> None:
    values = np.array([1.0, 2.0, 3.0, 4.0])
    low, high = mean_ci(values)
    assert low < values.mean() < high
    b_low, b_high = bootstrap_ci(values, seed=0)
    assert b_low < values.mean() < b_high
    assert all(math.isnan(v) for v in bootstrap_ci([]))
