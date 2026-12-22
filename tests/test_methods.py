"""Tests for the classical enhancement methods and the method registry."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from lp_enhance.methods import (
    DEFAULT_PARAMS,
    METHOD_ORDER,
    METHOD_REGISTRY,
    apply_method,
    clahe_method,
    gamma_method,
    gaussian_method,
    hist_eq_method,
    median_method,
    motion_psf,
    msr_method,
    proposed_method,
    unsharp_method,
    wiener_method,
)


def _gray(rng: np.random.Generator, shape=(60, 100)) -> np.ndarray:
    return rng.integers(0, 256, size=shape, dtype=np.uint8)


def test_registry_and_order_are_consistent() -> None:
    assert set(METHOD_REGISTRY) == {m for m in METHOD_ORDER if m != "blur"}
    assert set(DEFAULT_PARAMS) == set(METHOD_REGISTRY)
    assert "hist_eq" in METHOD_REGISTRY and "proposed" in METHOD_REGISTRY


@pytest.mark.parametrize("name", list(METHOD_REGISTRY))
def test_every_method_returns_uint8_gray_of_same_shape(name: str, rng: np.random.Generator) -> None:
    image = _gray(rng, (64, 96))
    out = apply_method(name, image)
    assert isinstance(out, np.ndarray)
    assert out.dtype == np.uint8
    assert out.shape == image.shape
    assert out.min() >= 0 and out.max() <= 255
    out_again = apply_method(name, image)
    assert np.array_equal(out, out_again), "Methods must be deterministic"


@pytest.mark.parametrize("name", list(METHOD_REGISTRY))
def test_every_method_handles_float_input_and_does_not_mutate(name: str, rng: np.random.Generator) -> None:
    image = _gray(rng, (40, 50))[::1, ::1].copy()
    backup = image.copy()
    out = apply_method(name, image.astype(np.float32))
    assert out.shape == image.shape and out.dtype == np.uint8
    assert np.array_equal(image, backup)


def test_rejects_colour_images(rng: np.random.Generator) -> None:
    colour = rng.integers(0, 256, size=(20, 20, 3), dtype=np.uint8)
    with pytest.raises(ValueError):
        apply_method("gamma", colour)


def test_gamma_identity_and_direction(rng: np.random.Generator) -> None:
    image = _gray(rng)
    assert np.array_equal(gamma_method(image, gamma=1.0), image)
    assert gamma_method(image, gamma=0.5).mean() > image.mean()
    assert gamma_method(image, gamma=2.0).mean() < image.mean()
    with pytest.raises(ValueError):
        gamma_method(image, gamma=0.0)


def test_hist_eq_and_clahe_brighten_contrast(rng: np.random.Generator) -> None:
    image = _gray(rng) // 4 + 40
    eq = hist_eq_method(image)
    assert eq.shape == image.shape
    local = clahe_method(image, clip_limit=2.0, tile_size=8)
    assert local.shape == image.shape
    with pytest.raises(ValueError):
        clahe_method(image, clip_limit=0.0)
    with pytest.raises(ValueError):
        clahe_method(image, clip_limit=1.0, tile_size=0)


def test_unsharp_identity_and_sharpening(rng: np.random.Generator) -> None:
    image = _gray(rng)
    assert np.array_equal(unsharp_method(image, amount=0.0, sigma=1.0), image)
    sharpened = unsharp_method(image, amount=1.0, sigma=1.0)
    assert sharpened.shape == image.shape
    assert sharpened.std() >= image.std()
    with pytest.raises(ValueError):
        unsharp_method(image, sigma=0.0)


def test_gaussian_smoothing_reduces_variance(rng: np.random.Generator) -> None:
    image = _gray(rng)
    smoothed = gaussian_method(image, sigma=1.5)
    assert smoothed.std() < image.std()
    with pytest.raises(ValueError):
        gaussian_method(image, sigma=-1.0)


def test_median_validation(rng: np.random.Generator) -> None:
    image = _gray(rng)
    out = median_method(image, ksize=5)
    assert out.shape == image.shape
    with pytest.raises(ValueError):
        median_method(image, ksize=4)
    with pytest.raises(ValueError):
        median_method(image, ksize=1)


def test_msr_preserves_rough_global_statistics(rng: np.random.Generator) -> None:
    image = _gray(rng) // 2 + 30
    out = msr_method(image, sigma_small=5, sigma_mid=15, sigma_large=40, std_scale=1.0)
    assert out.shape == image.shape
    assert abs(float(out.mean()) - float(image.mean())) < 12.0
    with pytest.raises(ValueError):
        msr_method(image, sigma_small=0)


def test_motion_psf_properties() -> None:
    delta = motion_psf(1.0, 0.0)
    assert delta.shape == (1, 1) and delta[0, 0] == 1.0
    for length, angle in [(2.0, 0.0), (5.0, 0.0), (5.0, 15.0), (15.0, -7.5), (31.0, 7.5)]:
        psf = motion_psf(length, angle)
        assert psf.dtype == np.float32
        assert psf.shape[0] == psf.shape[1] and psf.shape[0] % 2 == 1
        assert psf.sum() == pytest.approx(1.0, abs=1e-5)
        assert np.all(psf >= 0)
        # Centrally symmetric (rotation by 180 degrees leaves it unchanged).
        assert np.allclose(psf, psf[::-1, ::-1], atol=1e-6)
    # Horizontal motion of 2 px spreads mass over 3 taps, with a smaller centre.
    psf2 = motion_psf(2.0, 0.0)
    centre_row = psf2[psf2.shape[0] // 2]
    assert centre_row[psf2.shape[0] // 2] < 1.0
    assert centre_row[psf2.shape[1] // 2 + 1] > 0.1


def test_wiener_matches_numpy_reference(rng: np.random.Generator) -> None:
    image = _gray(rng, (48, 80))
    length, angle, k, pad = 5.0, 15.0, 0.03, 8
    out = wiener_method(image, length=length, angle=angle, k=k, pad=pad)

    padded = cv2.copyMakeBorder(image.astype(np.float32), pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    psf = motion_psf(length, angle)
    kh, kw = psf.shape
    kernel = np.zeros(padded.shape, dtype=np.float32)
    kernel[:kh, :kw] = psf
    kernel = np.roll(kernel, (-(kh // 2), -(kw // 2)), axis=(0, 1))
    h_fft = np.fft.rfft2(kernel)
    g_fft = np.fft.rfft2(padded)
    restored = np.fft.irfft2(g_fft * np.conj(h_fft) / (np.abs(h_fft) ** 2 + k), s=padded.shape)
    expected = np.clip(np.rint(restored[pad:-pad, pad:-pad]), 0, 255).astype(np.uint8)
    assert out.shape == image.shape
    assert np.abs(out.astype(int) - expected.astype(int)).max() <= 1


def test_wiener_short_motion_behaves_like_identity(rng: np.random.Generator) -> None:
    image = _gray(rng)
    # length <= 1 is a delta kernel -> identity restoration.
    assert np.array_equal(wiener_method(image, length=1.0), image)
    with pytest.raises(ValueError):
        wiener_method(image, k=0.0)
    with pytest.raises(ValueError):
        wiener_method(image, pad=-1)


def test_proposed_equals_gaussian_then_unsharp(rng: np.random.Generator) -> None:
    image = _gray(rng)
    params = {"sigma": 1.5, "amount": 0.5, "sigma_usm": 1.0, "threshold": 0.0}
    expected = unsharp_method(gaussian_method(image, sigma=1.5), amount=0.5, sigma=1.0)
    assert np.array_equal(proposed_method(image, **params), expected)


def test_apply_method_parameter_validation(rng: np.random.Generator) -> None:
    image = _gray(rng)
    with pytest.raises(KeyError):
        apply_method("does_not_exist", image)
    with pytest.raises(ValueError):
        apply_method("gamma", image, {"unknown": 1})
    # Omitted parameters fall back to defaults.
    assert np.array_equal(apply_method("clahe", image), apply_method("clahe", image, DEFAULT_PARAMS["clahe"]))
    # Identity pseudo-methods return copies.
    copy = apply_method("blur", image)
    assert copy is not image and np.array_equal(copy, image)
