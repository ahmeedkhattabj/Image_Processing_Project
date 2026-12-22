"""Full-reference image-quality metrics: MSE, PSNR, SSIM and MAE.

All metrics compare an enhanced (or blurred) uint8 image against the sharp
reference image of the same shape.  Higher SSIM and PSNR are better; lower MSE
and MAE are better.

SSIM follows the Gaussian-window formulation of Wang et al. (2004):
an 11 x 11 Gaussian window with sigma = 1.5, K1 = 0.01, K2 = 0.03,
L = 255, and reflect-101 border handling so that a full-size SSIM map is
obtained.  The 2-D Gaussian is separable and is applied as two 1-D passes
(exactly equivalent to filtering with its outer product).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

DATA_RANGE = 255.0
K1 = 0.01
K2 = 0.03
SSIM_WINDOW = 11
SSIM_SIGMA = 1.5


@dataclass(frozen=True)
class QualityMetrics:
    """Container for the metrics of one processed image."""

    mse: float
    psnr: float
    ssim: float
    mae: float

    def as_dict(self) -> dict[str, float]:
        return {"mse": self.mse, "psnr": self.psnr, "ssim": self.ssim, "mae": self.mae}


def _as_float64(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2-D grayscale image, got shape {arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _gaussian_1d(size: int = SSIM_WINDOW, sigma: float = SSIM_SIGMA) -> np.ndarray:
    coords = np.arange(size, dtype=np.float64) - (size - 1) / 2.0
    kernel = np.exp(-(coords**2) / (2.0 * sigma**2))
    kernel /= kernel.sum()
    return kernel


_SSIM_1D = _gaussian_1d()


def _gaussian_filter(values: np.ndarray) -> np.ndarray:
    """Separable 11x11 Gaussian filter with reflect-101 borders."""

    return cv2.sepFilter2D(
        values, cv2.CV_64F, _SSIM_1D, _SSIM_1D, borderType=cv2.BORDER_REFLECT_101
    )


def _check_pair(reference: np.ndarray, processed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if reference.shape != processed.shape:
        raise ValueError(f"Shape mismatch: {reference.shape} vs {processed.shape}")
    return reference, processed


def mse(reference: np.ndarray, processed: np.ndarray) -> float:
    """Mean squared error between two grayscale images."""

    ref = _as_float64(reference)
    img = _as_float64(processed)
    _check_pair(ref, img)
    return float(np.mean((ref - img) ** 2))


def mae(reference: np.ndarray, processed: np.ndarray) -> float:
    """Mean absolute error between two grayscale images."""

    ref = _as_float64(reference)
    img = _as_float64(processed)
    _check_pair(ref, img)
    return float(np.mean(np.abs(ref - img)))


def _psnr_from_mse(error: float, data_range: float = DATA_RANGE) -> float:
    if error == 0.0:
        return float("inf")
    return float(10.0 * np.log10((data_range**2) / error))


def psnr(reference: np.ndarray, processed: np.ndarray, data_range: float = DATA_RANGE) -> float:
    """Peak signal-to-noise ratio in decibels (``inf`` when MSE = 0)."""

    return _psnr_from_mse(mse(reference, processed), data_range)


@dataclass
class ReferenceStats:
    """Precomputed reference terms for repeated fast SSIM/MSE evaluation.

    Tuning and evaluation compare one sharp reference with many candidate
    outputs.  Caching the reference-dependent filtered terms avoids redundant
    Gaussian filtering without changing any metric value.
    """

    reference_u8: np.ndarray
    reference: np.ndarray
    mu_ref: np.ndarray
    sigma_ref_sq: np.ndarray
    data_range: float = DATA_RANGE

    @classmethod
    def from_image(cls, reference: np.ndarray, data_range: float = DATA_RANGE) -> "ReferenceStats":
        ref = _as_float64(reference)
        mu_ref = _gaussian_filter(ref)
        sigma_ref_sq = _gaussian_filter(ref * ref) - mu_ref * mu_ref
        return cls(
            reference_u8=np.asarray(reference),
            reference=ref,
            mu_ref=mu_ref,
            sigma_ref_sq=sigma_ref_sq,
            data_range=data_range,
        )

    def _ssim_map(self, processed: np.ndarray) -> np.ndarray:
        img = _as_float64(processed)
        _check_pair(self.reference, img)
        c1 = (K1 * self.data_range) ** 2
        c2 = (K2 * self.data_range) ** 2
        mu_img = _gaussian_filter(img)
        sigma_img_sq = _gaussian_filter(img * img) - mu_img * mu_img
        sigma_cross = _gaussian_filter(self.reference * img) - self.mu_ref * mu_img
        numerator = (2.0 * self.mu_ref * mu_img + c1) * (2.0 * sigma_cross + c2)
        denominator = (self.mu_ref * self.mu_ref + mu_img * mu_img + c1) * (
            self.sigma_ref_sq + sigma_img_sq + c2
        )
        return numerator / denominator

    def ssim(self, processed: np.ndarray) -> float:
        return float(np.mean(self._ssim_map(processed)))

    def ssim_map(self, processed: np.ndarray) -> np.ndarray:
        return self._ssim_map(processed)

    def evaluate(self, processed: np.ndarray) -> QualityMetrics:
        img = _as_float64(processed)
        _check_pair(self.reference, img)
        difference = self.reference - img
        error = float(np.mean(difference * difference))
        return QualityMetrics(
            mse=error,
            psnr=_psnr_from_mse(error, self.data_range),
            ssim=self.ssim(processed),
            mae=float(np.mean(np.abs(difference))),
        )


def ssim(
    reference: np.ndarray,
    processed: np.ndarray,
    data_range: float = DATA_RANGE,
) -> float:
    """Mean structural similarity index (SSIM) in [-1, 1] (1 = identical)."""

    return ReferenceStats.from_image(reference, data_range).ssim(processed)


def ssim_map(
    reference: np.ndarray,
    processed: np.ndarray,
    data_range: float = DATA_RANGE,
) -> np.ndarray:
    """Return the full-size SSIM map (useful for visualising local errors)."""

    return ReferenceStats.from_image(reference, data_range).ssim_map(processed)


def evaluate_image(reference: np.ndarray, processed: np.ndarray) -> QualityMetrics:
    """Compute all four metrics for one image pair."""

    return ReferenceStats.from_image(reference).evaluate(processed)


def mean_ci(values: np.ndarray | list[float], *, confidence: float = 0.95) -> tuple[float, float]:
    """Analytic confidence interval for a mean using the normal approximation.

    Returns ``(low, high)``; for fewer than two samples or zero variance the
    interval collapses to the mean (or ``(value, value)``).
    """

    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    mean = float(arr.mean())
    if arr.size < 2:
        return mean, mean
    half = 1.96 * float(arr.std(ddof=1)) / np.sqrt(arr.size)
    return mean - half, mean + half


def bootstrap_ci(
    values: np.ndarray | list[float],
    *,
    n_boot: int = 4000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval for the mean (fixed seed)."""

    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan")
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[indices].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    return float(np.quantile(means, alpha)), float(np.quantile(means, 1.0 - alpha))


def image_statistics(gray: np.ndarray) -> dict[str, float]:
    """Simple intensity and sharpness statistics for dataset analysis."""

    arr = _as_float64(gray)
    gx = np.diff(arr, axis=1)
    gy = np.diff(arr, axis=0)
    gradient_energy = float(np.sqrt(np.mean(gx**2) + np.mean(gy**2)))
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "median": float(np.median(arr)),
        "p05": float(np.percentile(arr, 5)),
        "p95": float(np.percentile(arr, 95)),
        "gradient_energy": gradient_energy,
    }
