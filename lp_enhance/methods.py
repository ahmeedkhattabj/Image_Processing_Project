"""Classical grayscale enhancement and restoration methods.

Every public ``*_method`` function takes a uint8 grayscale image and returns a
uint8 grayscale image with the same spatial shape.  Parameters are passed as
keyword arguments so that the tuning code can treat every method uniformly
through :func:`apply_method`.

Method family
-------------
Point / contrast operations : HE, CLAHE, gamma correction
Spatial sharpening          : unsharp masking, Gaussian smoothing, median
Frequency-domain restoration: Wiener deconvolution with a motion PSF
Illumination normalisation  : multi-scale Retinex (MSR, extension)
Hybrids                     : CLAHE + unsharp, proposed denoise-then-sharpen
"""

from __future__ import annotations

import math
from typing import Any, Callable

import cv2
import numpy as np

Array = np.ndarray

# Human-readable names used in tables, figures and the report.
METHOD_LABELS: dict[str, str] = {
    "blur": "Blurred input (baseline)",
    "sharp": "Sharp reference (oracle)",
    "hist_eq": "Histogram Eq. (HE)",
    "clahe": "CLAHE",
    "gamma": "Gamma correction",
    "unsharp": "Unsharp masking",
    "wiener": "Wiener deconvolution",
    "gaussian": "Gaussian filtering",
    "median": "Median filtering",
    "msr": "Multi-scale Retinex",
    "clahe_unsharp": "CLAHE + Unsharp",
    "proposed": "Proposed hybrid (GD-USM)",
}

# Order in which methods are displayed in tables and figures.
METHOD_ORDER: list[str] = [
    "blur",
    "hist_eq",
    "clahe",
    "gamma",
    "unsharp",
    "wiener",
    "gaussian",
    "median",
    "msr",
    "clahe_unsharp",
    "proposed",
]

# Compact labels for dense figures.
SHORT_LABELS: dict[str, str] = {
    "blur": "Blur",
    "sharp": "Sharp GT",
    "hist_eq": "HE",
    "clahe": "CLAHE",
    "gamma": "Gamma",
    "unsharp": "Unsharp",
    "wiener": "Wiener",
    "gaussian": "Gaussian",
    "median": "Median",
    "msr": "MSR",
    "clahe_unsharp": "CLAHE+USM",
    "proposed": "Proposed",
}


def _check_gray(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2-D grayscale image, got shape {arr.shape}")
    if arr.dtype != np.uint8:
        arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    return arr


def _to_uint8(values: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 1. Histogram equalisation (global)
# ---------------------------------------------------------------------------
def hist_eq_method(image: np.ndarray, **_: Any) -> np.ndarray:
    """Global histogram equalisation (OpenCV ``equalizeHist``)."""

    return cv2.equalizeHist(_check_gray(image))


# ---------------------------------------------------------------------------
# 2. Contrast Limited Adaptive Histogram Equalisation
# ---------------------------------------------------------------------------
def clahe_method(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_size: int = 8,
    **_: Any,
) -> np.ndarray:
    """CLAHE with a square contextual tile grid and a contrast clip limit."""

    clip_limit = float(clip_limit)
    tile_size = int(tile_size)
    if clip_limit <= 0:
        raise ValueError("clip_limit must be positive")
    if tile_size < 1:
        raise ValueError("tile_size must be >= 1")
    engine = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    return engine.apply(_check_gray(image))


# ---------------------------------------------------------------------------
# 3. Gamma correction
# ---------------------------------------------------------------------------
_GAMMA_LUT_X = np.arange(256, dtype=np.float64) / 255.0


def gamma_method(image: np.ndarray, gamma: float = 1.0, **_: Any) -> np.ndarray:
    """Power-law intensity transform ``s = 255 * (r / 255) ** gamma``.

    ``gamma < 1`` brightens dark regions (useful for low-light plates) while
    ``gamma > 1`` darkens them.  The transform is applied through a 256-entry
    lookup table and therefore has no spatial effect.
    """

    gamma = float(gamma)
    if gamma <= 0:
        raise ValueError("gamma must be positive")
    lut = _to_uint8((_GAMMA_LUT_X**gamma) * 255.0)
    return cv2.LUT(_check_gray(image), lut)


# ---------------------------------------------------------------------------
# 4. Unsharp masking
# ---------------------------------------------------------------------------
def unsharp_method(
    image: np.ndarray,
    amount: float = 1.0,
    sigma: float = 1.5,
    threshold: float = 0.0,
    **_: Any,
) -> np.ndarray:
    """Unsharp masking: ``out = I + amount * (I - G_sigma * I)``.

    ``threshold`` suppresses sharpening of very small differences (noise).
    The Gaussian blur uses reflect-101 borders.
    """

    amount = float(amount)
    sigma = float(sigma)
    threshold = float(threshold)
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    img = _check_gray(image)
    img_f = img.astype(np.float32)
    blurred = cv2.GaussianBlur(
        img_f, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT_101
    )
    detail = img_f - blurred
    if threshold > 0:
        detail = np.where(np.abs(detail) >= threshold, detail, 0.0)
    return _to_uint8(img_f + amount * detail)


# ---------------------------------------------------------------------------
# 5. Wiener deconvolution (motion-blur PSF)
# ---------------------------------------------------------------------------
def motion_psf(length: float, angle_deg: float = 0.0) -> np.ndarray:
    """Create a normalised, anti-aliased linear-motion point-spread function.

    The kernel approximates the continuous integral of a camera moving along
    a straight line segment of ``length`` pixels.  The segment is sampled at
    sub-pixel resolution and each sample is splatted bilinearly on the pixel
    grid, giving smooth, fractional-pixel kernels that are symmetric under a
    180-degree rotation.

    Parameters
    ----------
    length:
        Motion length in pixels along the blur direction.  Values <= 1 return
        a 1 x 1 delta kernel (no motion).
    angle_deg:
        Motion direction in the image plane (degrees, 0 = horizontal,
        positive values rotate clockwise because the y-axis points down).
        Because the PSF is centrally symmetric, +a and -a are mirror images.
    """

    length = float(length)
    angle_deg = float(angle_deg)
    if length <= 1.0:
        return np.ones((1, 1), dtype=np.float32)

    theta = math.radians(angle_deg)
    half_x = 0.5 * length * math.cos(theta)
    half_y = 0.5 * length * math.sin(theta)
    radius = int(math.ceil(max(abs(half_x), abs(half_y)))) + 1
    size = 2 * radius + 1
    center = float(radius)

    kernel = np.zeros((size, size), dtype=np.float64)
    n_samples = max(64, int(math.ceil(length * 64)))
    offsets = np.linspace(-1.0, 1.0, n_samples)
    xs = center + offsets * half_x
    ys = center + offsets * half_y
    x0 = np.floor(xs).astype(int)
    y0 = np.floor(ys).astype(int)
    fx = xs - x0
    fy = ys - y0
    weights = 1.0 / n_samples
    for dy, wy in ((0, 1.0 - fy), (1, fy)):
        for dx, wx in ((0, 1.0 - fx), (1, fx)):
            np.add.at(kernel, (y0 + dy, x0 + dx), weights * wy * wx)
    total = float(kernel.sum())
    if total <= 0:
        return np.ones((1, 1), dtype=np.float32)
    return (kernel / total).astype(np.float32)


def wiener_method(
    image: np.ndarray,
    length: float = 5.0,
    angle: float = 0.0,
    k: float = 0.05,
    pad: int = 24,
    **_: Any,
) -> np.ndarray:
    """Frequency-domain Wiener deconvolution with a linear-motion PSF.

    The model is ``g = h * f + n`` with white Gaussian noise and a
    noise-to-signal power ratio ``k``.  The regularised inverse filter is::

        W(u, v) = conj(H(u, v)) / (|H(u, v)|^2 + k)

    The image is mirror-padded (``BORDER_REFLECT_101``) before the FFT to
    reduce circular-convolution wraparound, then cropped back to its original
    size.
    """

    length = float(length)
    angle = float(angle)
    k = float(k)
    pad = int(pad)
    if k <= 0:
        raise ValueError("k must be positive")
    if pad < 0:
        raise ValueError("pad must be non-negative")

    img = _check_gray(image).astype(np.float32)
    if pad > 0:
        padded = cv2.copyMakeBorder(
            img, pad, pad, pad, pad, borderType=cv2.BORDER_REFLECT_101
        )
    else:
        padded = img

    psf = motion_psf(length, angle)
    if psf.shape == (1, 1):
        return img.astype(np.uint8)

    kh, kw = psf.shape
    kernel_full = np.zeros(padded.shape, dtype=np.float32)
    kernel_full[:kh, :kw] = psf
    kernel_full = np.roll(kernel_full, shift=(-(kh // 2), -(kw // 2)), axis=(0, 1))

    # OpenCV's float32 DFT is used for speed; channels are (real, imag).
    h_fft = cv2.dft(kernel_full, flags=cv2.DFT_COMPLEX_OUTPUT)
    g_fft = cv2.dft(padded, flags=cv2.DFT_COMPLEX_OUTPUT)
    hr, hi = h_fft[..., 0], h_fft[..., 1]
    gr, gi = g_fft[..., 0], g_fft[..., 1]
    denominator = hr * hr + hi * hi + k

    # W = conj(H) / (|H|^2 + k), then multiply G * W in complex arithmetic.
    wr, wi = hr / denominator, -hi / denominator
    product = np.empty_like(g_fft)
    product[..., 0] = gr * wr - gi * wi
    product[..., 1] = gr * wi + gi * wr
    restored = cv2.idft(
        product, flags=cv2.DFT_SCALE | cv2.DFT_REAL_OUTPUT
    )
    if pad > 0:
        restored = restored[pad:-pad, pad:-pad]
    return _to_uint8(restored)


# ---------------------------------------------------------------------------
# 6. Gaussian and 7. Median filtering
# ---------------------------------------------------------------------------
def gaussian_method(image: np.ndarray, sigma: float = 0.8, **_: Any) -> np.ndarray:
    """Isotropic Gaussian low-pass filtering (denoising baseline)."""

    sigma = float(sigma)
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    return _to_uint8(
        cv2.GaussianBlur(
            _check_gray(image).astype(np.float32),
            (0, 0),
            sigmaX=sigma,
            sigmaY=sigma,
            borderType=cv2.BORDER_REFLECT_101,
        )
    )


def median_method(image: np.ndarray, ksize: int = 3, **_: Any) -> np.ndarray:
    """Non-linear median filter with an odd square kernel (3 or 5)."""

    ksize = int(ksize)
    if ksize < 3 or ksize % 2 == 0:
        raise ValueError("ksize must be an odd integer >= 3")
    return cv2.medianBlur(_check_gray(image), ksize)


# ---------------------------------------------------------------------------
# 8. Multi-scale Retinex (extension suggested in the brief's workflow)
# ---------------------------------------------------------------------------
def msr_method(
    image: np.ndarray,
    sigma_small: float = 15.0,
    sigma_mid: float = 60.0,
    sigma_large: float = 180.0,
    std_scale: float = 1.0,
    **_: Any,
) -> np.ndarray:
    """Multi-scale Retinex (MSR) with moment-matched output scaling.

    The reflectance estimate is the average of single-scale Retinex outputs
    ``log(1 + I) - log(1 + G_sigma * I)``.  Raw Retinex output has arbitrary
    brightness, so before clipping it is affinely mapped to have the same
    mean and ``std_scale`` times the global standard deviation as the input
    image.  This preserves global brightness/contrast and prevents the
    evaluation from being dominated by an arbitrary tone remapping.
    """

    sigmas = [float(sigma_small), float(sigma_mid), float(sigma_large)]
    if any(s <= 0 for s in sigmas):
        raise ValueError("Retinex sigmas must be positive")
    std_scale = float(std_scale)
    if std_scale <= 0:
        raise ValueError("std_scale must be positive")

    source = _check_gray(image).astype(np.float32)
    source_mean, source_std = float(source.mean()), float(source.std())
    img = source + 1.0
    log_img = np.log(img)
    reflectance = np.zeros_like(img)
    for sigma in sigmas:
        blurred = cv2.GaussianBlur(
            img, (0, 0), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT_101
        )
        reflectance += log_img - np.log(blurred)
    reflectance /= len(sigmas)

    std = float(reflectance.std())
    if std < 1e-8:
        return _to_uint8(np.full_like(source, source_mean))
    output = (reflectance - float(reflectance.mean())) / std
    output = output * (source_std * std_scale) + source_mean
    return _to_uint8(output)


# ---------------------------------------------------------------------------
# 9. Hybrid: CLAHE followed by unsharp masking
# ---------------------------------------------------------------------------
def clahe_unsharp_method(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_size: int = 8,
    amount: float = 1.0,
    sigma: float = 1.5,
    threshold: float = 0.0,
    **_: Any,
) -> np.ndarray:
    """Local contrast enhancement (CLAHE) followed by edge sharpening (USM)."""

    local = clahe_method(image, clip_limit=clip_limit, tile_size=tile_size)
    return unsharp_method(local, amount=amount, sigma=sigma, threshold=threshold)


# ---------------------------------------------------------------------------
# 10. Proposed hybrid: Gaussian denoising -> unsharp edge restoration
# ---------------------------------------------------------------------------
def proposed_method(
    image: np.ndarray,
    sigma: float = 2.0,
    amount: float = 0.25,
    sigma_usm: float = 2.0,
    threshold: float = 0.0,
    **_: Any,
) -> np.ndarray:
    """Proposed denoise-then-sharpen hybrid (GD-USM).

    Stage 1: Gaussian pre-filtering with ``sigma`` suppresses JPEG/noise and
    small spurious details that would otherwise be amplified.
    Stage 2: Unsharp masking with ``amount`` and ``sigma_usm`` restores the
    character-stroke edges attenuated by the denoising stage.

    The two stages are tuned jointly on the validation split.
    """

    denoised = gaussian_method(image, sigma=sigma)
    return unsharp_method(
        denoised, amount=amount, sigma=sigma_usm, threshold=threshold
    )


# Method registry used by tuning, evaluation and visualisation.
METHOD_REGISTRY: dict[str, Callable[..., np.ndarray]] = {
    "hist_eq": hist_eq_method,
    "clahe": clahe_method,
    "gamma": gamma_method,
    "unsharp": unsharp_method,
    "wiener": wiener_method,
    "gaussian": gaussian_method,
    "median": median_method,
    "msr": msr_method,
    "clahe_unsharp": clahe_unsharp_method,
    "proposed": proposed_method,
}

# Default parameters (used when a method is called without tuning output).
DEFAULT_PARAMS: dict[str, dict[str, Any]] = {
    "hist_eq": {},
    "clahe": {"clip_limit": 2.0, "tile_size": 8},
    "gamma": {"gamma": 1.0},
    "unsharp": {"amount": 1.0, "sigma": 1.5, "threshold": 0.0},
    "wiener": {"length": 5.0, "angle": 0.0, "k": 0.05},
    "gaussian": {"sigma": 0.8},
    "median": {"ksize": 3},
    "msr": {
        "sigma_small": 15.0,
        "sigma_mid": 60.0,
        "sigma_large": 180.0,
        "std_scale": 1.0,
    },
    "clahe_unsharp": {
        "clip_limit": 2.0,
        "tile_size": 8,
        "amount": 1.0,
        "sigma": 1.5,
        "threshold": 0.0,
    },
    "proposed": {
        "sigma": 2.0,
        "amount": 0.25,
        "sigma_usm": 2.0,
        "threshold": 0.0,
    },
}


def apply_method(name: str, image: np.ndarray, params: dict[str, Any] | None = None) -> np.ndarray:
    """Apply a registered enhancement method to one grayscale image.

    Parameters omitted from ``params`` fall back to :data:`DEFAULT_PARAMS`.
    Identity methods ``"blur"`` and ``"sharp"`` simply return a uint8 copy.
    """

    img = _check_gray(image)
    if name in {"blur", "sharp"}:
        return img.copy()
    if name not in METHOD_REGISTRY:
        raise KeyError(f"Unknown method '{name}'. Available: {sorted(METHOD_REGISTRY)}")
    merged = dict(DEFAULT_PARAMS[name])
    if params:
        unknown = set(params) - set(merged)
        if unknown:
            raise ValueError(f"Unknown parameter(s) for {name}: {sorted(unknown)}")
        merged.update(params)
    return _check_gray(METHOD_REGISTRY[name](img, **merged))
