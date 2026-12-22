"""Grayscale conversion and image loading helpers.

Both the blurred input and its sharp reference are converted with the *same*
BT.601 luminance formula, as required by the project brief.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

# ITU-R BT.601 weights used for luma in standard RGB -> YCbCr conversion.
LUMA_WEIGHTS = (0.299, 0.587, 0.114)


def rgb_to_gray(rgb: np.ndarray) -> np.ndarray:
    """Convert an RGB uint8 image to uint8 grayscale using BT.601 luma.

    Parameters
    ----------
    rgb:
        Array of shape ``(H, W, 3)`` in RGB order (or an already grayscale
        ``(H, W)`` array, which is returned unchanged).

    Returns
    -------
    np.ndarray
        ``uint8`` array of shape ``(H, W)``.
    """

    arr = np.asarray(rgb)
    if arr.ndim == 2:
        return np.ascontiguousarray(arr.astype(np.uint8, copy=False))
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"Expected an RGB image with 3 channels, got shape {arr.shape}")

    arr = arr[..., :3].astype(np.float32)
    weights = np.asarray(LUMA_WEIGHTS, dtype=np.float32)
    gray = arr @ weights
    return np.clip(np.rint(gray), 0, 255).astype(np.uint8)


def read_rgb(path: str | Path) -> np.ndarray:
    """Read an image with Pillow and return an RGB ``uint8`` array."""

    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def read_gray(path: str | Path) -> np.ndarray:
    """Read an image and convert it to grayscale with :func:`rgb_to_gray`."""

    return rgb_to_gray(read_rgb(path))


def read_gray_pair(blur_path: str | Path, sharp_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a blurred image and its sharp reference as grayscale arrays."""

    blur = read_gray(blur_path)
    sharp = read_gray(sharp_path)
    if blur.shape != sharp.shape:
        raise ValueError(
            f"Blur/reference size mismatch for {blur_path}: {blur.shape} vs {sharp.shape}"
        )
    return blur, sharp


def save_gray(path: str | Path, image: np.ndarray) -> None:
    """Save a uint8 grayscale array as a lossless PNG."""

    if image.ndim != 2:
        raise ValueError(f"Expected a 2-D grayscale image, got shape {image.shape}")
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(image, 0, 255).astype(np.uint8), mode="L").save(
        output, optimize=True
    )
