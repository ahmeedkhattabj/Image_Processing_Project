"""Grayscale dataset preparation and cached loading for tuning/evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from . import config
from .dataset import split_manifest
from .grayscale import read_rgb, rgb_to_gray, save_gray


def prepare_grayscale(
    manifest: Any,
    subset_dir: str | Path = config.SUBSET_DIR,
    gray_dir: str | Path = config.GRAY_DIR,
    *,
    overwrite: bool = False,
) -> dict[str, int]:
    """Convert every selected blurred/reference pair to grayscale PNG files.

    Both members of a pair use :func:`lp_enhance.grayscale.rgb_to_gray`, i.e.
    the same BT.601 luminance transform.  Files are stored as
    ``gray_dir/{blur,sharp}/{id}.png``.
    """

    subset_dir, gray_dir = Path(subset_dir), Path(gray_dir)
    blur_out = gray_dir / "blur"
    sharp_out = gray_dir / "sharp"
    blur_out.mkdir(parents=True, exist_ok=True)
    sharp_out.mkdir(parents=True, exist_ok=True)

    written = 0
    skipped = 0
    for row in manifest.itertuples(index=False):
        paths = {
            (subset_dir / "blur" / row.filename, blur_out / f"{row.id}.png"),
            (subset_dir / "sharp" / row.filename, sharp_out / f"{row.id}.png"),
        }
        for source, target in paths:
            if target.exists() and not overwrite:
                skipped += 1
                continue
            gray = rgb_to_gray(read_rgb(source))
            save_gray(target, gray)
            written += 1
    return {"written": written, "skipped": skipped, "total": len(manifest) * 2}


def _load_png_gray(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        arr = np.asarray(image, dtype=np.uint8)
    if arr.ndim != 2:
        raise ValueError(f"Expected grayscale PNG at {path}, got shape {arr.shape}")
    return arr


def load_split(
    manifest: Any,
    split: str,
    *,
    subset_dir: str | Path = config.SUBSET_DIR,
    gray_dir: str | Path = config.GRAY_DIR,
    prefer_cache: bool = True,
) -> list[dict[str, Any]]:
    """Load one split (``tune`` or ``test``) as a list of grayscale records.

    Each record is ``{"id", "filename", "illumination", "blur", "sharp"}``.
    Cached grayscale PNGs are used when available; otherwise the original
    JPEGs are converted on the fly with the same BT.601 formula.
    """

    subset_dir, gray_dir = Path(subset_dir), Path(gray_dir)
    part = split_manifest(manifest, split)
    records: list[dict[str, Any]] = []
    for row in part.itertuples(index=False):
        blur_png = gray_dir / "blur" / f"{row.id}.png"
        sharp_png = gray_dir / "sharp" / f"{row.id}.png"
        if prefer_cache and blur_png.is_file() and sharp_png.is_file():
            blur, sharp = _load_png_gray(blur_png), _load_png_gray(sharp_png)
        else:
            blur = rgb_to_gray(read_rgb(subset_dir / "blur" / row.filename))
            sharp = rgb_to_gray(read_rgb(subset_dir / "sharp" / row.filename))
        if blur.shape != sharp.shape:
            raise ValueError(f"Shape mismatch for {row.filename}: {blur.shape} vs {sharp.shape}")
        records.append(
            {
                "id": row.id,
                "filename": row.filename,
                "illumination": row.illumination,
                "blur": blur,
                "sharp": sharp,
            }
        )
    return records
