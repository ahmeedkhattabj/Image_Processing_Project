"""Shared pytest configuration and fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture()
def rng() -> np.random.Generator:
    return np.random.default_rng(1234)


@pytest.fixture()
def plate_pair(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """A deterministic blurred/sharp grayscale pair resembling a text image."""

    sharp = np.full((96, 224), 90, dtype=np.uint8)
    for i in range(8):
        x = 18 + i * 24
        cv2.rectangle(sharp, (x, 24), (x + 12, 72), 220, thickness=-1)
        cv2.putText(
            sharp, "A", (x + 1, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 30, 2, cv2.LINE_AA
        )
    noise = rng.normal(0.0, 3.0, size=sharp.shape)
    sharp = np.clip(sharp.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    kernel = np.zeros((9, 9), dtype=np.float32)
    kernel[4, :] = 1.0 / 9.0
    blur = cv2.filter2D(sharp, cv2.CV_8U, kernel, borderType=cv2.BORDER_REFLECT_101)
    return blur, sharp


@pytest.fixture()
def synthetic_records(plate_pair: tuple[np.ndarray, np.ndarray]) -> list[dict]:
    blur, sharp = plate_pair
    records = []
    for i in range(6):
        records.append(
            {
                "id": f"img{i}",
                "filename": f"img{i}.jpg",
                "illumination": "low" if i < 3 else "normal",
                "split": "test",
                "blur": np.roll(blur, shift=i % 3, axis=1),
                "sharp": sharp,
            }
        )
    return records
