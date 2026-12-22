"""Dataset auditing, stratified subset selection and manifest handling.

The released LPBlur archive contains two folders (``blur`` and ``sharp``)
with identically named JPEG files.  It does not ship condition labels or
character transcriptions, so this project:

* audits the released archive honestly (actual counts and resolution),
* defines a reproducible *low-light proxy* from the mean grayscale luminance
  of the blurred input (threshold = 50/255 by default),
* draws a class-balanced, deterministic 600-pair subset (300 low-light and
  300 normal-light proxy pairs),
* creates a stratified 70/30 ``tune``/``test`` split (420 / 180 pairs).
"""

from __future__ import annotations

import json
import random
import re
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from .grayscale import rgb_to_gray
from .metrics import image_statistics

_FILENAME_RE = re.compile(r"^grab(\d+)\.jpg$", re.IGNORECASE)


def _numeric_key(name: str) -> tuple[int, str]:
    match = _FILENAME_RE.match(name)
    if match:
        return int(match.group(1)), name
    return 10**9, name


def discover_pairs(blur_dir: str | Path, sharp_dir: str | Path) -> tuple[list[str], list[str], list[str]]:
    """Return sorted common names, blur-only names and sharp-only names."""

    blur_dir, sharp_dir = Path(blur_dir), Path(sharp_dir)
    if not blur_dir.is_dir() or not sharp_dir.is_dir():
        raise FileNotFoundError(
            f"Expected LPBlur folders 'blur' and 'sharp'. Missing: "
            f"{blur_dir if not blur_dir.is_dir() else sharp_dir}"
        )
    blur_names = {p.name for p in blur_dir.iterdir() if p.is_file()}
    sharp_names = {p.name for p in sharp_dir.iterdir() if p.is_file()}
    common = sorted(blur_names & sharp_names, key=_numeric_key)
    return common, sorted(blur_names - sharp_names), sorted(sharp_names - blur_names)


def _blur_luminance(blur_dir: Path, name: str) -> float:
    """Mean BT.601 grayscale luminance of a blurred (originally RGB) image."""

    with Image.open(blur_dir / name) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    return float(rgb_to_gray(rgb).mean())


def _gradient_energy(gray: np.ndarray) -> float:
    return float(image_statistics(gray)["gradient_energy"])


def audit_dataset(
    blur_dir: str | Path,
    sharp_dir: str | Path,
    low_light_threshold: float = 50.0,
    progress_every: int = 2000,
) -> dict[str, Any]:
    """Audit the full released dataset (counts, integrity, resolution, luminance)."""

    blur_dir, sharp_dir = Path(blur_dir), Path(sharp_dir)
    common, blur_only, sharp_only = discover_pairs(blur_dir, sharp_dir)

    sizes: Counter[tuple[int, int]] = Counter()
    modes: Counter[str] = Counter()
    luminance: list[float] = []
    invalid: list[str] = []

    for index, name in enumerate(common, start=1):
        try:
            with Image.open(blur_dir / name) as image:
                sizes[image.size] += 1
                modes[image.mode] += 1
                rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
            with Image.open(sharp_dir / name) as image:
                sizes[image.size] += 1
                modes[image.mode] += 1
            luminance.append(float(rgb_to_gray(rgb).mean()))
        except Exception as exc:  # pragma: no cover - depends on corrupt files
            invalid.append(f"{name}: {exc}")
        if progress_every and index % progress_every == 0:
            print(f"  audited {index}/{len(common)} pairs ...", flush=True)

    lum = np.asarray(luminance, dtype=np.float64)
    low_count = int(np.sum(lum < low_light_threshold))
    thresholds = {}
    for threshold in (40, 50, 60, 70):
        thresholds[str(threshold)] = int(np.sum(lum < threshold))

    return {
        "source": {
            "repository": "https://github.com/haoyGONG/LPDGAN",
            "paper": "https://arxiv.org/abs/2404.13677",
            "archive_file": "LPBlur.zip (Google Drive)",
        },
        "paired_images": len(common),
        "unpaired_blur_only": len(blur_only),
        "unpaired_sharp_only": len(sharp_only),
        "invalid_pairs": len(invalid),
        "invalid_examples": invalid[:10],
        "resolution_counts": {f"{w}x{h}": c for (w, h), c in sorted(sizes.items())},
        "mode_counts": dict(sorted(modes.items())),
        "blur_luminance": {
            "mean": float(lum.mean()),
            "std": float(lum.std()),
            "min": float(lum.min()),
            "max": float(lum.max()),
            "percentiles": {
                str(p): float(np.percentile(lum, p)) for p in (1, 5, 10, 25, 50, 75, 90, 95, 99)
            },
            "low_light_proxy_threshold": float(low_light_threshold),
            "low_light_proxy_count": low_count,
            "low_light_proxy_percent": 100.0 * low_count / max(len(lum), 1),
            "counts_at_thresholds": thresholds,
        },
        "notes": [
            "The released archive contains no normal/low-light/rainy labels.",
            "The released JPEG crops are 350x150 RGB, while the paper reports "
            "224x112 crops and 10,288 pairs; the audit reports what the archive "
            "actually contains.",
            "Low-light is therefore a luminance proxy: mean blurred-image "
            "grayscale luminance below the stated threshold.",
        ],
    }


def build_manifest(
    blur_dir: str | Path,
    sharp_dir: str | Path,
    *,
    n_total: int = 600,
    seed: int = 42,
    low_light_threshold: float = 50.0,
    test_fraction: float = 0.30,
) -> pd.DataFrame:
    """Select a deterministic, illumination-balanced subset and split it.

    The sampling frame is the full set of paired files.  Within each
    illumination stratum, files are shuffled with the seeded RNG and sampled
    without replacement, so the selection is reproducible and independent of
    file-system order.
    """

    blur_dir, sharp_dir = Path(blur_dir), Path(sharp_dir)
    if n_total < 2 or n_total % 2 != 0:
        raise ValueError("n_total must be an even integer >= 2 to balance both strata")
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be in (0, 1)")

    common, blur_only, sharp_only = discover_pairs(blur_dir, sharp_dir)
    if blur_only or sharp_only:
        print(
            f"Warning: ignoring {len(blur_only)} blur-only and {len(sharp_only)} "
            "sharp-only files."
        )

    # Luminance for the complete sampling frame (cheap: 350x150 JPEGs).
    luminance = {name: _blur_luminance(blur_dir, name) for name in common}
    low_pool = [name for name in common if luminance[name] < low_light_threshold]
    normal_pool = [name for name in common if luminance[name] >= low_light_threshold]

    rng = random.Random(seed)
    per_stratum = n_total // 2
    if len(low_pool) < per_stratum or len(normal_pool) < per_stratum:
        raise ValueError(
            f"Not enough images for a balanced {n_total}-image subset: "
            f"low-light pool={len(low_pool)}, normal pool={len(normal_pool)}, "
            f"required={per_stratum} each. Lower n_total or adjust the threshold."
        )

    def pick(pool: list[str]) -> list[str]:
        ordered = sorted(pool, key=_numeric_key)
        chosen = rng.sample(ordered, per_stratum)
        return sorted(chosen, key=_numeric_key)

    selected_low = pick(low_pool)
    selected_normal = pick(normal_pool)

    def split_stratum(names: list[str], stratum: str) -> list[tuple[str, str]]:
        shuffled = list(names)
        rng.shuffle(shuffled)
        n_test = int(round(len(shuffled) * test_fraction))
        split = ["test"] * n_test + ["tune"] * (len(shuffled) - n_test)
        return list(zip(shuffled, split))

    assignments = split_stratum(selected_low, "low") + split_stratum(
        selected_normal, "normal"
    )
    assignments.sort(key=lambda item: _numeric_key(item[0]))

    rows: list[dict[str, Any]] = []
    for name, split in assignments:
        with Image.open(blur_dir / name) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        blur_gray = rgb_to_gray(rgb)
        with Image.open(sharp_dir / name) as image:
            sharp_rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        sharp_gray = rgb_to_gray(sharp_rgb)
        if blur_gray.shape != sharp_gray.shape:
            raise ValueError(f"Size mismatch after loading {name}")
        blur_stats = image_statistics(blur_gray)
        sharp_stats = image_statistics(sharp_gray)
        rows.append(
            {
                "id": Path(name).stem,
                "filename": name,
                "blur_path": f"subset/blur/{name}",
                "sharp_path": f"subset/sharp/{name}",
                "split": split,
                "illumination": "low" if luminance[name] < low_light_threshold else "normal",
                "mean_blur": round(blur_stats["mean"], 4),
                "std_blur": round(blur_stats["std"], 4),
                "median_blur": round(blur_stats["median"], 4),
                "gradient_blur": round(blur_stats["gradient_energy"], 4),
                "mean_sharp": round(sharp_stats["mean"], 4),
                "std_sharp": round(sharp_stats["std"], 4),
                "median_sharp": round(sharp_stats["median"], 4),
                "gradient_sharp": round(sharp_stats["gradient_energy"], 4),
                "height": int(blur_gray.shape[0]),
                "width": int(blur_gray.shape[1]),
            }
        )

    manifest = pd.DataFrame(rows)
    manifest.attrs["low_light_threshold"] = float(low_light_threshold)
    manifest.attrs["seed"] = int(seed)
    manifest.attrs["n_low_pool"] = len(low_pool)
    manifest.attrs["n_normal_pool"] = len(normal_pool)
    return manifest


def materialize_subset(
    manifest: pd.DataFrame,
    blur_dir: str | Path,
    sharp_dir: str | Path,
    out_dir: str | Path,
) -> dict[str, int]:
    """Copy the selected original pairs into ``out_dir/{blur,sharp}``."""

    blur_dir, sharp_dir, out_dir = Path(blur_dir), Path(sharp_dir), Path(out_dir)
    out_blur, out_sharp = out_dir / "blur", out_dir / "sharp"
    out_blur.mkdir(parents=True, exist_ok=True)
    out_sharp.mkdir(parents=True, exist_ok=True)
    copied = 0
    for row in manifest.itertuples(index=False):
        shutil.copy2(blur_dir / row.filename, out_blur / row.filename)
        shutil.copy2(sharp_dir / row.filename, out_sharp / row.filename)
        copied += 1
    return {"blur": copied, "sharp": copied}


def save_manifest(
    manifest: pd.DataFrame,
    path: str | Path,
    *,
    seed: int = 42,
    low_light_threshold: float = 50.0,
    n_pool_low: int | None = None,
    n_pool_normal: int | None = None,
) -> None:
    """Write the manifest CSV with self-describing leading metadata comments."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "# LPBlur selected subset manifest",
        f"# seed={seed}",
        f"# low_light_threshold={low_light_threshold} (mean blurred-image grayscale luminance, 0-255)",
        "# split: tune (parameter selection only) / test (held out until final evaluation)",
    ]
    if n_pool_low is not None:
        header.append(f"# sampling_pool_low_light={n_pool_low}")
    if n_pool_normal is not None:
        header.append(f"# sampling_pool_normal_light={n_pool_normal}")
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write("\n".join(header) + "\n")
        manifest.to_csv(handle, index=False, lineterminator="\n")


def load_manifest(path: str | Path) -> pd.DataFrame:
    """Load a manifest written by :func:`save_manifest`."""

    return pd.read_csv(path, comment="#")


def split_manifest(manifest: pd.DataFrame, split: str) -> pd.DataFrame:
    if split not in {"tune", "test"}:
        raise ValueError("split must be 'tune' or 'test'")
    part = manifest.loc[manifest["split"] == split].reset_index(drop=True)
    if part.empty:
        raise ValueError(f"No rows for split '{split}' in manifest")
    return part


def write_audit_json(audit: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
