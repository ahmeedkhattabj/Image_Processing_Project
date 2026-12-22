"""Optional OCR-based readability evaluation using RapidOCR.

The project brief asks for an assessment of *character readability* before
and after enhancement.  Full-reference metrics such as PSNR/SSIM measure pixel
fidelity against the sharp reference, not whether an OCR engine can read the
plate, so this module adds an independent readability probe.

Design
------
* **Engine** -- RapidOCR (ONNX Runtime, CPU) with text detection followed by
  text recognition.  The detector may split one plate into several boxes; the
  recognised fragments are merged left-to-right with suffix/prefix overlap
  removal, and a length-weighted confidence is reported.
* **Fixed OCR front-end** -- the same lightweight front-end is applied to every
  image (blurred baseline, every enhanced output and the sharp reference)
  before it is passed to the engine.  The front-end protocol is selected on
  *validation* sharp references with a label-free proxy score (recognised
  characters weighted by confidence) and then frozen in
  ``configs/ocr_protocol.json``.  Held-out test images play no role in this
  choice.
* **Ground truth** -- LPBlur ships no transcriptions.  A 36-image subset of the
  held-out test split (19 normal-light + 17 low-light) was transcribed by hand
  from the sharp references (``data/ocr_ground_truth.csv``).  Text is compared
  after normalisation (upper-case, punctuation/separators removed).

This module is optional: importing it never imports RapidOCR; the dependency is
loaded lazily by :class:`OCRReader`.
"""

from __future__ import annotations

import json
import re
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import cv2
import numpy as np
import pandas as pd

from . import config
from .methods import METHOD_LABELS, METHOD_ORDER, apply_method
from .metrics import bootstrap_ci

_CJK = "\u4e00-\u9fff"
_DROP_RE = re.compile(rf"[^0-9A-Z{_CJK}]")
_PLATE_CHARS_RE = re.compile(rf"^[0-9A-Z{_CJK}]+$")


# ---------------------------------------------------------------------------
# Text normalisation and error measures
# ---------------------------------------------------------------------------
def normalize_plate_text(text: Any) -> str:
    """Normalise a plate string for comparison.

    Full-width characters are converted to their half-width forms (Unicode
    NFKC), Latin letters are upper-cased, and every separator or punctuation
    character (dots, hyphens, spaces, newlines) is removed.  Chinese province
    characters and ASCII letters/digits are kept.
    """

    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    normalised = unicodedata.normalize("NFKC", str(text)).upper()
    return _DROP_RE.sub("", normalised)


def is_plausible_plate(text: str) -> bool:
    """Cheap syntax check for a normalised Chinese license-plate string."""

    text = normalize_plate_text(text)
    return 7 <= len(text) <= 8 and bool(_PLATE_CHARS_RE.match(text))


def edit_distance(reference: str, hypothesis: str) -> int:
    """Levenshtein distance (insertions, deletions, substitutions cost 1)."""

    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference
    if not hypothesis:
        return len(reference)
    previous = list(range(len(hypothesis) + 1))
    for i, ref_char in enumerate(reference, start=1):
        current = [i]
        for j, hyp_char in enumerate(hypothesis, start=1):
            current.append(
                min(
                    previous[j] + 1,  # deletion
                    current[j - 1] + 1,  # insertion
                    previous[j - 1] + (ref_char != hyp_char),  # substitution
                )
            )
        previous = current
    return previous[-1]


def character_error_rate(reference: str, hypothesis: str) -> float:
    """Levenshtein distance divided by the reference length."""

    reference = normalize_plate_text(reference)
    hypothesis = normalize_plate_text(hypothesis)
    if not reference:
        return 0.0 if not hypothesis else 1.0
    return edit_distance(reference, hypothesis) / len(reference)


# ---------------------------------------------------------------------------
# OCR front-end protocols (operate on a uint8 grayscale image -> BGR uint8)
# ---------------------------------------------------------------------------
def _frontend_raw(gray: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _frontend_clahe(gray: np.ndarray, clip_limit: float = 2.0, tile: int = 4, scale: float = 1.0) -> np.ndarray:
    enhanced = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile)).apply(gray)
    if scale != 1.0:
        enhanced = cv2.resize(
            enhanced, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
        )
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)


OCR_PROTOCOLS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "raw": _frontend_raw,
    "clahe4": lambda gray: _frontend_clahe(gray, clip_limit=2.0, tile=4),
    "clahe8": lambda gray: _frontend_clahe(gray, clip_limit=2.0, tile=8),
    "clahe4_x2": lambda gray: _frontend_clahe(gray, clip_limit=2.0, tile=4, scale=2.0),
}

PROTOCOL_DESCRIPTIONS: dict[str, str] = {
    "raw": "grayscale converted to 3-channel BGR, no contrast processing",
    "clahe4": "CLAHE (clip 2.0, 4x4 tiles), then 3-channel BGR",
    "clahe8": "CLAHE (clip 2.0, 8x8 tiles), then 3-channel BGR",
    "clahe4_x2": "CLAHE (clip 2.0, 4x4 tiles), 2x bicubic upscale, 3-channel BGR",
}


# ---------------------------------------------------------------------------
# Detection merging and OCR wrapper
# ---------------------------------------------------------------------------
@dataclass
class OCRReading:
    text: str
    raw_text: str
    confidence: float
    fragments: list[str]

    def as_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "raw_text": self.raw_text,
            "confidence": self.confidence,
            "fragments": " | ".join(self.fragments),
        }


def _overlap_suffix_prefix(left: str, right: str) -> int:
    """Length of the longest suffix of ``left`` that is a prefix of ``right``."""

    for k in range(min(len(left), len(right)), 0, -1):
        if left.endswith(right[:k]):
            return k
    return 0


def merge_detections(result: Iterable[Any] | None) -> OCRReading:
    """Merge RapidOCR detection boxes (left to right) into one plate string.

    ``result`` is the raw RapidOCR output: an iterable of ``[box, text, score]``
    items (or ``None``).  Boxes are ordered by their left-most x-coordinate;
    adjacent fragments that duplicate characters at the boundary are merged
    with suffix/prefix overlap removal.  Confidence is the character-weighted
    mean of the fragment scores.
    """

    if not result:
        return OCRReading(text="", raw_text="", confidence=0.0, fragments=[])
    items: list[tuple[float, str, float]] = []
    for entry in result:
        try:
            box, raw_text, score = entry[0], entry[1], float(entry[2])
        except (TypeError, IndexError, ValueError):
            continue
        text = normalize_plate_text(raw_text)
        if not text:
            continue
        xs = [float(point[0]) for point in box]
        items.append((min(xs), text, score))
    if not items:
        return OCRReading(text="", raw_text="", confidence=0.0, fragments=[])
    items.sort(key=lambda item: item[0])

    merged = items[0][1]
    weighted = items[0][2] * len(items[0][1])
    total_chars = len(items[0][1])
    fragments = [items[0][1]]
    for _, text, score in items[1:]:
        overlap = _overlap_suffix_prefix(merged, text)
        merged += text[overlap:]
        if overlap < len(text):
            fragments.append(text)
            weighted += score * (len(text) - overlap)
            total_chars += len(text) - overlap
    confidence = weighted / total_chars if total_chars else 0.0
    raw_text = " ".join(item[1] for item in items)
    return OCRReading(text=merged, raw_text=raw_text, confidence=float(confidence), fragments=fragments)


class OCRReader:
    """Thin wrapper around RapidOCR that returns one merged reading per image."""

    def __init__(self, protocol: str = "clahe4") -> None:
        if protocol not in OCR_PROTOCOLS:
            raise KeyError(f"Unknown OCR protocol '{protocol}'. Available: {sorted(OCR_PROTOCOLS)}")
        try:
            from rapidocr_onnxruntime import RapidOCR
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise ImportError(
                "OCR evaluation needs the optional package 'rapidocr-onnxruntime'. "
                "Install it with: pip install -r requirements-ocr.txt"
            ) from exc
        self.protocol = protocol
        self._frontend = OCR_PROTOCOLS[protocol]
        self._engine = RapidOCR()

    def read(self, gray: np.ndarray) -> OCRReading:
        image = self._frontend(np.asarray(gray, dtype=np.uint8))
        result, _ = self._engine(image)
        return merge_detections(result)


# ---------------------------------------------------------------------------
# Protocol selection on validation sharp references (label-free)
# ---------------------------------------------------------------------------
def _label_free_score(readings: list[OCRReading]) -> float:
    """Mean recognised-character confidence per image (empty reading -> 0).

    This proxy rewards both output coverage (a plate is actually read) and
    recogniser certainty, without using any text label.
    """

    if not readings:
        return 0.0
    return float(np.mean([r.confidence * len(r.text) for r in readings]))


def select_ocr_protocol(
    tune_records: list[dict[str, Any]],
    *,
    protocols: Iterable[str] | None = None,
    limit: int = 24,
    seed: int = config.SEED,
    verbose: bool = True,
) -> dict[str, Any]:
    """Choose the OCR front-end on validation *sharp* references only.

    Label-free and test-free by construction.  The selected protocol is stored
    in ``configs/ocr_protocol.json`` and reused for every evaluated image.
    """

    names = list(protocols) if protocols is not None else list(OCR_PROTOCOLS)
    records = sorted(tune_records, key=lambda record: record["id"])
    if limit and limit < len(records):
        rng = np.random.default_rng(seed)
        indices = sorted(rng.choice(len(records), size=limit, replace=False).tolist())
        records = [records[i] for i in indices]

    candidates: list[dict[str, Any]] = []
    for name in names:
        reader = OCRReader(name)
        started = time.perf_counter()
        readings = [reader.read(record["sharp"]) for record in records]
        score = _label_free_score(readings)
        nonempty = float(np.mean([bool(r.text) for r in readings]))
        mean_conf = float(np.mean([r.confidence for r in readings]))
        entry = {
            "protocol": name,
            "description": PROTOCOL_DESCRIPTIONS[name],
            "label_free_score": score,
            "coverage": nonempty,
            "mean_confidence": mean_conf,
            "elapsed_seconds": round(time.perf_counter() - started, 2),
        }
        candidates.append(entry)
        if verbose:
            print(
                f"  OCR protocol {name:<11s} score={score:6.2f} coverage={nonempty:.2f} "
                f"conf={mean_conf:.3f} [{entry['elapsed_seconds']}s]",
                flush=True,
            )

    best = max(candidates, key=lambda entry: (entry["label_free_score"], entry["mean_confidence"]))
    payload = {
        "selection": {
            "source": "validation (tune) sharp references only",
            "uses_labels": False,
            "uses_test_split": False,
            "seed": int(seed),
            "n_images": len(records),
            "metric": "mean per-image (confidence x recognised characters)",
            "test_split_used": False,
        },
        "selected_protocol": best["protocol"],
        "candidates": candidates,
    }
    if verbose:
        print(f"  -> selected OCR protocol: {best['protocol']}", flush=True)
    return payload


def load_ocr_protocol(path: str | Path = config.OCR_PROTOCOL_PATH) -> str:
    """Return the frozen OCR protocol name (falls back to ``clahe4``)."""

    path = Path(path)
    if not path.is_file():
        return "clahe4"
    payload = json.loads(path.read_text(encoding="utf-8"))
    return str(payload["selected_protocol"])


def save_ocr_protocol(payload: dict[str, Any], path: str | Path = config.OCR_PROTOCOL_PATH) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Ground-truth labels
# ---------------------------------------------------------------------------
def load_ground_truth(path: str | Path = config.OCR_LABELS_PATH) -> pd.DataFrame:
    """Load the hand-verified OCR transcriptions for the held-out sample."""

    labels = pd.read_csv(path, comment="#", dtype={"id": str, "label": str, "notes": str})
    labels["label"] = labels["label"].map(normalize_plate_text)
    labels["notes"] = labels["notes"].fillna("")
    return labels


# ---------------------------------------------------------------------------
# OCR evaluation over the test-split labelled sample
# ---------------------------------------------------------------------------
def _summarise_ocr(frame: pd.DataFrame) -> dict[str, float]:
    n = len(frame)
    errors = frame["edit_distance"].to_numpy(dtype=float)
    lengths = frame["label_length"].to_numpy(dtype=float)
    exact = frame["exact_match"].to_numpy(dtype=float)
    recognised = frame["recognised"].to_numpy(dtype=float)
    cer = errors / np.maximum(lengths, 1.0)
    exact_ci_low, exact_ci_high = bootstrap_ci(exact, seed=config.SEED)
    cer_ci_low, cer_ci_high = bootstrap_ci(cer, seed=config.SEED)
    conf = frame["confidence"].to_numpy(dtype=float)
    return {
        "n": n,
        "coverage": float(recognised.mean()),
        "exact_match_rate": float(exact.mean()),
        "exact_match_ci_low": exact_ci_low,
        "exact_match_ci_high": exact_ci_high,
        "mean_cer": float(cer.mean()),
        "cer_ci_low": cer_ci_low,
        "cer_ci_high": cer_ci_high,
        "character_accuracy": float(1.0 - cer.mean()),
        "mean_edit_distance": float(errors.mean()),
        "total_edit_distance": float(errors.sum()),
        "total_characters": float(lengths.sum()),
        "mean_confidence_all": float(conf.mean()),
        "mean_confidence_recognised": float(conf[recognised > 0].mean()) if recognised.any() else 0.0,
    }


def evaluate_ocr(
    test_records: list[dict[str, Any]],
    tuned_params: dict[str, dict[str, Any]],
    labels: pd.DataFrame | None = None,
    *,
    protocol: str | None = None,
    reader: OCRReader | None = None,
    methods: Iterable[str] | None = None,
    save: bool = True,
    verbose: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run OCR on the labelled test-split sample for every method.

    The same fixed OCR front-end and engine are used for the blurred baseline,
    all tuned enhancement methods and the sharp reference (oracle).
    """

    labels = labels if labels is not None else load_ground_truth()
    protocol = protocol or load_ocr_protocol()
    if reader is None:
        reader = OCRReader(protocol)

    by_id = {record["id"]: record for record in test_records}
    missing = [fid for fid in labels["id"] if fid not in by_id]
    if missing:
        raise ValueError(f"Label ids not found in test split: {missing}")

    method_order = list(methods) if methods is not None else ["blur", *METHOD_ORDER[1:], "sharp"]
    rows: list[dict[str, Any]] = []
    label_rows = labels.set_index("id")
    total = len(labels) * len(method_order)
    done = 0
    for method in method_order:
        for fid in labels["id"]:
            record = by_id[fid]
            if method == "sharp":
                image = record["sharp"]
            elif method == "blur":
                image = record["blur"]
            else:
                image = apply_method(method, record["blur"], tuned_params.get(method, {}))
            reading = reader.read(image)
            label = str(label_rows.at[fid, "label"])
            distance = edit_distance(label, reading.text)
            correct = reading.text == label
            rows.append(
                {
                    "id": fid,
                    "illumination": record["illumination"],
                    "method": method,
                    "protocol": protocol,
                    "label": label,
                    "raw_text": reading.raw_text,
                    "text": reading.text,
                    "confidence": reading.confidence,
                    "recognised": bool(reading.text),
                    "exact_match": bool(correct),
                    "edit_distance": int(distance),
                    "label_length": len(label),
                    "pred_length": len(reading.text),
                    "char_accuracy": 1.0 - distance / max(len(label), 1),
                }
            )
            done += 1
        if verbose:
            subset = [row for row in rows if row["method"] == method]
            exact = np.mean([row["exact_match"] for row in subset])
            cer = np.mean([row["edit_distance"] / max(row["label_length"], 1) for row in subset])
            print(
                f"  OCR {method:<14s} exact={exact:.3f} CER={cer:.3f} "
                f"coverage={np.mean([row['recognised'] for row in subset]):.3f} "
                f"({done}/{total})",
                flush=True,
            )

    results = pd.DataFrame(rows)

    summary_rows: list[dict[str, Any]] = []
    for method in method_order:
        part = results[results["method"] == method]
        entry: dict[str, Any] = {"method": method, "label": METHOD_LABELS.get(method, method)}
        entry.update(_summarise_ocr(part))
        for condition in ("low", "normal"):
            sub = part[part["illumination"] == condition]
            stats = _summarise_ocr(sub)
            entry[f"exact_match_{condition}"] = stats["exact_match_rate"]
            entry[f"cer_{condition}"] = stats["mean_cer"]
            entry[f"coverage_{condition}"] = stats["coverage"]
        summary_rows.append(entry)
    summary = pd.DataFrame(summary_rows)

    if save:
        config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        results.to_csv(config.OCR_RESULTS_PATH, index=False)
        summary.to_csv(config.OCR_SUMMARY_PATH, index=False)
        by_condition = _ocr_by_condition(results)
        by_condition.to_csv(config.TABLES_DIR / "ocr_by_condition.csv", index=False)
        if verbose:
            print(f"Saved {config.OCR_RESULTS_PATH} ({len(results)} rows)")
            print(f"Saved {config.OCR_SUMMARY_PATH}")
            print(f"Saved {config.TABLES_DIR / 'ocr_by_condition.csv'}")
    return results, summary


def _ocr_by_condition(results: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (method, condition), part in results.groupby(["method", "illumination"], sort=False):
        stats = _summarise_ocr(part)
        rows.append(
            {
                "method": method,
                "label": METHOD_LABELS.get(method, method),
                "illumination": condition,
                **{key: stats[key] for key in (
                    "n",
                    "coverage",
                    "exact_match_rate",
                    "exact_match_ci_low",
                    "exact_match_ci_high",
                    "mean_cer",
                    "cer_ci_low",
                    "cer_ci_high",
                    "character_accuracy",
                    "mean_edit_distance",
                    "mean_confidence_all",
                    "mean_confidence_recognised",
                )},
            }
        )
    return pd.DataFrame(rows)
