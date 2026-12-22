"""Tests for OCR text normalisation, merging, labels and summaries."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from lp_enhance import ocr
from lp_enhance.ocr import (
    OCRReading,
    character_error_rate,
    edit_distance,
    is_plausible_plate,
    merge_detections,
    normalize_plate_text,
)


def test_normalize_plate_text() -> None:
    assert normalize_plate_text("苏U·757M8") == "苏U757M8"
    assert normalize_plate_text(" 苏u-757m8\n") == "苏U757M8"
    assert normalize_plate_text("沪A．BR0032") == "沪ABR0032"  # full-width dot / NFKC
    assert normalize_plate_text("ＡＢ１２") == "AB12"  # full-width alphanumerics
    assert normalize_plate_text(None) == ""
    assert normalize_plate_text(float("nan")) == ""
    assert normalize_plate_text("...") == ""


def test_is_plausible_plate() -> None:
    assert is_plausible_plate("苏U757M8")
    assert is_plausible_plate("沪ABR0032")  # 8-character green plate
    assert not is_plausible_plate("苏U757")
    assert not is_plausible_plate("AB12")
    assert not is_plausible_plate("ABCDEFGHIJ")
    assert not is_plausible_plate("")


def test_edit_distance_and_cer() -> None:
    assert edit_distance("苏U757M8", "苏U757M8") == 0
    assert edit_distance("苏U757M8", "苏U757M") == 1  # deletion
    assert edit_distance("苏U757M8", "苏U757M89") == 1  # insertion
    assert edit_distance("苏U757M8", "苏U757N8") == 1  # substitution
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance("", "abc") == 3
    assert edit_distance("abc", "") == 3
    assert character_error_rate("苏U757M8", "苏U757M8") == 0.0
    assert character_error_rate("苏U757M8", "苏U757M") == pytest.approx(1 / 7)
    assert character_error_rate("苏U757M8", "") == 1.0
    assert character_error_rate("苏U757M8", "苏U·757M8") == 0.0  # punctuation ignored


def test_merge_detections_orders_and_deduplicates() -> None:
    boxes = [
        ([[95, 0], [200, 0], [200, 20], [95, 20]], "U757M8", 0.8),
        ([[10, 0], [100, 0], [100, 20], [10, 20]], "苏U·7", 0.9),
    ]
    reading = merge_detections(boxes)
    assert reading.text == "苏U757M8"
    # Overlap "U7" (2 chars) is counted once: 3 chars from box 1 + 4 new chars from box 2.
    assert reading.confidence == pytest.approx((0.9 * 3 + 0.8 * 4) / 7)
    assert reading.fragments == ["苏U7", "U757M8"]


def test_merge_detections_disjoint_and_empty() -> None:
    reading = merge_detections(
        [
            ([[0, 0], [50, 0], [50, 20], [0, 20]], "苏U", 0.9),
            ([[55, 0], [200, 0], [200, 20], [55, 20]], "757M8", 0.7),
        ]
    )
    assert reading.text == "苏U757M8"
    assert reading.raw_text == "苏U 757M8"
    assert merge_detections(None).text == ""
    assert merge_detections([]).confidence == 0.0
    assert merge_detections([([[0, 0]], "...", 0.5)]).text == ""


def test_ocr_reading_dict() -> None:
    reading = OCRReading(text="A", raw_text="A", confidence=0.5, fragments=["A"])
    assert reading.as_dict()["fragments"] == "A"


def test_label_free_score_rewards_coverage_and_confidence() -> None:
    good = [OCRReading("苏U757M8", "", 0.9, [])] * 4
    empty = [OCRReading("", "", 0.0, [])] * 4
    assert ocr._label_free_score(good) == pytest.approx(0.9 * 7)
    assert ocr._label_free_score(empty) == 0.0
    assert ocr._label_free_score([]) == 0.0


def test_summarise_ocr_frame() -> None:
    frame = pd.DataFrame(
        [
            {"exact_match": True, "recognised": True, "edit_distance": 0, "label_length": 7, "confidence": 0.9},
            {"exact_match": False, "recognised": True, "edit_distance": 2, "label_length": 7, "confidence": 0.5},
            {"exact_match": False, "recognised": False, "edit_distance": 7, "label_length": 7, "confidence": 0.0},
        ]
    )
    stats = ocr._summarise_ocr(frame)
    assert stats["n"] == 3
    assert stats["coverage"] == pytest.approx(2 / 3)
    assert stats["exact_match_rate"] == pytest.approx(1 / 3)
    assert stats["mean_cer"] == pytest.approx((0 + 2 + 7) / 21)
    assert stats["character_accuracy"] == pytest.approx(1 - 9 / 21)
    assert stats["mean_edit_distance"] == pytest.approx(3.0)
    assert stats["mean_confidence_all"] == pytest.approx(1.4 / 3)
    assert stats["mean_confidence_recognised"] == pytest.approx(0.7)
    assert 0.0 <= stats["exact_match_ci_low"] <= stats["exact_match_ci_high"] <= 1.0


def test_summarise_ocr_all_empty() -> None:
    frame = pd.DataFrame(
        [{"exact_match": False, "recognised": False, "edit_distance": 7, "label_length": 7, "confidence": 0.0}]
    )
    stats = ocr._summarise_ocr(frame)
    assert stats["coverage"] == 0.0 and stats["mean_cer"] == 1.0
    assert stats["mean_confidence_recognised"] == 0.0
    assert not math.isnan(stats["exact_match_ci_low"])


def test_protocol_fallback_and_save(tmp_path) -> None:
    missing = tmp_path / "missing.json"
    assert ocr.load_ocr_protocol(missing) == "clahe4"
    payload = {"selected_protocol": "raw", "candidates": []}
    path = tmp_path / "protocol.json"
    ocr.save_ocr_protocol(payload, path)
    assert ocr.load_ocr_protocol(path) == "raw"
    assert set(ocr.OCR_PROTOCOLS) == {"raw", "clahe4", "clahe8", "clahe4_x2"}


def test_frontends_return_three_channel_bgr(plate_pair) -> None:
    blur, _ = plate_pair
    for name, frontend in ocr.OCR_PROTOCOLS.items():
        out = frontend(blur)
        assert out.ndim == 3 and out.shape[2] == 3 and out.dtype == np.uint8, name
        if name != "clahe4_x2":
            assert out.shape[:2] == blur.shape
    assert ocr.OCR_PROTOCOLS["clahe4_x2"](blur).shape[:2] == (blur.shape[0] * 2, blur.shape[1] * 2)


def test_failed_ocr_runs_are_reported(tmp_path, synthetic_records, monkeypatch) -> None:
    """evaluate_ocr end-to-end with a stub reader (no RapidOCR dependency)."""

    class StubReader:
        def __init__(self) -> None:
            self.calls = 0

        def read(self, gray: np.ndarray):
            self.calls += 1
            return OCRReading(text="", raw_text="", confidence=0.0, fragments=[])

    labels = pd.DataFrame(
        {
            "id": ["img0", "img3"], "filename": ["img0.jpg", "img3.jpg"], "split": ["test", "test"],
            "illumination": ["low", "normal"], "label": ["苏U757M8", "苏E7M090"], "notes": ["", ""],
        }
    )
    reader = StubReader()
    results, summary = ocr.evaluate_ocr(
        synthetic_records, {"gamma": {"gamma": 0.95}}, labels, protocol="raw", reader=reader,
        methods=["blur", "gamma"], save=False, verbose=False,
    )
    assert reader.calls == 2 * 2  # methods x labels (sharp is not in the explicit method list)
    assert len(results) == 4
    assert (results["exact_match"] == False).all()  # noqa: E712
    assert summary.set_index("method").loc["gamma", "mean_cer"] == 1.0
    assert summary.set_index("method").loc["gamma", "coverage"] == 0.0

    with pytest.raises(ValueError):
        ocr.evaluate_ocr(synthetic_records, {}, labels.assign(id=["missing", "img3"]), protocol="raw", reader=reader, save=False, verbose=False)
