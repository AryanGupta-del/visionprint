
"""Unit tests for printed document reader."""

import cv2
import numpy as np
import pytest

from app.document_reader import read_document


def create_blank_document():

    return np.full(
        (800, 1000, 3),
        255,
        dtype=np.uint8
    )


def create_invoice():

    image = create_blank_document()

    lines = [
        "SAMPLE INVOICE",
        "Invoice Number 10245",
        "Payment Received"
    ]

    for index, line in enumerate(lines):

        cv2.putText(
            image,
            line,
            (50, 100 + index * 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 0),
            2
        )

    return image


def mock_ocr(image):

    return {
        "text": "SAMPLE TEXT",
        "blank": False,
        "device": "cpu",
        "inference_time": 0.01
    }


def test_invalid_document():

    with pytest.raises(ValueError):
        read_document(None)


def test_empty_document():

    image = np.empty(
        (0, 0, 3),
        dtype=np.uint8
    )

    with pytest.raises(ValueError):
        read_document(image)


def test_blank_document():

    result = read_document(
        create_blank_document()
    )

    assert result["quality"]["blank_page"] is True
    assert result["recognized_line_count"] == 0
    assert result["full_text"] == ""


def test_blank_document_skips_ocr(monkeypatch):

    def unexpected_ocr(image):
        pytest.fail("Blank document should skip OCR")

    monkeypatch.setattr(
        "app.document_reader.recognize_text_line",
        unexpected_ocr
    )

    result = read_document(
        create_blank_document()
    )

    assert result["lines"] == []


def test_document_recognition(monkeypatch):

    monkeypatch.setattr(
        "app.document_reader.recognize_text_line",
        mock_ocr
    )

    result = read_document(create_invoice())

    assert result["recognized_line_count"] > 0
    assert "SAMPLE TEXT" in result["full_text"]


def test_document_word_count(monkeypatch):

    monkeypatch.setattr(
        "app.document_reader.recognize_text_line",
        mock_ocr
    )

    result = read_document(create_invoice())

    assert result["word_count"] == len(
        result["full_text"].split()
    )


def test_document_character_count(monkeypatch):

    monkeypatch.setattr(
        "app.document_reader.recognize_text_line",
        mock_ocr
    )

    result = read_document(create_invoice())

    assert result["character_count"] == len(
        result["full_text"]
    )


def test_document_report_structure():

    result = read_document(
        create_blank_document()
    )

    required_fields = {
        "analysis_type",
        "model",
        "quality",
        "candidate_region_count",
        "recognized_line_count",
        "word_count",
        "character_count",
        "full_text",
        "lines",
        "processing_time",
        "warnings"
    }

    assert required_fields.issubset(result)
    assert result["processing_time"] >= 0
