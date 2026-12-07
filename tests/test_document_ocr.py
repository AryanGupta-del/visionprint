
"""Unit tests for printed document OCR."""

import cv2
import numpy as np
import pytest

from PIL import Image

from app.document_ocr import (
    prepare_text_line,
    recognize_text_line,
    MODEL_NAME
)


def create_text_image():
    """Create a synthetic printed document line."""

    image = np.full(
        (100, 900, 3),
        255,
        dtype=np.uint8
    )

    cv2.putText(
        image,
        "Invoice Number 10245",
        (20, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (0, 0, 0),
        2
    )

    return image


def test_blank_image_preprocessing():

    image = np.full(
        (100, 900, 3),
        255,
        dtype=np.uint8
    )

    assert prepare_text_line(image) is None


def test_invalid_image():

    with pytest.raises(ValueError):
        prepare_text_line(None)


def test_empty_image():

    image = np.empty(
        (0, 0, 3),
        dtype=np.uint8
    )

    with pytest.raises(ValueError):
        prepare_text_line(image)


def test_text_preprocessing():

    image = create_text_image()

    result = prepare_text_line(image)

    assert isinstance(result, Image.Image)
    assert result.mode == "RGB"


def test_whitespace_removal():

    image = create_text_image()

    result = prepare_text_line(image)

    assert result.width < image.shape[1]


def test_padding():

    image = create_text_image()

    result = np.array(
        prepare_text_line(image)
    )

    assert np.all(result[:12] == 255)
    assert np.all(result[-12:] == 255)
    assert np.all(result[:, :12] == 255)
    assert np.all(result[:, -12:] == 255)


def test_blank_ocr_result():

    image = np.full(
        (100, 900, 3),
        255,
        dtype=np.uint8
    )

    result = recognize_text_line(image)

    assert result["text"] == ""
    assert result["blank"] is True
    assert result["model"] == MODEL_NAME
    assert result["device"] is None
    assert result["inference_time"] == 0.0


def test_blank_skips_model_loading(monkeypatch):

    def unexpected_model_load():
        pytest.fail("Blank image should not load model")

    monkeypatch.setattr(
        "app.document_ocr.load_ocr_model",
        unexpected_model_load
    )

    image = np.full(
        (100, 900, 3),
        255,
        dtype=np.uint8
    )

    result = recognize_text_line(image)

    assert result["blank"] is True
