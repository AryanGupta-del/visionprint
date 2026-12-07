
import cv2
import numpy as np
import pytest

from app.document_layout import analyze_document_layout


def create_document():
    return np.full((600, 800, 3), 255, dtype=np.uint8)


def test_blank_document_layout():

    image = create_document()

    result = analyze_document_layout(image)

    assert result["block_count"] == 0
    assert result["blocks"] == []


def test_single_text_block():

    image = create_document()

    cv2.putText(
        image,
        "VISIONPRINT DOCUMENT",
        (40, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 0),
        2
    )

    result = analyze_document_layout(image)

    assert result["block_count"] == 1


def test_multiple_text_blocks():

    image = create_document()

    for y in [80, 160, 240]:

        cv2.putText(
            image,
            "Sample document text",
            (40, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 0),
            2
        )

    result = analyze_document_layout(image)

    assert result["block_count"] == 3


def test_document_dimensions():

    image = create_document()

    result = analyze_document_layout(image)

    assert result["width"] == 800
    assert result["height"] == 600


def test_invalid_document():

    with pytest.raises(ValueError):
        analyze_document_layout(None)


def test_bounding_box_validity():

    image = create_document()

    cv2.putText(
        image,
        "Document layout test",
        (40, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 0),
        2
    )

    result = analyze_document_layout(image)

    assert result["block_count"] > 0

    for block in result["blocks"]:

        assert block["x"] >= 0
        assert block["y"] >= 0

        assert block["width"] > 0
        assert block["height"] > 0

        assert block["x"] + block["width"] <= 800
        assert block["y"] + block["height"] <= 600
