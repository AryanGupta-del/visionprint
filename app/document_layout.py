
"""Layout analysis for scanned documents."""

import cv2
import numpy as np


def analyze_document_layout(image: np.ndarray) -> dict:
    """Identify candidate text blocks in a scanned page."""

    if image is None or image.size == 0:
        raise ValueError("Invalid document image.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape

    _, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (max(5, width // 40), 3)
    )

    connected = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        kernel
    )

    contours, _ = cv2.findContours(
        connected,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    blocks = []

    for contour in contours:

        x, y, w, h = cv2.boundingRect(contour)

        if w < 20 or h < 5:
            continue

        if w * h > width * height * 0.8:
            continue

        blocks.append({
            "type": "candidate_text_block",
            "x": int(x),
            "y": int(y),
            "width": int(w),
            "height": int(h)
        })

    blocks.sort(key=lambda block: (block["y"], block["x"]))

    return {
        "analysis_type": "document_layout",
        "method": "opencv_baseline",
        "width": width,
        "height": height,
        "block_count": len(blocks),
        "blocks": blocks
    }
