
"""OCR reader for simple single-column printed documents."""

import time
import numpy as np

from .document_inspection import inspect_document
from .document_layout import analyze_document_layout
from .document_ocr import recognize_text_line, MODEL_NAME

MAX_REGIONS = 40


def read_document(image: np.ndarray) -> dict:
    """Read candidate printed text lines from a document."""

    if image is None or image.size == 0:
        raise ValueError("Invalid document image.")

    start = time.perf_counter()

    quality = inspect_document(image)
    layout = analyze_document_layout(image)

    blocks = layout["blocks"]

    recognized_lines = []
    warnings = []

    if len(blocks) > MAX_REGIONS:
        warnings.append(
            "Document exceeds the current text region limit."
        )

    if quality["blank_page"]:
        blocks = []

    for index, block in enumerate(
        blocks[:MAX_REGIONS], start=1
    ):

        x = block["x"]
        y = block["y"]
        w = block["width"]
        h = block["height"]

        crop = image[y:y+h, x:x+w]

        result = recognize_text_line(crop)

        if result["blank"]:
            continue

        recognized_lines.append({
            "line_number": index,
            "text": result["text"],
            "inference_time": result["inference_time"],
            "device": result["device"]
        })

    full_text = "\n".join(
        line["text"]
        for line in recognized_lines
    )

    elapsed = time.perf_counter() - start

    return {
        "analysis_type": "printed_document_ocr",
        "model": MODEL_NAME,
        "quality": quality,
        "candidate_region_count": layout["block_count"],
        "recognized_line_count": len(recognized_lines),
        "word_count": len(full_text.split()),
        "character_count": len(full_text),
        "full_text": full_text,
        "lines": recognized_lines,
        "processing_time": round(elapsed, 4),
        "warnings": warnings
    }
