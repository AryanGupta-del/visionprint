
"""Document image quality inspection."""

import cv2
import numpy as np


def inspect_document(image: np.ndarray) -> dict:
    """Assess the visual quality of a scanned document."""

    if image is None or image.size == 0:
        raise ValueError("Invalid document image.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    height, width = gray.shape

    # Brightness and contrast
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))

    # Blur assessment
    sharpness = float(
        cv2.Laplacian(gray, cv2.CV_64F).var()
    )

    # Estimate dark content coverage
    dark_pixels = np.count_nonzero(gray < 180)
    content_ratio = float(dark_pixels / gray.size)

    issues = []

    is_blank = content_ratio < 0.005 and contrast < 10

    if is_blank:
        issues.append("Possible blank page")

    if brightness < 80:
        issues.append("Underexposed document")

    if brightness > 245 and not is_blank:
        issues.append("Possible overexposure")

    if contrast < 25 and not is_blank:
        issues.append("Low contrast")

    if sharpness < 100 and not is_blank:
        issues.append("Possible blurry document")

    # Heuristic quality scores
    brightness_score = float(
        np.clip(100 - abs(brightness - 210), 0, 100)
    )

    contrast_score = float(
        np.clip(contrast / 50 * 100, 0, 100)
    )

    sharpness_score = float(
        np.clip(sharpness / 300 * 100, 0, 100)
    )

    quality_score = (
        0.30 * brightness_score
        + 0.30 * contrast_score
        + 0.40 * sharpness_score
    )

    if is_blank:
        quality_score = 0.0

    if quality_score >= 80:
        grade = "GOOD"
    elif quality_score >= 50:
        grade = "FAIR"
    else:
        grade = "POOR"

    return {
        "inspection_type": "document_quality",
        "width": width,
        "height": height,
        "brightness": round(brightness, 2),
        "contrast": round(contrast, 2),
        "sharpness": round(sharpness, 2),
        "content_percentage": round(content_ratio * 100, 2),
        "blank_page": bool(is_blank),
        "quality_score": round(quality_score, 2),
        "grade": grade,
        "issues": issues,
        "recommendation": (
            "Review or rescan the document."
            if issues
            else "No obvious scan quality issues detected."
        ),
    }
