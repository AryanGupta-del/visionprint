
"""Printed document text recognition using TrOCR."""

import time
from functools import lru_cache
from threading import Lock

import cv2
import numpy as np
import torch

from PIL import Image
from transformers import (
    TrOCRProcessor,
    VisionEncoderDecoderModel
)

MODEL_NAME = "microsoft/trocr-small-printed"

_inference_lock = Lock()


@lru_cache(maxsize=1)
def load_ocr_model():
    """Load and cache the printed document OCR model."""

    device = "cuda" if torch.cuda.is_available() else "cpu"

    processor = TrOCRProcessor.from_pretrained(MODEL_NAME)

    model = VisionEncoderDecoderModel.from_pretrained(
        MODEL_NAME
    ).to(device)

    model.eval()

    return processor, model, device


def prepare_text_line(image: np.ndarray):
    """Prepare a single printed document text line."""

    if image is None or image.size == 0:
        raise ValueError("Invalid document image.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    points = cv2.findNonZero(
        (gray < 200).astype(np.uint8)
    )

    if points is None:
        return None

    x, y, w, h = cv2.boundingRect(points)

    cropped = gray[y:y+h, x:x+w]

    padded = cv2.copyMakeBorder(
        cropped,
        12, 12, 12, 12,
        cv2.BORDER_CONSTANT,
        value=255
    )

    return Image.fromarray(padded).convert("RGB")


def recognize_text_line(image: np.ndarray) -> dict:
    """Recognize text from one printed document line."""

    prepared = prepare_text_line(image)

    if prepared is None:
        return {
            "text": "",
            "blank": True,
            "model": MODEL_NAME,
            "device": None,
            "inference_time": 0.0
        }

    with _inference_lock:

        processor, model, device = load_ocr_model()

        pixel_values = processor(
            images=prepared,
            return_tensors="pt"
        ).pixel_values.to(device)

        if device == "cuda":
            torch.cuda.synchronize()

        start = time.perf_counter()

        with torch.inference_mode():

            generated_ids = model.generate(
                pixel_values,
                max_new_tokens=64,
                num_beams=1,
                do_sample=False
            )

        if device == "cuda":
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - start

        text = processor.batch_decode(
            generated_ids,
            skip_special_tokens=True
        )[0].strip()

    return {
        "text": text,
        "blank": False,
        "model": MODEL_NAME,
        "device": device,
        "inference_time": round(elapsed, 4)
    }
