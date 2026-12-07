
"""Evaluate printed document OCR on synthetic samples."""

import cv2
import numpy as np

from PIL import Image, ImageDraw, ImageFont
from difflib import SequenceMatcher
from app.document_ocr import recognize_text_line


SAMPLES = [
    ("Invoice", "Invoice Number 10245"),
    ("Academic", "Introduction to Machine Learning"),
    ("Financial", "Total Amount Rs. 12500"),
    ("Date", "Date of Issue 07 December 2026"),
    ("General", "Artificial Intelligence and Data Science"),
    ("Heading", "VisionPrint Document Intelligence"),
    ("Receipt", "Payment Received"),
    ("Reference", "Reference Number ABC12345"),
    ("Address", "New Delhi India"),
    ("Quantity", "Quantity 25 Units"),
]


def edit_distance(a, b):

    previous = list(range(len(b) + 1))

    for i, x in enumerate(a, 1):

        current = [i]

        for j, y in enumerate(b, 1):

            current.append(min(
                current[j - 1] + 1,
                previous[j] + 1,
                previous[j - 1] + (x != y)
            ))

        previous = current

    return previous[-1]


def create_document_line(text):

    font = ImageFont.truetype(
        "C:/Windows/Fonts/arial.ttf",
        42
    )

    width = max(900, int(font.getlength(text)) + 80)

    image = Image.new(
        "RGB",
        (width, 100),
        "white"
    )

    draw = ImageDraw.Draw(image)

    draw.text(
        (20, 20),
        text,
        font=font,
        fill="black"
    )

    return cv2.cvtColor(
        np.array(image),
        cv2.COLOR_RGB2BGR
    )


def main():

    results = []
    total_character_errors = 0
    total_characters = 0
    total_word_errors = 0
    total_words = 0

    print("VISIONPRINT OCR EVALUATION")
    print("=" * 50)

    for category, expected in SAMPLES:

        image = create_document_line(expected)

        result = recognize_text_line(image)

        recognized = result["text"]

        reference = expected.casefold()
        prediction = recognized.casefold()

        similarity = SequenceMatcher(
            None,
            reference,
            prediction
        ).ratio() * 100

        char_errors = edit_distance(
            reference,
            prediction
        )

        word_errors = edit_distance(
            reference.split(),
            prediction.split()
        )

        total_character_errors += char_errors
        total_characters += len(reference)

        total_word_errors += word_errors
        total_words += len(reference.split())

        results.append({
            "similarity": similarity,
            "exact": expected == recognized,
            "normalized_match": reference == prediction,
            "time": result["inference_time"]
        })

        print("\nCategory:", category)
        print("Expected:", expected)
        print("Recognized:", recognized)
        print("Similarity:", round(similarity, 2), "%")
        print("Character errors:", char_errors)
        print("Inference:", result["inference_time"], "s")

    count = len(results)

    print("\n" + "=" * 50)
    print("FINAL OCR EVALUATION")
    print("=" * 50)

    print("Total samples:", count)

    print(
        "Average similarity:",
        round(
            sum(r["similarity"] for r in results) / count,
            2
        ),
        "%"
    )

    print(
        "Exact match rate:",
        round(
            sum(r["exact"] for r in results) / count * 100,
            2
        ),
        "%"
    )

    print(
        "Case-insensitive match rate:",
        round(
            sum(r["normalized_match"] for r in results)
            / count * 100,
            2
        ),
        "%"
    )

    print(
        "Character Error Rate:",
        round(
            total_character_errors / total_characters * 100,
            2
        ),
        "%"
    )

    print(
        "Word Error Rate:",
        round(
            total_word_errors / total_words * 100,
            2
        ),
        "%"
    )

    print(
        "Average inference time:",
        round(
            sum(r["time"] for r in results) / count,
            4
        ),
        "seconds"
    )


if __name__ == "__main__":
    main()
