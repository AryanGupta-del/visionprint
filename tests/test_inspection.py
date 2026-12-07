
import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.main import app
from app.document_inspection import inspect_document

client = TestClient(app)


def test_blank_document():
    image = np.full((500, 500, 3), 255, dtype=np.uint8)

    result = inspect_document(image)

    assert result["blank_page"] is True
    assert result["quality_score"] == 0.0
    assert result["grade"] == "POOR"


def test_document_with_text():
    image = np.full((500, 500, 3), 255, dtype=np.uint8)

    cv2.putText(
        image,
        "VisionPrint AI",
        (30, 200),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.5,
        (0, 0, 0),
        3,
    )

    result = inspect_document(image)

    assert result["blank_page"] is False
    assert result["content_percentage"] > 0
    assert 0 <= result["quality_score"] <= 100


def test_inspection_health():
    response = client.get("/api/v2/inspection/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_document_api():
    image = np.full((500, 500, 3), 255, dtype=np.uint8)

    success, encoded = cv2.imencode(".png", image)
    assert success

    response = client.post(
        "/api/v2/inspection/document",
        files={
            "image": (
                "document.png",
                encoded.tobytes(),
                "image/png",
            )
        },
    )

    assert response.status_code == 200
    assert response.json()["blank_page"] is True


def test_invalid_document_upload():
    response = client.post(
        "/api/v2/inspection/document",
        files={
            "image": (
                "invalid.png",
                b"invalid image data",
                "image/png",
            )
        },
    )

    assert response.status_code == 400
