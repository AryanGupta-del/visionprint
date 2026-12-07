
"""API endpoints for document quality inspection and OCR."""

from fastapi import (
    APIRouter,
    File,
    HTTPException,
    UploadFile,
)
from starlette.concurrency import run_in_threadpool

from .document_inspection import inspect_document
from .document_reader import read_document

from .preprocessing import (
    validate_and_load,
    ImageError,
    MAX_BYTES,
)

router = APIRouter(
    prefix="/api/v2/inspection",
    tags=["Inspection"],
)


@router.get("/health")
def inspection_health():
    return {
        "status": "ok",
        "module": "inspection",
        "available_features": [
            "document_quality",
            "document_ocr",
        ],
    }


@router.post("/document")
async def document_quality(
    image: UploadFile = File(...)
):
    """Inspect the quality of an uploaded document."""

    try:
        data = await image.read(MAX_BYTES + 1)

        img = validate_and_load(
            data,
            image.filename or ""
        )

        result = inspect_document(img)
        result["filename"] = image.filename

        return result

    except ImageError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc


@router.post("/document/ocr")
async def document_ocr(
    image: UploadFile = File(...)
):
    """Extract printed text from an uploaded document."""

    try:
        data = await image.read(MAX_BYTES + 1)

        img = validate_and_load(
            data,
            image.filename or ""
        )

        result = await run_in_threadpool(
            read_document, img
        )

        result["filename"] = image.filename

        return result

    except ImageError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="Document text extraction failed."
        ) from exc

