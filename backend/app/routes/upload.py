"""Product image upload routes."""

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from app.config import UploadSettings, get_upload_settings
from app.models.upload import ImageUploadResponse
from app.services.image_upload import (
    UploadStorageError,
    UploadValidationError,
    save_product_image,
)

router = APIRouter(tags=["Uploads"])


@router.post(
    "/upload",
    response_model=ImageUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a product image",
    description=(
        "Accepts a JPEG, PNG, or WEBP image via multipart/form-data, validates "
        "its binary signature and streaming size limit, and stores it under a "
        "server-generated UUID filename."
    ),
)
async def upload_image(
    file: UploadFile = File(...),
    settings: UploadSettings = Depends(get_upload_settings),
) -> ImageUploadResponse:
    """Handle multipart product image uploads."""
    try:
        return await save_product_image(file, settings=settings)
    except UploadValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    except UploadStorageError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=exc.detail,
        ) from exc
    finally:
        await file.close()
