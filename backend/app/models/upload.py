"""Pydantic response schemas for image upload endpoints."""

from pydantic import BaseModel, Field


class ImageUploadResponse(BaseModel):
    """Structured response returned after a product image upload succeeds."""

    message: str = Field(..., description="Human-readable upload status message.")
    file_id: str = Field(..., description="Server-generated unique identifier for the image.")
    filename: str = Field(..., description="Server-generated unique filename stored on disk.")
    original_filename: str | None = Field(
        default=None,
        description="Sanitized basename of the client-supplied filename, if provided.",
    )
    content_type: str = Field(..., description="Signature-verified MIME type of the image.")
    size_bytes: int = Field(..., ge=1, description="Exact size of the stored image in bytes.")
    storage_path: str = Field(
        ...,
        description="Relative storage path within the upload root (never an absolute host path).",
    )
