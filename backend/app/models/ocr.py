"""Pydantic schemas for OCR text processing."""

from pydantic import BaseModel, Field


class OCRTextProcessingResult(BaseModel):
    """Structured result produced from raw OCR text."""

    cleaned_text: str = Field(
        ...,
        description="OCR text with normalized whitespace and line breaks.",
    )
    ingredient_section_found: bool = Field(
        ...,
        description="Whether an INGREDIENTS section header was detected.",
    )
    ingredients: list[str] = Field(
        default_factory=list,
        description="Extracted ingredient names in their original order and casing.",
    )
