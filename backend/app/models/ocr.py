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
        description="Extracted verified main ingredient names in their original order and casing.",
    )
    labeled_ingredients: dict[str, list[str]] = Field(
        default_factory=dict,
        description=(
            "Ingredient items grouped under detected sub-labels "
            "(for example, {'May Contain': ['CI 77891', 'CI 77491']})."
        ),
    )
    malformed_candidates: list[str] = Field(
        default_factory=list,
        description=(
            "Candidates excluded from verified ingredients due to structural OCR "
            "issues such as unmatched parentheses."
        ),
    )
