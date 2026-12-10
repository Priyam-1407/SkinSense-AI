"""Pydantic schemas for ingredient normalization, matching, and confirmation."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class IngredientRecord(BaseModel):
    """Curated knowledge-base entry for a cosmetic ingredient."""

    ingredient_id: str = Field(..., min_length=1, description="Stable unique identifier.")
    inci_name: str = Field(..., min_length=1, description="Canonical INCI ingredient name.")
    common_names: list[str] = Field(
        default_factory=list,
        description="Common non-INCI names for the ingredient.",
    )
    aliases: list[str] = Field(
        default_factory=list,
        description="Known formatting, chemical, or label aliases.",
    )
    category: str = Field(..., min_length=1, description="Primary ingredient category.")
    description: str = Field(..., min_length=1, description="Concise factual ingredient summary.")
    functions: list[str] = Field(
        default_factory=list,
        description="Cosmetic formulation functions.",
    )
    source: str | None = Field(
        default=None,
        description="Authority or catalog source name.",
    )
    reference: str | None = Field(
        default=None,
        description="Reference note or regulatory citation.",
    )

    @field_validator("ingredient_id", "inci_name", "category", "description")
    @classmethod
    def _strip_required_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be empty or whitespace.")
        return cleaned

    @field_validator("common_names", "aliases", "functions")
    @classmethod
    def _clean_string_list(cls, values: list[str]) -> list[str]:
        return [item.strip() for item in values if item and item.strip()]


class NormalizedIngredient(BaseModel):
    """Deterministic normalization output preserving the original OCR name."""

    original_name: str = Field(..., description="Original ingredient string from OCR.")
    normalized_name: str = Field(..., description="Normalized canonical lookup string.")
    lookup_variants: list[str] = Field(
        default_factory=list,
        description="Ordered deterministic variants (e.g. parenthetical splits) for exact matching.",
    )


class MatchCandidate(BaseModel):
    """Candidate knowledge-base match returned for an input ingredient."""

    ingredient_id: str = Field(..., description="Candidate knowledge-base ingredient ID.")
    inci_name: str = Field(..., description="Canonical INCI name of the candidate.")
    matched_term: str = Field(..., description="Knowledge-base term that matched.")
    match_source: Literal[
        "exact_inci",
        "exact_common_name",
        "exact_alias",
        "semantic_vector",
    ] = Field(..., description="Mechanism or field that produced this candidate.")
    similarity_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Similarity score in [0.0, 1.0].",
    )
    category: str = Field(..., description="Candidate ingredient category.")
    functions: list[str] = Field(default_factory=list, description="Candidate functions.")


class IngredientMatchResult(BaseModel):
    """Matching outcome for a single ingredient string."""

    original_name: str = Field(..., description="Original OCR ingredient name preserved verbatim.")
    normalized_name: str = Field(..., description="Deterministically normalized form.")
    status: Literal["exact", "needs_confirmation", "confirmed", "unmatched"] = Field(
        ...,
        description="Resolution state; semantic-only matches require explicit confirmation.",
    )
    requires_confirmation: bool = Field(
        ...,
        description="True when candidate matches are uncertain and await explicit user confirmation.",
    )
    matched_ingredient: IngredientRecord | None = Field(
        default=None,
        description="Resolved ingredient record, populated only for exact or user-confirmed matches.",
    )
    confidence_score: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Confidence/similarity score of the resolved or top candidate match.",
    )
    candidates: list[MatchCandidate] = Field(
        default_factory=list,
        description="Ranked candidate matches for inspection or user confirmation.",
    )


class IngredientMatchingBatchResult(BaseModel):
    """Aggregated matching response for a list of OCR ingredients."""

    total_inputs: int = Field(..., ge=0)
    exact_matches: int = Field(..., ge=0)
    needs_confirmation_count: int = Field(..., ge=0)
    unmatched_count: int = Field(..., ge=0)
    results: list[IngredientMatchResult] = Field(default_factory=list)


class MatchConfirmationRequest(BaseModel):
    """Explicit user confirmation payload for an uncertain ingredient match."""

    original_name: str = Field(..., min_length=1, description="Original OCR ingredient name.")
    selected_ingredient_id: str | None = Field(
        default=None,
        description="Selected ingredient_id from candidates, or None when rejecting.",
    )
    rejected: bool = Field(
        default=False,
        description="Set True when the user explicitly rejects all candidates.",
    )
    note: str | None = Field(
        default=None,
        description="Optional user confirmation note.",
    )


class MatchConfirmationResponse(BaseModel):
    """Outcome after applying explicit user confirmation or rejection."""

    original_name: str
    normalized_name: str
    status: Literal["confirmed", "unmatched"]
    confirmed_ingredient: IngredientRecord | None = None
    message: str
