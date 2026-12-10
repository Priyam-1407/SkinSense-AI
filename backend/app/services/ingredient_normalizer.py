"""Deterministic ingredient name normalization helpers."""

import re
import unicodedata

from app.models.matching import NormalizedIngredient

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200d\ufeff]")
_DASH_VARIANTS_RE = re.compile(r"[–—−]")
_WHITESPACE_RE = re.compile(r"\s+")
_HYPHEN_SPACE_RE = re.compile(r"\s*-\s*")
_SLASH_SPACE_RE = re.compile(r"\s*/\s*")
_OPEN_PAREN_RE = re.compile(r"\s*\(\s*")
_CLOSE_PAREN_RE = re.compile(r"\s*\)\s*")
_EDGE_PUNCT_RE = re.compile(r"^[\s.,;:•·*▪|~_]+|[\s.,;:•·*▪|~_]+$")
_PAREN_SEGMENT_RE = re.compile(r"\(([^()]+)\)")
_COMPACT_RE = re.compile(r"[\s\-]+")


def normalize_text_for_matching(raw_name: str) -> str:
    """Normalize an ingredient string deterministically without mutating chemical prefixes."""
    if not isinstance(raw_name, str):
        raise TypeError("raw_name must be a string.")

    text = unicodedata.normalize("NFKC", raw_name)
    text = _ZERO_WIDTH_RE.sub("", text)
    text = _DASH_VARIANTS_RE.sub("-", text)
    text = _EDGE_PUNCT_RE.sub("", text)
    text = text.casefold()
    text = _HYPHEN_SPACE_RE.sub("-", text)
    text = _SLASH_SPACE_RE.sub("/", text)
    text = _OPEN_PAREN_RE.sub(" (", text)
    text = _CLOSE_PAREN_RE.sub(") ", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    text = _EDGE_PUNCT_RE.sub("", text)
    return text


def compact_lookup_key(normalized_name: str) -> str:
    """Fold spaces and hyphens for deterministic formatting-variant lookup."""
    return _COMPACT_RE.sub("", normalized_name)


def normalize_ingredient_name(raw_name: str) -> NormalizedIngredient:
    """Return normalized form and deterministic lookup variants while preserving ``raw_name``."""
    normalized = normalize_text_for_matching(raw_name)
    if not normalized:
        return NormalizedIngredient(
            original_name=raw_name,
            normalized_name="",
            lookup_variants=[],
        )

    variants: list[str] = []

    def _add_variant(term: str) -> None:
        cleaned = term.strip()
        if cleaned and cleaned not in variants:
            variants.append(cleaned)

    _add_variant(normalized)

    # Extract outer base name and parenthetical aliases (e.g., "water (aqua)" -> "water", "aqua")
    paren_contents = [match.group(1).strip() for match in _PAREN_SEGMENT_RE.finditer(normalized)]
    if paren_contents:
        without_parens = _WHITESPACE_RE.sub(" ", _PAREN_SEGMENT_RE.sub(" ", normalized)).strip()
        without_parens = _EDGE_PUNCT_RE.sub("", without_parens)
        _add_variant(without_parens)
        for inner in paren_contents:
            if len(inner) >= 2:
                _add_variant(inner)

    return NormalizedIngredient(
        original_name=raw_name,
        normalized_name=normalized,
        lookup_variants=variants,
    )
