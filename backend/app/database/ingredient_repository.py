"""Ingredient knowledge-base repository and deterministic lookup index."""

from collections.abc import Sequence
import json
from pathlib import Path
from typing import Literal

from pydantic import ValidationError

from app.config import get_matching_settings
from app.models.matching import IngredientRecord, MatchCandidate
from app.services.ingredient_normalizer import (
    compact_lookup_key,
    normalize_ingredient_name,
    normalize_text_for_matching,
)

MatchSourceType = Literal["exact_inci", "exact_common_name", "exact_alias"]


class IngredientRepositoryError(Exception):
    """Raised when the ingredient knowledge base cannot be loaded or validated."""


class IngredientRepository:
    """In-memory repository backed by the curated JSON ingredient knowledge base."""

    def __init__(
        self,
        kb_path: Path | None = None,
        records: Sequence[IngredientRecord] | None = None,
    ) -> None:
        self._kb_path = kb_path or get_matching_settings().kb_path
        self._records: list[IngredientRecord] = []
        self._by_id: dict[str, IngredientRecord] = {}
        self._exact_index: dict[str, list[tuple[IngredientRecord, str, MatchSourceType]]] = {}
        self._compact_index: dict[str, list[tuple[IngredientRecord, str, MatchSourceType]]] = {}

        loaded_records = (
            list(records) if records is not None else self._load_from_json(self._kb_path)
        )
        self._build_indexes(loaded_records)

    @property
    def kb_path(self) -> Path:
        return self._kb_path

    def _load_from_json(self, path: Path) -> list[IngredientRecord]:
        if not path.exists():
            raise IngredientRepositoryError(f"Ingredient knowledge base not found: {path}")
        if not path.is_file():
            raise IngredientRepositoryError(f"Ingredient knowledge base path is not a file: {path}")

        try:
            raw_text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise IngredientRepositoryError("Failed to read ingredient knowledge base file.") from exc

        try:
            payload = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise IngredientRepositoryError("Ingredient knowledge base contains invalid JSON.") from exc

        if not isinstance(payload, list):
            raise IngredientRepositoryError("Ingredient knowledge base JSON root must be a list.")

        records: list[IngredientRecord] = []
        for idx, item in enumerate(payload):
            if not isinstance(item, dict):
                raise IngredientRepositoryError(
                    f"Knowledge-base entry at index {idx} must be an object."
                )
            try:
                records.append(IngredientRecord.model_validate(item))
            except ValidationError as exc:
                raise IngredientRepositoryError(
                    f"Invalid knowledge-base entry at index {idx}."
                ) from exc

        return records

    def _index_term(
        self,
        record: IngredientRecord,
        raw_term: str,
        match_source: MatchSourceType,
    ) -> None:
        normalized = normalize_text_for_matching(raw_term)
        if not normalized:
            return
        entry = (record, raw_term, match_source)
        self._exact_index.setdefault(normalized, []).append(entry)

        compact = compact_lookup_key(normalized)
        if compact:
            self._compact_index.setdefault(compact, []).append(entry)

    def _build_indexes(self, records: Sequence[IngredientRecord]) -> None:
        for record in records:
            key_id = record.ingredient_id.casefold()
            if key_id in self._by_id:
                raise IngredientRepositoryError(
                    f"Duplicate ingredient_id '{record.ingredient_id}' in knowledge base."
                )
            self._by_id[key_id] = record
            self._records.append(record)

            self._index_term(record, record.inci_name, "exact_inci")
            for common_name in record.common_names:
                self._index_term(record, common_name, "exact_common_name")
            for alias in record.aliases:
                self._index_term(record, alias, "exact_alias")

    def count(self) -> int:
        return len(self._records)

    def list_all(self) -> list[IngredientRecord]:
        return list(self._records)

    def get_by_id(self, ingredient_id: str) -> IngredientRecord | None:
        if not ingredient_id or not isinstance(ingredient_id, str):
            return None
        return self._by_id.get(ingredient_id.strip().casefold())

    def find_exact_matches(self, raw_name: str) -> list[MatchCandidate]:
        """Find exact normalized matches against INCI names, common names, or aliases."""
        normalized = normalize_ingredient_name(raw_name)
        if not normalized.normalized_name:
            return []

        source_priority: dict[MatchSourceType, int] = {
            "exact_inci": 0,
            "exact_common_name": 1,
            "exact_alias": 2,
        }

        collected: dict[str, tuple[int, MatchCandidate]] = {}

        def _consider_hits(hits: list[tuple[IngredientRecord, str, MatchSourceType]]) -> None:
            for record, matched_term, match_source in hits:
                priority = source_priority[match_source]
                existing = collected.get(record.ingredient_id)
                if existing is not None and existing[0] <= priority:
                    continue
                collected[record.ingredient_id] = (
                    priority,
                    MatchCandidate(
                        ingredient_id=record.ingredient_id,
                        inci_name=record.inci_name,
                        matched_term=matched_term,
                        match_source=match_source,
                        similarity_score=1.0,
                        category=record.category,
                        functions=list(record.functions),
                    ),
                )

        for variant in normalized.lookup_variants:
            _consider_hits(self._exact_index.get(variant, []))

        if not collected:
            for variant in normalized.lookup_variants:
                compact = compact_lookup_key(variant)
                if compact:
                    _consider_hits(self._compact_index.get(compact, []))

        ordered = sorted(collected.values(), key=lambda pair: (pair[0], pair[1].inci_name))
        return [candidate for _, candidate in ordered]

    @staticmethod
    def get_searchable_terms(record: IngredientRecord) -> list[str]:
        """Return deduplicated searchable names for embedding generation in Phase 2."""
        terms: list[str] = []
        seen: set[str] = set()
        for term in [record.inci_name, *record.common_names, *record.aliases]:
            key = normalize_text_for_matching(term)
            if key and key not in seen:
                seen.add(key)
                terms.append(term)
        return terms
