"""Ingredient matching orchestrator with explicit confirmation for uncertain matches."""

from collections.abc import Sequence

from app.config import MatchingSettings, get_matching_settings
from app.models.matching import (
    IngredientMatchingBatchResult,
    IngredientMatchResult,
    MatchCandidate,
    MatchConfirmationRequest,
    MatchConfirmationResponse,
)
from app.services.ingredient_normalizer import normalize_ingredient_name
from app.services.matching_interfaces import (
    IngredientKnowledgeRepository,
    TextEmbedder,
    VectorIndex,
)


class IngredientMatcherError(Exception):
    """Base error for ingredient matching and confirmation operations."""


class IngredientNotFoundError(IngredientMatcherError):
    """Raised when confirming a match against an unknown ingredient_id."""


class IngredientMatcher:
    """Matches OCR ingredient names via exact lookup and optional vector similarity search."""

    def __init__(
        self,
        repository: IngredientKnowledgeRepository,
        embedder: TextEmbedder | None = None,
        vector_index: VectorIndex | None = None,
        settings: MatchingSettings | None = None,
    ) -> None:
        self._repository = repository
        self._embedder = embedder
        self._vector_index = vector_index
        self._settings = settings or get_matching_settings()

    def _semantic_candidates(self, normalized_name: str) -> list[MatchCandidate]:
        if (
            not normalized_name
            or self._embedder is None
            or self._vector_index is None
            or self._vector_index.size() <= 0
        ):
            return []

        vectors = self._embedder.encode([normalized_name])
        if not vectors:
            return []

        hits = self._vector_index.search(
            query_vector=vectors[0],
            top_k=self._settings.top_k_candidates,
        )

        best_by_id: dict[str, MatchCandidate] = {}
        for hit in hits:
            clamped_score = max(0.0, min(1.0, float(hit.similarity_score)))
            if clamped_score < self._settings.min_similarity_threshold:
                continue
            record = self._repository.get_by_id(hit.ingredient_id)
            if record is None:
                continue

            existing = best_by_id.get(record.ingredient_id)
            if existing is not None and existing.similarity_score >= clamped_score:
                continue

            best_by_id[record.ingredient_id] = MatchCandidate(
                ingredient_id=record.ingredient_id,
                inci_name=record.inci_name,
                matched_term=hit.matched_term,
                match_source="semantic_vector",
                similarity_score=clamped_score,
                category=record.category,
                functions=list(record.functions),
            )

        ranked = sorted(
            best_by_id.values(),
            key=lambda candidate: (-candidate.similarity_score, candidate.inci_name),
        )
        return ranked[: self._settings.top_k_candidates]

    def match_ingredient(self, raw_name: str) -> IngredientMatchResult:
        """Match a single ingredient string while preserving ``raw_name``."""
        normalized = normalize_ingredient_name(raw_name)
        if not normalized.normalized_name:
            return IngredientMatchResult(
                original_name=raw_name,
                normalized_name="",
                status="unmatched",
                requires_confirmation=False,
                matched_ingredient=None,
                confidence_score=None,
                candidates=[],
            )

        exact_candidates = self._repository.find_exact_matches(raw_name)
        if len(exact_candidates) == 1:
            candidate = exact_candidates[0]
            record = self._repository.get_by_id(candidate.ingredient_id)
            return IngredientMatchResult(
                original_name=raw_name,
                normalized_name=normalized.normalized_name,
                status="exact",
                requires_confirmation=False,
                matched_ingredient=record,
                confidence_score=1.0,
                candidates=exact_candidates,
            )

        if len(exact_candidates) > 1:
            return IngredientMatchResult(
                original_name=raw_name,
                normalized_name=normalized.normalized_name,
                status="needs_confirmation",
                requires_confirmation=True,
                matched_ingredient=None,
                confidence_score=1.0,
                candidates=exact_candidates,
            )

        semantic_candidates = self._semantic_candidates(normalized.normalized_name)
        if semantic_candidates:
            # Never auto-promote semantic matches as identical; require explicit user confirmation.
            return IngredientMatchResult(
                original_name=raw_name,
                normalized_name=normalized.normalized_name,
                status="needs_confirmation",
                requires_confirmation=True,
                matched_ingredient=None,
                confidence_score=semantic_candidates[0].similarity_score,
                candidates=semantic_candidates,
            )

        return IngredientMatchResult(
            original_name=raw_name,
            normalized_name=normalized.normalized_name,
            status="unmatched",
            requires_confirmation=False,
            matched_ingredient=None,
            confidence_score=None,
            candidates=[],
        )

    def match_ingredients(self, raw_names: Sequence[str]) -> IngredientMatchingBatchResult:
        """Match a sequence of OCR ingredient strings in original order."""
        results = [self.match_ingredient(name) for name in raw_names]
        exact_count = sum(1 for item in results if item.status == "exact")
        confirm_count = sum(1 for item in results if item.status == "needs_confirmation")
        unmatched_count = sum(1 for item in results if item.status == "unmatched")

        return IngredientMatchingBatchResult(
            total_inputs=len(results),
            exact_matches=exact_count,
            needs_confirmation_count=confirm_count,
            unmatched_count=unmatched_count,
            results=results,
        )

    
    def confirm_match(self, request: MatchConfirmationRequest) -> MatchConfirmationResponse:
        """Apply explicit user confirmation or rejection for an uncertain ingredient match."""
        normalized = normalize_ingredient_name(request.original_name)

        if request.rejected or not request.selected_ingredient_id:
            return MatchConfirmationResponse(
                original_name=request.original_name,
                normalized_name=normalized.normalized_name,
                status="unmatched",
                confirmed_ingredient=None,
                message="Match rejected by user; ingredient remains unmatched.",
            )

        record = self._repository.get_by_id(request.selected_ingredient_id)

        if record is None:
            raise IngredientNotFoundError(
                f"Unknown ingredient_id '{request.selected_ingredient_id}'."
            )

        # Recalculate valid candidates for the original ingredient.
        match_result = self.match_ingredient(request.original_name)

        valid_ids = {
            candidate.ingredient_id
            for candidate in match_result.candidates
        }

        if match_result.matched_ingredient is not None:
            valid_ids.add(match_result.matched_ingredient.ingredient_id)

        if request.selected_ingredient_id not in valid_ids:
            return MatchConfirmationResponse(
                original_name=request.original_name,
                normalized_name=normalized.normalized_name,
                status="unmatched",
                confirmed_ingredient=None,
                message="Selected ingredient is not a valid candidate for this input.",
            )

        return MatchConfirmationResponse(
            original_name=request.original_name,
            normalized_name=normalized.normalized_name,
            status="confirmed",
            confirmed_ingredient=record,
            message=f"Confirmed match to '{record.inci_name}'.",
        )
