"""Unit tests for ingredient matching orchestrator and Phase 2 interfaces."""

from collections.abc import Sequence
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import DEFAULT_INGREDIENTS_KB_PATH, MatchingSettings
from app.database.ingredient_repository import IngredientRepository
from app.models.matching import IngredientRecord, MatchConfirmationRequest
from app.services.ingredient_matcher import (
    IngredientMatcher,
    IngredientNotFoundError,
)
from app.services.matching_interfaces import VectorEntryMetadata, VectorSearchHit


class StubEmbedder:
    """Deterministic stub implementing ``TextEmbedder`` without ML dependencies."""

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


class StubVectorIndex:
    """Deterministic stub implementing ``VectorIndex`` for Phase 1 contract tests."""

    def __init__(self, hits: list[VectorSearchHit]) -> None:
        self._hits = hits

    def add(
        self,
        vectors: Sequence[Sequence[float]],
        metadata: Sequence[VectorEntryMetadata],
    ) -> None:
        return None

    def search(self, query_vector: Sequence[float], top_k: int) -> list[VectorSearchHit]:
        return self._hits[:top_k]

    def size(self) -> int:
        return len(self._hits)


class TestIngredientMatcher(unittest.TestCase):
    def setUp(self) -> None:
        self.repo = IngredientRepository()
        self.settings = MatchingSettings(
            kb_path=DEFAULT_INGREDIENTS_KB_PATH,
            min_similarity_threshold=0.70,
            top_k_candidates=5,
        )

    def test_matches_all_actual_test_product_ingredients_preserving_order(self) -> None:
        ocr_ingredients = [
            "Aqua",
            "Niacinamide",
            "1,3-Propanediol",
            "Ethoxydiglycol",
            "Glycerin",
            "Zinc PCA",
            "Dimethyl Isosorbide",
            "Pentylene Glycol",
            "Xanthan Gum",
            "Hydroxyethyl Cellulose",
            "Algin",
            "Phenoxyethanol",
            "Sodium Benzoate",
            "Ethylhexylglycerin",
            "Calcium Chloride",
            "Potassium Sorbate",
            "Citric Acid",
        ]
        matcher = IngredientMatcher(repository=self.repo, settings=self.settings)
        batch = matcher.match_ingredients(ocr_ingredients)

        self.assertEqual(batch.total_inputs, 17)
        self.assertEqual(batch.exact_matches, 17)
        self.assertEqual(batch.needs_confirmation_count, 0)
        self.assertEqual(batch.unmatched_count, 0)
        self.assertEqual(
            [item.original_name for item in batch.results],
            ocr_ingredients,
        )
        self.assertEqual(
            batch.results[2].matched_ingredient.inci_name,  # type: ignore[union-attr]
            "Propanediol",
        )
        self.assertEqual(batch.results[2].original_name, "1,3-Propanediol")

    def test_semantic_candidates_always_require_user_confirmation(self) -> None:
        stub_hits = [
            VectorSearchHit(
                ingredient_id="niacinamide",
                matched_term="Vitamin B3",
                similarity_score=0.89,
            ),
            VectorSearchHit(
                ingredient_id="panthenol",
                matched_term="Provitamin B5",
                similarity_score=0.72,
            ),
            VectorSearchHit(
                ingredient_id="citric_acid",
                matched_term="Citric Acid",
                similarity_score=0.40,  # Below threshold 0.70
            ),
        ]
        matcher = IngredientMatcher(
            repository=self.repo,
            embedder=StubEmbedder(),
            vector_index=StubVectorIndex(stub_hits),
            settings=self.settings,
        )

        # Misspelled OCR input that fails exact lookup but matches semantic candidates
        result = matcher.match_ingredient("Niacinamid")

        self.assertEqual(result.original_name, "Niacinamid")
        self.assertEqual(result.status, "needs_confirmation")
        self.assertTrue(result.requires_confirmation)
        self.assertIsNone(result.matched_ingredient)
        self.assertEqual(result.confidence_score, 0.89)
        self.assertEqual(
            [candidate.ingredient_id for candidate in result.candidates],
            ["niacinamide", "panthenol"],
        )

    def test_ambiguous_alias_collision_requires_confirmation(self) -> None:
        custom_repo = IngredientRepository(
            records=[
                IngredientRecord(
                    ingredient_id="extract_a",
                    inci_name="Chamomilla Recutita Flower Extract",
                    aliases=["Chamomile Extract"],
                    category="Botanical",
                    description="German chamomile extract.",
                    functions=["Soothing"],
                ),
                IngredientRecord(
                    ingredient_id="extract_b",
                    inci_name="Anthemis Nobilis Flower Extract",
                    aliases=["Chamomile Extract"],
                    category="Botanical",
                    description="Roman chamomile extract.",
                    functions=["Soothing"],
                ),
            ]
        )
        matcher = IngredientMatcher(repository=custom_repo, settings=self.settings)

        result = matcher.match_ingredient("Chamomile Extract")
        self.assertEqual(result.status, "needs_confirmation")
        self.assertTrue(result.requires_confirmation)
        self.assertIsNone(result.matched_ingredient)
        self.assertEqual(len(result.candidates), 2)

    def test_explicit_confirmation_and_rejection_flows(self) -> None:
        matcher = IngredientMatcher(
        repository=self.repo,
        embedder=StubEmbedder(),
        vector_index=StubVectorIndex(
    hits=[
        VectorSearchHit(
            ingredient_id="niacinamide",
            matched_term="Vitamin B3",
            similarity_score=0.89,
        ),
        VectorSearchHit(
            ingredient_id="panthenol",
            matched_term="Provitamin B5",
            similarity_score=0.72,
        ),
    ]
),
        settings=self.settings,
)

        confirmed = matcher.confirm_match(
            MatchConfirmationRequest(
                original_name="Niacinamid",
                selected_ingredient_id="niacinamide",
            )
        )
        self.assertEqual(confirmed.status, "confirmed")
        self.assertIsNotNone(confirmed.confirmed_ingredient)
        assert confirmed.confirmed_ingredient is not None
        self.assertEqual(confirmed.confirmed_ingredient.inci_name, "Niacinamide")

        rejected = matcher.confirm_match(
            MatchConfirmationRequest(
                original_name="Niacinamid",
                selected_ingredient_id="niacinamide",
                rejected=True,
            )
        )
        self.assertEqual(rejected.status, "unmatched")
        self.assertIsNone(rejected.confirmed_ingredient)

        with self.assertRaises(IngredientNotFoundError):
            matcher.confirm_match(
                MatchConfirmationRequest(
                    original_name="Unknownium",
                    selected_ingredient_id="does_not_exist",
                )
            )

   
    def test_unmatched_and_empty_inputs(self) -> None:
        matcher = IngredientMatcher(repository=self.repo, settings=self.settings)

        unknown = matcher.match_ingredient("Bakuchiol")
        self.assertEqual(unknown.status, "unmatched")
        self.assertFalse(unknown.requires_confirmation)
        self.assertIsNone(unknown.matched_ingredient)
        self.assertEqual(unknown.candidates, [])

        empty = matcher.match_ingredient("   ")
        self.assertEqual(empty.status, "unmatched")
        self.assertEqual(empty.normalized_name, "")

    def test_rejects_confirmation_of_unrelated_ingredient(self) -> None:
        matcher = IngredientMatcher(
            repository=self.repo,
            settings=self.settings,
        )

        result = matcher.confirm_match(
            MatchConfirmationRequest(
                original_name="Niacinamid",
                selected_ingredient_id="citric_acid",
            )
        )

        self.assertNotEqual(result.status, "confirmed")
