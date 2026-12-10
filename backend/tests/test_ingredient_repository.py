"""Unit tests for ingredient knowledge-base repository."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.database.ingredient_repository import (
    IngredientRepository,
    IngredientRepositoryError,
)
from app.models.matching import IngredientRecord


class TestIngredientRepository(unittest.TestCase):
    def test_loads_curated_knowledge_base_and_retrieves_records(self) -> None:
        repo = IngredientRepository()

        self.assertGreaterEqual(repo.count(), 17)
        niacinamide = repo.get_by_id("niacinamide")
        self.assertIsNotNone(niacinamide)
        assert niacinamide is not None
        self.assertEqual(niacinamide.inci_name, "Niacinamide")
        self.assertIn("Vitamin B3", niacinamide.common_names)
        self.assertTrue(niacinamide.source)

        # Case-insensitive ID lookup and missing ID behavior
        self.assertEqual(repo.get_by_id("NIACINAMIDE"), niacinamide)
        self.assertIsNone(repo.get_by_id("nonexistent_ingredient"))
        self.assertIsNone(repo.get_by_id(""))

    def test_finds_exact_matches_across_inci_common_names_and_aliases(self) -> None:
        repo = IngredientRepository()

        inci_hits = repo.find_exact_matches("Citric Acid")
        self.assertEqual(len(inci_hits), 1)
        self.assertEqual(inci_hits[0].ingredient_id, "citric_acid")
        self.assertEqual(inci_hits[0].match_source, "exact_inci")

        common_hits = repo.find_exact_matches("Vitamin B3")
        self.assertEqual(len(common_hits), 1)
        self.assertEqual(common_hits[0].ingredient_id, "niacinamide")
        self.assertEqual(common_hits[0].match_source, "exact_common_name")

        alias_hits = repo.find_exact_matches("1,3-Propanediol")
        self.assertEqual(len(alias_hits), 1)
        self.assertEqual(alias_hits[0].ingredient_id, "propanediol")

        compact_hits = repo.find_exact_matches("Hydroxyethyl Cellulose")
        self.assertEqual(len(compact_hits), 1)
        self.assertEqual(compact_hits[0].ingredient_id, "hydroxyethylcellulose")

        paren_hits = repo.find_exact_matches("Water (Aqua)")
        self.assertEqual(len(paren_hits), 1)
        self.assertEqual(paren_hits[0].ingredient_id, "aqua")

    def test_does_not_conflate_distinct_ingredients(self) -> None:
        repo = IngredientRepository()

        self.assertEqual(repo.find_exact_matches("Niacin"), [])
        self.assertEqual(repo.find_exact_matches("Ascorbic Acid"), [])

    def test_raises_clear_errors_for_missing_and_invalid_kb_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)

            with self.assertRaises(IngredientRepositoryError):
                IngredientRepository(kb_path=tmp_path / "missing.json")

            with self.assertRaises(IngredientRepositoryError):
                IngredientRepository(kb_path=tmp_path)

            bad_json = tmp_path / "bad.json"
            bad_json.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(IngredientRepositoryError):
                IngredientRepository(kb_path=bad_json)

            non_list = tmp_path / "object.json"
            non_list.write_text(json.dumps({"ingredient_id": "aqua"}), encoding="utf-8")
            with self.assertRaises(IngredientRepositoryError):
                IngredientRepository(kb_path=non_list)

            invalid_record = tmp_path / "invalid_record.json"
            invalid_record.write_text(
                json.dumps([{"ingredient_id": "aqua", "inci_name": ""}]),
                encoding="utf-8",
            )
            with self.assertRaises(IngredientRepositoryError):
                IngredientRepository(kb_path=invalid_record)

            dup_record = {
                "ingredient_id": "aqua",
                "inci_name": "Aqua",
                "category": "Solvent",
                "description": "Water.",
            }
            duplicate_file = tmp_path / "duplicate.json"
            duplicate_file.write_text(
                json.dumps([dup_record, dup_record]),
                encoding="utf-8",
            )
            with self.assertRaises(IngredientRepositoryError):
                IngredientRepository(kb_path=duplicate_file)

    def test_get_searchable_terms_deduplicates_normalized_terms(self) -> None:
        record = IngredientRecord(
            ingredient_id="propanediol",
            inci_name="Propanediol",
            common_names=["1,3-Propanediol"],
            aliases=["1,3-propanediol", "Zemea"],
            category="Humectant",
            description="Glycol humectant.",
            functions=["Humectant"],
        )
        terms = IngredientRepository.get_searchable_terms(record)
        self.assertEqual(terms, ["Propanediol", "1,3-Propanediol", "Zemea"])
    
    def test_returns_multiple_candidates_for_duplicate_aliases(self) -> None:
        records = [
            IngredientRecord(
                ingredient_id="ingredient_a",
                inci_name="Ingredient A",
                common_names=[],
                aliases=["Shared Alias"],
                category="Test",
                description="First ingredient.",
                functions=["Conditioning"],
            ),
            IngredientRecord(
                ingredient_id="ingredient_b",
                inci_name="Ingredient B",
                common_names=[],
                aliases=["Shared Alias"],
                category="Test",
                description="Second ingredient.",
                functions=["Moisturizing"],
            ),
        ]

        repo = IngredientRepository(records=records)
        results = repo.find_exact_matches("Shared Alias")

        self.assertEqual(len(results), 2)
        self.assertEqual(
            {item.ingredient_id for item in results},
            {"ingredient_a", "ingredient_b"},
        )

    def test_inci_name_has_priority_over_common_name_and_alias(self) -> None:
        record = IngredientRecord(
            ingredient_id="test_ingredient",
            inci_name="Shared Name",
            common_names=["Shared Name"],
            aliases=["Shared Name"],
            category="Test",
            description="Priority test ingredient.",
            functions=["Conditioning"],
        )

        repo = IngredientRepository(records=[record])
        results = repo.find_exact_matches("Shared Name")

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].match_source, "exact_inci")

    def test_compact_collision_returns_both_candidates(self) -> None:
        records = [
            IngredientRecord(
                ingredient_id="ingredient_a",
                inci_name="Hydroxyethylcellulose",
                common_names=[],
                aliases=[],
                category="Test",
                description="First ingredient.",
                functions=["Thickening"],
            ),
            IngredientRecord(
                ingredient_id="ingredient_b",
                inci_name="Hydroxyethyl Cellulose",
                common_names=[],
                aliases=[],
                category="Test",
                description="Second ingredient.",
                functions=["Thickening"],
            ),
        ]

        repo = IngredientRepository(records=records)
        results = repo.find_exact_matches("Hydroxyethyl-Cellulose")

        self.assertEqual(len(results), 2)
        self.assertEqual(
            {item.ingredient_id for item in results},
            {"ingredient_a", "ingredient_b"},
        )

    def test_rejects_duplicate_ids_with_different_casing(self) -> None:
        records = [
            IngredientRecord(
                ingredient_id="niacinamide",
                inci_name="Niacinamide",
                common_names=[],
                aliases=[],
                category="Test",
                description="First record.",
                functions=["Conditioning"],
            ),
            IngredientRecord(
                ingredient_id="NIACINAMIDE",
                inci_name="Niacinamide",
                common_names=[],
                aliases=[],
                category="Test",
                description="Second record.",
                functions=["Conditioning"],
            ),
        ]

        with self.assertRaises(IngredientRepositoryError):
            IngredientRepository(records=records)
    



if __name__ == "__main__":
    unittest.main()
