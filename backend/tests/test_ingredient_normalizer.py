"""Unit tests for deterministic ingredient name normalization."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.ingredient_normalizer import (
    compact_lookup_key,
    normalize_ingredient_name,
    normalize_text_for_matching,
)


class TestIngredientNormalizer(unittest.TestCase):
    def test_preserves_original_name_and_normalizes_whitespace_and_dashes(self) -> None:
        raw = "  1,3\u2013Propanediol\u200b  "
        result = normalize_ingredient_name(raw)

        self.assertEqual(result.original_name, raw)
        self.assertEqual(result.normalized_name, "1,3-propanediol")
        self.assertEqual(result.lookup_variants, ["1,3-propanediol"])

    def test_extracts_parenthetical_variants(self) -> None:
        result = normalize_ingredient_name("Water (Aqua)")

        self.assertEqual(result.original_name, "Water (Aqua)")
        self.assertEqual(result.normalized_name, "water (aqua)")
        self.assertEqual(result.lookup_variants, ["water (aqua)", "water", "aqua"])

    def test_compact_key_folds_spaces_and_hyphens_only(self) -> None:
        n1 = normalize_text_for_matching("Hydroxyethyl Cellulose")
        n2 = normalize_text_for_matching("Hydroxyethylcellulose")
        self.assertEqual(compact_lookup_key(n1), compact_lookup_key(n2))

        self.assertNotEqual(
            compact_lookup_key(normalize_text_for_matching("Niacin")),
            compact_lookup_key(normalize_text_for_matching("Niacinamide")),
        )

    def test_empty_and_invalid_inputs(self) -> None:
        empty = normalize_ingredient_name("   \t\n ")
        self.assertEqual(empty.original_name, "   \t\n ")
        self.assertEqual(empty.normalized_name, "")
        self.assertEqual(empty.lookup_variants, [])

        with self.assertRaises(TypeError):
            normalize_ingredient_name(None)  # type: ignore[arg-type]
    
    def test_normalizes_case_and_multiple_spaces(self) -> None:
        result = normalize_ingredient_name("  TOCOPHEROL   ")

        self.assertEqual(result.normalized_name, "tocopherol")
        self.assertEqual(result.lookup_variants, ["tocopherol"])

    def test_normalizes_slash_spacing(self) -> None:
        result = normalize_ingredient_name("A / B")

        self.assertEqual(result.normalized_name, "a/b")

    def test_extracts_multiple_parenthetical_variants(self) -> None:
        result = normalize_ingredient_name("Water (Aqua) (Purified)")

        self.assertEqual(
            result.lookup_variants,
            ["water (aqua) (purified)", "water", "aqua", "purified"],
        )

    def test_normalizes_unicode_compatibility_characters(self) -> None:
        result = normalize_ingredient_name("Ｔｏｃｏｐｈｅｒｏｌ")

        self.assertEqual(result.normalized_name, "tocopherol")
        


if __name__ == "__main__":
    unittest.main()
