"""Focused unit tests for OCR text processing service."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.ocr_text_processor import process_ocr_text

# OCR text corresponding to backend/uploads/products/127a3c9943c44581bd2225c5ae350c07.jpg
ACTUAL_TEST_IMAGE_OCR_TEXT = """\
Our Promises:
  SULFATE FREE    DYE FREE
  PARABEN FREE    MINERAL OIL FREE

INGREDIENTS:
Aqua, Niacinamide, 1,3-Propanediol, Ethoxydiglycol,
Glycerin, Zinc PCA, Dimethyl Isosorbide, Pentylene
Glycol, Xanthan Gum, Hydroxyethyl Cellulose, Algin,
Phenoxyethanol, Sodium Benzoate,
Ethylhexylglycerin, Calcium Chloride, Potassium
Sorbate, Citric Acid.

Cleanse
  Mom was right! Regular cleansing removes excess oils
and debris & keeps your pores unclogged.

Treat
  Say goodbye to acne, pigmentation and other skin
concerns with super awesome products crafted JUST FOR
YOU!

Moisturize
  Good skin comes to those who moisturize regularly!
A good moisturizer prevents dryness, keeps the skin soft, supple
and more youthful.

Protect
  Going out in the sun? Apply a broad-spectrum sunscreen
to protect against fine lines, wrinkles, inflammation and dark
spots.

Young Scientists
Empowering youth for a bright future
"""


class TestOCRTextProcessor(unittest.TestCase):
    def test_extracts_ingredients_from_actual_test_image_ocr_output(self) -> None:
        result = process_ocr_text(ACTUAL_TEST_IMAGE_OCR_TEXT)

        self.assertTrue(result.ingredient_section_found)
        self.assertEqual(
            result.ingredients,
            [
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
            ],
        )
        self.assertEqual(
            result.cleaned_text.splitlines()[:3],
            [
                "Our Promises:",
                "SULFATE FREE DYE FREE",
                "PARABEN FREE MINERAL OIL FREE",
            ],
        )
        self.assertIn("INGREDIENTS:\nAqua, Niacinamide, 1,3-Propanediol", result.cleaned_text)
        self.assertIn("Cleanse\nMom was right!", result.cleaned_text)
        for non_ingredient in (
            "SULFATE FREE",
            "DYE FREE",
            "PARABEN FREE",
            "MINERAL OIL FREE",
            "Cleanse",
            "Treat",
            "Moisturize",
            "Protect",
            "Young Scientists",
        ):
            self.assertNotIn(non_ingredient, result.ingredients)

    def test_normalizes_whitespace_and_excessive_line_breaks(self) -> None:
        raw = "  Our   Promises: \r\n\r\n\r\n  INGREDIENTS:\t  Aqua,\u00a0  Glycerin ,  Citric   Acid.  \r\n"
        result = process_ocr_text(raw)

        self.assertEqual(
            result.cleaned_text,
            "Our Promises:\n\nINGREDIENTS: Aqua, Glycerin , Citric Acid.",
        )
        self.assertTrue(result.ingredient_section_found)
        self.assertEqual(result.ingredients, ["Aqua", "Glycerin", "Citric Acid"])

    def test_missing_ingredient_section_handled_gracefully(self) -> None:
        raw = "Hydrating Facial Serum\nUse morning and night after cleansing."
        result = process_ocr_text(raw)

        self.assertEqual(
            result.cleaned_text,
            "Hydrating Facial Serum\nUse morning and night after cleansing.",
        )
        self.assertFalse(result.ingredient_section_found)
        self.assertEqual(result.ingredients, [])

    def test_empty_and_malformed_ingredient_sections(self) -> None:
        empty_result = process_ocr_text("   \n\t  ")
        self.assertEqual(empty_result.cleaned_text, "")
        self.assertFalse(empty_result.ingredient_section_found)
        self.assertEqual(empty_result.ingredients, [])

        malformed_result = process_ocr_text("INGREDIENTS:\n\nDirections: Apply two drops.")
        self.assertTrue(malformed_result.ingredient_section_found)
        self.assertEqual(malformed_result.ingredients, [])

    def test_ingredients_and_directions_on_same_line(self) -> None:
        raw_with_period = (
            "INGREDIENTS: Aqua, Niacinamide, Glycerin. "
            "Directions: Apply two drops every morning."
        )
        result_with_period = process_ocr_text(raw_with_period)
        self.assertTrue(result_with_period.ingredient_section_found)
        self.assertEqual(
            result_with_period.ingredients,
            ["Aqua", "Niacinamide", "Glycerin"],
        )

        raw_without_period = (
            "INGREDIENTS: Aqua, Glycerin Warnings: For external use only."
        )
        result_without_period = process_ocr_text(raw_without_period)
        self.assertTrue(result_without_period.ingredient_section_found)
        self.assertEqual(result_without_period.ingredients, ["Aqua", "Glycerin"])

        raw_wrapped_same_line = (
            "INGREDIENTS:\n"
            "Aqua, Niacinamide,\n"
            "Citric Acid. How to use: Massage gently onto clean skin."
        )
        result_wrapped = process_ocr_text(raw_wrapped_same_line)
        self.assertEqual(
            result_wrapped.ingredients,
            ["Aqua", "Niacinamide", "Citric Acid"],
        )

    def test_ingredients_followed_by_heading_or_prose_without_blank_line(self) -> None:
        raw_heading = (
            "INGREDIENTS:\n"
            "Aqua, Glycerin, Citric Acid\n"
            "Directions: Apply morning and night."
        )
        result_heading = process_ocr_text(raw_heading)
        self.assertTrue(result_heading.ingredient_section_found)
        self.assertEqual(
            result_heading.ingredients,
            ["Aqua", "Glycerin", "Citric Acid"],
        )

        raw_prose = (
            "INGREDIENTS:\n"
            "Aqua, Niacinamide, Glycerin\n"
            "Use morning and evening before moisturizer."
        )
        result_prose = process_ocr_text(raw_prose)
        self.assertTrue(result_prose.ingredient_section_found)
        self.assertEqual(
            result_prose.ingredients,
            ["Aqua", "Niacinamide", "Glycerin"],
        )

    def test_ingredient_names_containing_numeric_commas(self) -> None:
        raw = (
            "INGREDIENTS: Aqua, 1,3-Propanediol, 1,2-Hexanediol, "
            "2,3-Butanediol, Glycerin."
        )
        result = process_ocr_text(raw)

        self.assertTrue(result.ingredient_section_found)
        self.assertEqual(
            result.ingredients,
            [
                "Aqua",
                "1,3-Propanediol",
                "1,2-Hexanediol",
                "2,3-Butanediol",
                "Glycerin",
            ],
        )

    def test_preserves_unknown_but_valid_ingredient_names(self) -> None:
        raw = (
            "INGREDIENTS: Aqua, Xylitylglucoside, "
            "Hydroxypropyl Tetrahydropyrantriol, Pseudoalteromonas Ferment Extract, "
            "Bakuchiol, Zyloxol-9, Kappaphycus Alvarezii Extract."
        )
        result = process_ocr_text(raw)

        self.assertTrue(result.ingredient_section_found)
        self.assertEqual(
            result.ingredients,
            [
                "Aqua",
                "Xylitylglucoside",
                "Hydroxypropyl Tetrahydropyrantriol",
                "Pseudoalteromonas Ferment Extract",
                "Bakuchiol",
                "Zyloxol-9",
                "Kappaphycus Alvarezii Extract",
            ],
        )

    def test_filters_short_ocr_noise_and_malformed_entries_mixed_with_valid_ingredients(self) -> None:
        raw = (
            "Ingredients: • Aqua, , |a, x, ---, .., 12345, ~ , Niacinamide, "
            "*, /, %, For external use only, 1,2-Hexanediol, Paraben Free, "
            "Zinc PCA, Citric Acid.\n"
            "Directions: Apply evenly, avoid contact with eyes."
        )
        result = process_ocr_text(raw)

        self.assertTrue(result.ingredient_section_found)
        self.assertEqual(
            result.ingredients,
            ["Aqua", "Niacinamide", "1,2-Hexanediol", "Zinc PCA", "Citric Acid"],
        )

    def test_prose_mentioning_ingredients_is_not_treated_as_section_header(self) -> None:
        raw = "Ingredients are carefully selected for sensitive skin.\nApply daily."
        result = process_ocr_text(raw)

        self.assertFalse(result.ingredient_section_found)
        self.assertEqual(result.ingredients, [])


if __name__ == "__main__":
    unittest.main()
