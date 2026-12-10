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
        self.assertEqual(result.labeled_ingredients, {})
        self.assertEqual(result.malformed_candidates, [])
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

        joined_ingredients = " | ".join(result.ingredients).lower()
        for non_ingredient in (
            "sulfate free",
            "dye free",
            "paraben free",
            "mineral oil free",
            "cleanse",
            "treat",
            "moisturize",
            "protect",
            "young scientists",
        ):
            self.assertNotIn(non_ingredient, joined_ingredients)

    def test_normalizes_whitespace_and_excessive_line_breaks(self) -> None:
        raw = "  Our   Promises: \r\n\r\n\r\n  INGREDIENTS:\t  Aqua,\u00a0  Glycerin ,  Citric   Acid.  \r\n"
        result = process_ocr_text(raw)

        self.assertEqual(
            result.cleaned_text,
            "Our Promises:\n\nINGREDIENTS: Aqua, Glycerin , Citric Acid.",
        )
        self.assertTrue(result.ingredient_section_found)
        self.assertEqual(result.ingredients, ["Aqua", "Glycerin", "Citric Acid"])
        self.assertEqual(result.labeled_ingredients, {})
        self.assertEqual(result.malformed_candidates, [])

    def test_missing_ingredient_section_handled_gracefully(self) -> None:
        raw = "Hydrating Facial Serum\nUse morning and night after cleansing."
        result = process_ocr_text(raw)

        self.assertEqual(
            result.cleaned_text,
            "Hydrating Facial Serum\nUse morning and night after cleansing.",
        )
        self.assertFalse(result.ingredient_section_found)
        self.assertEqual(result.ingredients, [])
        self.assertEqual(result.labeled_ingredients, {})
        self.assertEqual(result.malformed_candidates, [])

    def test_empty_and_malformed_ingredient_sections(self) -> None:
        empty_result = process_ocr_text("   \n\t  ")
        self.assertEqual(empty_result.cleaned_text, "")
        self.assertFalse(empty_result.ingredient_section_found)
        self.assertEqual(empty_result.ingredients, [])
        self.assertEqual(empty_result.labeled_ingredients, {})
        self.assertEqual(empty_result.malformed_candidates, [])

        malformed_result = process_ocr_text("INGREDIENTS:\n\nDirections: Apply two drops.")
        self.assertTrue(malformed_result.ingredient_section_found)
        self.assertEqual(malformed_result.ingredients, [])
        self.assertEqual(malformed_result.labeled_ingredients, {})
        self.assertEqual(malformed_result.malformed_candidates, [])

    def test_ingredients_and_directions_or_claims_on_same_line(self) -> None:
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
        self.assertTrue(result_wrapped.ingredient_section_found)
        self.assertEqual(
            result_wrapped.ingredients,
            ["Aqua", "Niacinamide", "Citric Acid"],
        )

        raw_same_line_claims = (
            "INGREDIENTS: Aqua, Citric Acid. Dermatologist tested. "
            "Made in India, Batch No. 12."
        )
        result_claims = process_ocr_text(raw_same_line_claims)
        self.assertTrue(result_claims.ingredient_section_found)
        self.assertEqual(result_claims.ingredients, ["Aqua", "Citric Acid"])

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

        raw_unlisted_heading = (
            "INGREDIENTS:\n"
            "Aqua, Glycerin, Citric Acid\n"
            "Care Advice: Avoid direct sunlight on your skin."
        )
        result_unlisted = process_ocr_text(raw_unlisted_heading)
        self.assertTrue(result_unlisted.ingredient_section_found)
        self.assertEqual(
            result_unlisted.ingredients,
            ["Aqua", "Glycerin", "Citric Acid"],
        )

        raw_comma_prose = (
            "INGREDIENTS:\n"
            "Aqua, Niacinamide, Glycerin\n"
            "Apply evenly to face, neck and chest."
        )
        result_prose = process_ocr_text(raw_comma_prose)
        self.assertTrue(result_prose.ingredient_section_found)
        self.assertEqual(
            result_prose.ingredients,
            ["Aqua", "Niacinamide", "Glycerin"],
        )

    def test_may_contain_and_other_sublabels_stored_separately(self) -> None:
        raw_may_contain = (
            "INGREDIENTS:\n"
            "Aqua, Glycerin,\n"
            "May Contain: CI 77891, CI 77491.\n"
            "Warnings: External use only."
        )
        result = process_ocr_text(raw_may_contain)

        self.assertTrue(result.ingredient_section_found)
        self.assertEqual(result.ingredients, ["Aqua", "Glycerin"])
        self.assertEqual(
            result.labeled_ingredients,
            {"May Contain": ["CI 77891", "CI 77491"]},
        )

        raw_multi_sublabels = (
            "INGREDIENTS:\n"
            "Aqua, Glycerin\n"
            "Also Contains: Sodium Hyaluronate,\n"
            "Color Additive: CI 77891.\n"
            "Allergy Notice: Consult a physician before use."
        )
        result_multi = process_ocr_text(raw_multi_sublabels)

        self.assertTrue(result_multi.ingredient_section_found)
        self.assertEqual(result_multi.ingredients, ["Aqua", "Glycerin"])
        self.assertEqual(
            result_multi.labeled_ingredients,
            {
                "Also Contains": ["Sodium Hyaluronate"],
                "Color Additive": ["CI 77891"],
            },
        )

    def test_valid_colon_ingredient_labels_vs_actual_section_headings(self) -> None:
        raw_valid_labels = (
            "INGREDIENTS:\n"
            "Aqua, Glycerin,\n"
            "Essential Oils: Lavandula Angustifolia Oil, Melaleuca Alternifolia Leaf Oil,\n"
            "Botanical Blend:\n"
            "Aloe Barbadensis Leaf Juice, Chamomilla Recutita Extract.\n"
            "Usage Tips:\n"
            "Apply evenly to clean face."
        )
        result_valid = process_ocr_text(raw_valid_labels)

        self.assertTrue(result_valid.ingredient_section_found)
        self.assertEqual(result_valid.ingredients, ["Aqua", "Glycerin"])
        self.assertEqual(
            result_valid.labeled_ingredients,
            {
                "Essential Oils": [
                    "Lavandula Angustifolia Oil",
                    "Melaleuca Alternifolia Leaf Oil",
                ],
                "Botanical Blend": [
                    "Aloe Barbadensis Leaf Juice",
                    "Chamomilla Recutita Extract",
                ],
            },
        )

        raw_single_item_period = (
            "INGREDIENTS:\n"
            "Aqua, Glycerin,\n"
            "Color Additive: CI 77891."
        )
        result_single = process_ocr_text(raw_single_item_period)
        self.assertEqual(result_single.ingredients, ["Aqua", "Glycerin"])
        self.assertEqual(result_single.labeled_ingredients, {"Color Additive": ["CI 77891"]})

        raw_actual_section_heading = (
            "INGREDIENTS:\n"
            "Aqua, Glycerin\n"
            "Medical Guidance: Consult a physician before use.\n"
            "Care Advice: Store in a cool place, away from your children."
        )
        result_heading = process_ocr_text(raw_actual_section_heading)
        self.assertEqual(result_heading.ingredients, ["Aqua", "Glycerin"])
        self.assertEqual(result_heading.labeled_ingredients, {})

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

    def test_preserves_unknown_and_alphanumeric_valid_ingredient_names(self) -> None:
        raw = (
            "INGREDIENTS: Aqua, Q10, BHA, Xylitylglucoside, "
            "Hydroxypropyl Tetrahydropyrantriol, Pseudoalteromonas Ferment Extract, "
            "Bakuchiol, Zyloxol-9, Kappaphycus Alvarezii Extract."
        )
        result = process_ocr_text(raw)

        self.assertTrue(result.ingredient_section_found)
        self.assertEqual(
            result.ingredients,
            [
                "Aqua",
                "Q10",
                "BHA",
                "Xylitylglucoside",
                "Hydroxypropyl Tetrahydropyrantriol",
                "Pseudoalteromonas Ferment Extract",
                "Bakuchiol",
                "Zyloxol-9",
                "Kappaphycus Alvarezii Extract",
            ],
        )

    def test_parentheses_matched_protected_and_unmatched_recorded_as_malformed(self) -> None:
        raw_matched = (
            "INGREDIENTS: Water (Aqua), CI 77491 (Iron Oxides, Red), Glycerin."
        )
        result_matched = process_ocr_text(raw_matched)
        self.assertTrue(result_matched.ingredient_section_found)
        self.assertEqual(
            result_matched.ingredients,
            ["Water (Aqua)", "CI 77491 (Iron Oxides, Red)", "Glycerin"],
        )
        self.assertEqual(result_matched.malformed_candidates, [])

        raw_unmatched_open = (
            "INGREDIENTS: Water (Aqua, Glycerin, Niacinamide, Citric Acid."
        )
        result_unmatched = process_ocr_text(raw_unmatched_open)
        self.assertTrue(result_unmatched.ingredient_section_found)
        self.assertEqual(
            result_unmatched.cleaned_text,
            "INGREDIENTS: Water (Aqua, Glycerin, Niacinamide, Citric Acid.",
        )
        self.assertEqual(
            result_unmatched.ingredients,
            ["Glycerin", "Niacinamide", "Citric Acid"],
        )
        self.assertEqual(result_unmatched.malformed_candidates, ["Water (Aqua"])

        raw_unmatched_close = (
            "INGREDIENTS: Aqua, Broken Entry), Glycerin."
        )
        result_close = process_ocr_text(raw_unmatched_close)
        self.assertEqual(result_close.ingredients, ["Aqua", "Glycerin"])
        self.assertEqual(result_close.malformed_candidates, ["Broken Entry)"])

    def test_filters_short_ocr_noise_and_malformed_entries_mixed_with_valid_ingredients(self) -> None:
        raw = (
            "Ingredients: • Aqua, , |a, -x, x-, (x), ---, .., 12345, ~ , Niacinamide, "
            "*, /, %, For external use only, Q10, 1,2-Hexanediol, Paraben Free, "
            "Zinc PCA, Citric Acid.\n"
            "Directions: Apply evenly, avoid contact with eyes."
        )
        result = process_ocr_text(raw)

        self.assertTrue(result.ingredient_section_found)
        self.assertEqual(
            result.ingredients,
            ["Aqua", "Niacinamide", "Q10", "1,2-Hexanediol", "Zinc PCA", "Citric Acid"],
        )
        self.assertEqual(result.malformed_candidates, [])

    def test_prose_mentioning_ingredients_is_not_treated_as_section_header(self) -> None:
        raw_simple = "Ingredients are carefully selected for sensitive skin.\nApply daily."
        result_simple = process_ocr_text(raw_simple)
        self.assertFalse(result_simple.ingredient_section_found)
        self.assertEqual(result_simple.ingredients, [])

        raw_with_comma = "Ingredients may vary by batch, please check packaging."
        result_with_comma = process_ocr_text(raw_with_comma)
        self.assertFalse(result_with_comma.ingredient_section_found)
        self.assertEqual(result_with_comma.ingredients, [])


if __name__ == "__main__":
    unittest.main()
