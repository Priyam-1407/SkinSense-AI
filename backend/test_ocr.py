"""Temporary OCR verification script for SkinSense.

Usage:
    python test_ocr.py <path-to-image> [--lang eng]
"""

import argparse
from pathlib import Path
import sys

from PIL import Image, UnidentifiedImageError
import pytesseract


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify Pillow and pytesseract OCR setup against a test image."
    )
    parser.add_argument(
        "image_path",
        help="Path to the input image file to run OCR on.",
    )
    parser.add_argument(
        "--lang",
        default=None,
        help="Optional Tesseract language code (for example, 'eng').",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    image_path = Path(args.image_path)

    if not image_path.exists():
        print(f"Error: Image file not found: {image_path}", file=sys.stderr)
        return 1
    if not image_path.is_file():
        print(f"Error: Path is not a file: {image_path}", file=sys.stderr)
        return 1

    try:
        tesseract_version = pytesseract.get_tesseract_version()
    except pytesseract.TesseractNotFoundError:
        print(
            "Error: Tesseract executable was not found. Ensure Tesseract OCR is "
            "installed and available on PATH (or configure pytesseract.pytesseract.tesseract_cmd).",
            file=sys.stderr,
        )
        return 1
    except pytesseract.TesseractError as exc:
        print(f"Error: Failed to query Tesseract version: {exc}", file=sys.stderr)
        return 1

    print(f"Tesseract version: {tesseract_version}")

    try:
        with Image.open(image_path) as image:
            ocr_kwargs = {"lang": args.lang} if args.lang else {}
            extracted_text = pytesseract.image_to_string(image, **ocr_kwargs)
    except UnidentifiedImageError:
        print(
            f"Error: Pillow could not identify a valid image at: {image_path}",
            file=sys.stderr,
        )
        return 1
    except OSError as exc:
        print(f"Error: Failed to open image file '{image_path}': {exc}", file=sys.stderr)
        return 1
    except pytesseract.TesseractNotFoundError:
        print(
            "Error: Tesseract executable was not found. Ensure Tesseract OCR is "
            "installed and available on PATH.",
            file=sys.stderr,
        )
        return 1
    except pytesseract.TesseractError as exc:
        message = str(exc)
        if "traineddata" in message.lower() or "failed loading language" in message.lower():
            print(
                f"Error: Tesseract language data appears to be missing or unreadable: {message}",
                file=sys.stderr,
            )
        else:
            print(f"Error: Tesseract OCR failed: {message}", file=sys.stderr)
        return 1

    print("\n--- Extracted Text ---")
    print(extracted_text.strip() if extracted_text.strip() else "(no text detected)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
