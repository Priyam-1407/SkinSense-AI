"""OCR text normalization and ingredient list extraction service."""

import re

from app.models.ocr import OCRTextProcessingResult

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200d\ufeff]")
_HORIZONTAL_SPACE_RE = re.compile(r"[ \t\f\v\u00a0]+")
_MULTI_BLANK_LINES_RE = re.compile(r"\n{3,}")

_INGREDIENTS_HEADER_RE = re.compile(
    r"^(?:[•·*\-]+\s*)?(?:(?:key|active|full|other)\s+)?(?P<label>ingredients?)\b"
    r"(?:\s*(?P<sep>[:\-–—])\s*(?P<after_sep>.*)|\s+(?P<after_space>.*))?$",
    re.IGNORECASE,
)

_STOP_SECTION_KEYWORDS = (
    r"cleanse|treat|moisturize|protect|"
    r"directions?|how\s+to\s+use|usage|warnings?|cautions?|precautions?|"
    r"storage|manufactured(?:\s+by)?|distributed(?:\s+by)?|marketed(?:\s+by)?|"
    r"packed\s+by|made\s+in|country\s+of\s+origin|"
    r"net\s*(?:wt|weight|vol|volume)|batch(?:\s+no\.?)?|mfg\.?|exp\.?|best\s+before|"
    r"our\s+promises|benefits|key\s+benefits|features|how\s+it\s+works|why\s+it\s+works|"
    r"routine|recommended\s+for|skin\s+types?|customer\s+care|patch\s+test|disclaimer|questions?|"
    r"for\s+external\s+use|keep\s+out\s+of\s+reach|avoid\s+contact|store\s+in|"
    r"www\.|https?://"
)

_STOP_SECTION_HEADING_RE = re.compile(
    rf"^(?:[•·*\-]+\s*)?(?:{_STOP_SECTION_KEYWORDS})\b(?:\s*[:\-–—]|\s|$)",
    re.IGNORECASE,
)

_INLINE_STOP_SECTION_RE = re.compile(
    rf"(?:"
    rf"(?:[.!?]\s+|\s+)(?:{_STOP_SECTION_KEYWORDS})\s*[:\-–—]|"
    rf"[.!?]\s+(?:{_STOP_SECTION_KEYWORDS})\b|"
    rf"\s+(?:for\s+external\s+use|keep\s+out\s+of\s+reach|avoid\s+contact\s+with|"
    rf"store\s+in\s+a\s+cool|how\s+to\s+use|made\s+in|manufactured\s+by|distributed\s+by|"
    rf"marketed\s+by|net\s*(?:wt|weight|vol|volume)|www\.|https?://)\b(?=[^,]*$)|"
    rf"[.!?]\s+(?=[^,]*[!?])|"
    rf"\.\s+(?=(?:use|apply|massage|rinse|shake|suitable\s+for|formulated\s+(?:with|for|to)|helps\s+to)\b)"
    rf")",
    re.IGNORECASE,
)

_PROSE_LINE_OPENER_RE = re.compile(
    r"^(?:use|apply|massage|rinse|shake|suitable\s+for|formulated\s+(?:with|for|to)|"
    r"helps\s+to|gentle\s+enough|empowering)\b",
    re.IGNORECASE,
)

_NON_INGREDIENT_EXACT_OR_PHRASE_RE = re.compile(
    r"(?:"
    r"for\s+external\s+use(?:\s+only)?|"
    r"keep\s+out\s+of\s+reach(?:\s+of\s+children)?|"
    r"avoid\s+contact\s+with\s+eyes|"
    r"discontinue\s+use|"
    r"dermatologist\s+tested|"
    r"(?:sulfate|paraben|dye|mineral\s+oil|cruelty)\s+free|"
    r"(?:made|manufactured|packed|distributed|marketed)\s+(?:in|by)\b|"
    r"\b(?:net\s*(?:wt|vol)|batch\s*no|mfg|exp)\b|"
    r"https?://|www\.|@"
    r")",
    re.IGNORECASE,
)

_PROSE_STOP_WORDS = frozenset(
    {
        "is",
        "are",
        "was",
        "were",
        "your",
        "you",
        "this",
        "that",
        "these",
        "those",
        "keeps",
        "removes",
        "prevents",
        "apply",
        "use",
        "should",
        "must",
        "can",
        "will",
        "good",
        "regularly",
        "morning",
        "evening",
        "before",
        "after",
    }
)

_LEADING_NOISE_RE = re.compile(r"^(?:[•·*▪|~_=+^`\\/]+|-\s+)+")
_TRAILING_NOISE_RE = re.compile(r"(?:[.,;:•·*▪|~_=+^`\\/]+|\s+-)+$")
_TERMINAL_ABBREV_RE = re.compile(r"\b(?:No|Vol|Wt|Approx|Inc|Ltd|Co)\.$", re.IGNORECASE)


def normalize_ocr_text(raw_text: str) -> str:
    """Normalize line endings and whitespace while preserving line structure."""
    if not isinstance(raw_text, str):
        raise TypeError("raw_text must be a string.")
    if not raw_text.strip():
        return ""

    text = _ZERO_WIDTH_RE.sub("", raw_text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    normalized_lines = [
        _HORIZONTAL_SPACE_RE.sub(" ", line).strip()
        for line in text.split("\n")
    ]
    joined = "\n".join(normalized_lines)
    joined = _MULTI_BLANK_LINES_RE.sub("\n\n", joined)
    return joined.strip()


def _match_ingredients_header(line: str) -> tuple[bool, str]:
    """Return ``(matched, inline_remainder)`` if ``line`` begins an INGREDIENTS section."""
    match = _INGREDIENTS_HEADER_RE.match(line)
    if not match:
        return False, ""

    label = match.group("label")
    sep = match.group("sep")
    after_sep = (match.group("after_sep") or "").strip()
    after_space = (match.group("after_space") or "").strip()

    if sep is not None:
        return True, after_sep
    if not after_space:
        return True, ""
    # Without punctuation after 'INGREDIENTS', only accept all-caps headers or comma lists
    # to avoid false positives on prose sentences like "Ingredients are listed below."
    if label.isupper() or "," in after_space:
        return True, after_space
    return False, ""


def _is_non_ingredient_prose_line(line: str) -> bool:
    """Return True if a comma-free line looks like instructions or marketing prose."""
    if "," in line:
        return False
    if _PROSE_LINE_OPENER_RE.match(line):
        return True
    words = [word.strip(".,;:()[]{}\"'").lower() for word in line.split()]
    if len(words) >= 5 and any(word in _PROSE_STOP_WORDS for word in words):
        return True
    return False


def _is_stop_section_line(line: str) -> bool:
    """Return True if ``line`` clearly marks the start of non-ingredient content."""
    if _STOP_SECTION_HEADING_RE.match(line):
        return True
    if "!" in line or "?" in line:
        return True
    if _is_non_ingredient_prose_line(line):
        return True
    return False


def _truncate_before_inline_stop_section(line: str) -> tuple[str, bool]:
    """Strip any same-line trailing section (e.g., ``Directions:``) after ingredients."""
    if _STOP_SECTION_HEADING_RE.match(line):
        return "", True

    match = _INLINE_STOP_SECTION_RE.search(line)
    if match:
        prefix = line[: match.start()].strip()
        # Preserve a terminal period only if it was part of the match delimiter.
        if match.group(0).startswith(".") and prefix and not prefix.endswith("."):
            prefix = f"{prefix}."
        return prefix, True

    if "!" in line or "?" in line or _is_non_ingredient_prose_line(line):
        return "", True

    return line, False


def _next_non_empty_line(lines: list[str], start_idx: int) -> str | None:
    for idx in range(start_idx, len(lines)):
        if lines[idx]:
            return lines[idx]
    return None


def extract_ingredients_section(cleaned_text: str) -> tuple[bool, str]:
    """Detect the INGREDIENTS section and return its bounded raw text block."""
    if not cleaned_text:
        return False, ""

    lines = cleaned_text.split("\n")
    header_idx: int | None = None
    inline_text = ""

    for idx, line in enumerate(lines):
        if not line:
            continue
        matched, remainder = _match_ingredients_header(line)
        if matched:
            header_idx = idx
            inline_text = remainder
            break

    if header_idx is None:
        return False, ""

    section_lines: list[str] = []
    if inline_text:
        cleaned_inline, hit_inline_stop = _truncate_before_inline_stop_section(inline_text)
        if cleaned_inline:
            section_lines.append(cleaned_inline)
        if hit_inline_stop or (
            cleaned_inline.endswith(".") and not _TERMINAL_ABBREV_RE.search(cleaned_inline)
        ):
            return True, " ".join(section_lines).strip()

    for idx in range(header_idx + 1, len(lines)):
        line = lines[idx]

        if not line:
            if not section_lines:
                continue
            next_line = _next_non_empty_line(lines, idx + 1)
            if next_line is None or _is_stop_section_line(next_line) or "," not in next_line:
                break
            continue

        if section_lines:
            prev_line = section_lines[-1]
            if prev_line.endswith(".") and not _TERMINAL_ABBREV_RE.search(prev_line):
                break

        cleaned_line, hit_inline_stop = _truncate_before_inline_stop_section(line)
        if not cleaned_line:
            break
        section_lines.append(cleaned_line)

        if hit_inline_stop or (
            cleaned_line.endswith(".") and not _TERMINAL_ABBREV_RE.search(cleaned_line)
        ):
            break

    return True, " ".join(section_lines).strip()


def split_ingredient_items(section_text: str) -> list[str]:
    """Split an ingredient block on list commas without breaking numeric prefixes like ``1,3-``."""
    if not section_text:
        return []

    items: list[str] = []
    current: list[str] = []
    paren_depth = 0
    length = len(section_text)

    for idx, ch in enumerate(section_text):
        if ch == "(":
            paren_depth += 1
        elif ch == ")" and paren_depth > 0:
            paren_depth -= 1

        if ch == "," and paren_depth == 0:
            prev_is_digit = idx > 0 and section_text[idx - 1].isdigit()
            next_is_digit = idx + 1 < length and section_text[idx + 1].isdigit()
            if not (prev_is_digit and next_is_digit):
                items.append("".join(current))
                current = []
                continue

        current.append(ch)

    if current:
        items.append("".join(current))

    return items


def clean_ingredient_candidate(raw_item: str) -> str | None:
    """Clean a single candidate entry and return ``None`` if it is empty or non-ingredient noise."""
    candidate = _HORIZONTAL_SPACE_RE.sub(" ", raw_item).strip()
    candidate = _LEADING_NOISE_RE.sub("", candidate).strip()
    candidate = _TRAILING_NOISE_RE.sub("", candidate).strip()

    if len(candidate) < 2:
        return None
    if not any(ch.isalpha() for ch in candidate):
        return None
    if "!" in candidate or "?" in candidate:
        return None
    if _NON_INGREDIENT_EXACT_OR_PHRASE_RE.search(candidate):
        return None

    words = [word.strip(".,;:()[]{}\"'").lower() for word in candidate.split()]
    if len(words) >= 6 and any(word in _PROSE_STOP_WORDS for word in words):
        return None

    return candidate


def process_ocr_text(raw_text: str) -> OCRTextProcessingResult:
    """Normalize raw OCR text and extract ordered ingredients if present."""
    cleaned_text = normalize_ocr_text(raw_text)
    section_found, section_text = extract_ingredients_section(cleaned_text)

    if not section_found or not section_text:
        return OCRTextProcessingResult(
            cleaned_text=cleaned_text,
            ingredient_section_found=section_found,
            ingredients=[],
        )

    ingredients: list[str] = []
    for raw_item in split_ingredient_items(section_text):
        cleaned_item = clean_ingredient_candidate(raw_item)
        if cleaned_item is not None:
            ingredients.append(cleaned_item)

    return OCRTextProcessingResult(
        cleaned_text=cleaned_text,
        ingredient_section_found=True,
        ingredients=ingredients,
    )
