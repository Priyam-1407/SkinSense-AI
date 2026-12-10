"""OCR text normalization and ingredient list extraction service."""

import re

from app.models.ocr import OCRTextProcessingResult

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200d\ufeff]")
_HORIZONTAL_SPACE_RE = re.compile(r"[ \t\f\v\u00a0]+")
_MULTI_BLANK_LINES_RE = re.compile(r"\n{3,}")
_NON_ALNUM_RE = re.compile(r"[^A-Za-z0-9]")

_INGREDIENTS_HEADER_RE = re.compile(
    r"^(?:[•·*\-]+\s*)?(?:(?:key|active|full|other|inactive)\s+)?(?P<label>ingredients?)\b"
    r"(?:\s*(?P<sep>[:\-–—])\s*(?P<after_sep>.*)|\s+(?P<after_space>.*))?$",
    re.IGNORECASE,
)

_HEADER_PROSE_VERBS = frozenset(
    {
        "are",
        "is",
        "was",
        "were",
        "may",
        "can",
        "could",
        "will",
        "shall",
        "should",
        "must",
        "do",
        "does",
        "did",
        "have",
        "has",
        "had",
        "include",
        "includes",
        "including",
        "help",
        "helps",
        "vary",
        "list",
        "listed",
        "come",
        "comes",
        "work",
        "works",
        "make",
        "makes",
        "contain",
        "contains",
        "used",
        "shown",
        "printed",
        "found",
        "selected",
        "sourced",
    }
)

_STOP_SECTION_KEYWORDS = (
    r"cleanse|treat|moisturize|protect|"
    r"directions?|how\s+to\s+use|usage|suggested\s+use|recommended\s+use(?:age)?|"
    r"warnings?|cautions?|precautions?|side\s+effects?|allergy\s+(?:advice|info(?:rmation)?)|"
    r"storage|shelf\s+life|manufactured(?:\s+by)?|distributed(?:\s+by)?|marketed(?:\s+by)?|"
    r"packed\s+by|imported\s+by|made\s+in|country\s+of\s+origin|"
    r"net\s*(?:wt|weight|vol|volume)|batch(?:\s+no\.?)?|mfg\.?|exp\.?|best\s+before|"
    r"our\s+promises|benefits|key\s+benefits|features|how\s+it\s+works|why\s+it\s+works|"
    r"routine|recommended\s+for|skin\s+types?|customer\s+(?:care|support)|"
    r"about\s+(?:this|the)\s+product|patch\s+test|disclaimer|important|notes?|questions?|"
    r"for\s+external\s+use|keep\s+out\s+of\s+reach|avoid\s+contact|store\s+in|"
    r"www\.|https?://"
)

_STOP_SECTION_HEADING_RE = re.compile(
    rf"^(?:[•·*\-]+\s*)?(?:{_STOP_SECTION_KEYWORDS})\b(?:\s*[:\-–—]|\s|$)",
    re.IGNORECASE,
)

_GENERIC_COLON_HEADING_RE = re.compile(
    r"^(?P<heading>[A-Za-z][A-Za-z\s&/]{1,28}):\s*(?P<body>.*)$"
)

_INGREDIENT_SUBLABEL_NAMES = (
    r"may\s+contain(?:\s*(?:\(\s*\+/\-\s*\)|\[\s*\+/\-\s*\]|\+/\-))?|"
    r"also\s+contains|contains|"
    r"active(?:\s+ingredients?)?|inactive(?:\s+ingredients?)?|"
    r"other\s+(?:ingredients?|components?)|key\s+ingredients?|ingredients?|"
    r"color\s+additives?|colorants?|pigments?|"
    r"essential\s+oils?|botanical\s+(?:blend|extracts?)|"
    r"preservative\s+system|preservatives?|fragrance\s+allergens?"
)

_INGREDIENT_SUBLABEL_RE = re.compile(
    rf"^(?:{_INGREDIENT_SUBLABEL_NAMES})\b",
    re.IGNORECASE,
)

_SUBLABEL_PREFIX_RE = re.compile(
    rf"^(?:[•·*\-]+\s*)?(?P<label>{_INGREDIENT_SUBLABEL_NAMES})\s*:\s*(?P<rest>.*)$",
    re.IGNORECASE,
)

_NON_INGREDIENT_CLAIM_PHRASE = (
    r"for\s+external\s+use(?:\s+only)?|"
    r"keep\s+out\s+of\s+reach(?:\s+of\s+children)?|"
    r"avoid\s+contact\s+with\s+eyes|"
    r"discontinue\s+use|"
    r"dermatologist\s+tested|"
    r"(?:sulfate|paraben|dye|mineral\s+oil|cruelty)\s+free|"
    r"(?:made|manufactured|packed|distributed|marketed|imported)\s+(?:in|by)\b|"
    r"\b(?:net\s*(?:wt|vol)|batch\s*no|mfg|exp)\b|"
    r"https?://|www\.|@"
)

_INLINE_STOP_SECTION_RE = re.compile(
    rf"(?:"
    rf"(?:[.!?]\s+|\s+)(?:{_STOP_SECTION_KEYWORDS})\s*[:\-–—]|"
    rf"[.!?]\s+(?:{_STOP_SECTION_KEYWORDS})\b|"
    rf"[.!?]\s+(?:{_NON_INGREDIENT_CLAIM_PHRASE})|"
    rf"\s+(?:for\s+external\s+use|keep\s+out\s+of\s+reach|avoid\s+contact\s+with|"
    rf"store\s+in\s+a\s+cool|how\s+to\s+use|made\s+in|manufactured\s+by|distributed\s+by|"
    rf"marketed\s+by|net\s*(?:wt|weight|vol|volume)|www\.|https?://)\b(?=[^,]*$)|"
    rf"[.!?]\s+(?=[^,]*[!?])|"
    rf"\.\s+(?=(?:use|apply|massage|rinse|shake|suitable\s+for|formulated\s+(?:with|for|to)|helps\s+to|say\s+goodbye)\b)"
    rf")",
    re.IGNORECASE,
)

_PROSE_LINE_OPENER_RE = re.compile(
    r"^(?:use|apply|massage|rinse|shake|suitable\s+for|formulated\s+(?:with|for|to)|"
    r"helps\s+to|gentle\s+enough|empowering|say\s+goodbye)\b",
    re.IGNORECASE,
)

_NON_INGREDIENT_EXACT_OR_PHRASE_RE = re.compile(
    rf"(?:{_NON_INGREDIENT_CLAIM_PHRASE})",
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
        "should",
        "must",
        "can",
        "will",
        "their",
        "them",
        "our",
    }
)

_COLON_HEADING_PROSE_WORDS = _PROSE_STOP_WORDS | frozenset(
    {
        "a",
        "an",
        "the",
        "before",
        "after",
        "consult",
        "avoid",
        "seek",
        "keep",
        "store",
        "away",
        "children",
        "physician",
        "doctor",
        "direct",
        "sunlight",
        "daily",
        "evenly",
        "gently",
    }
)

_LEADING_NOISE_RE = re.compile(r"^(?:[•·*▪|~_=+^`\\/\-]+)+")
_TRAILING_NOISE_RE = re.compile(r"(?:[.,;:•·*▪|~_=+^`\\/\-]+)+$")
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

    first_word = after_space.split(None, 1)[0].strip(".,;:()[]{}\"'").lower()
    if first_word in _HEADER_PROSE_VERBS:
        return False, ""

    # Without punctuation after 'INGREDIENTS', only accept all-caps headers or comma lists
    # to avoid false positives on prose sentences like "Ingredients from France."
    if label.isupper() or "," in after_space:
        return True, after_space
    return False, ""


def _match_ingredient_sublabel(text: str) -> tuple[str | None, str]:
    """If ``text`` starts with a recognized ingredient sub-label, return ``(label, remainder)``."""
    match = _SUBLABEL_PREFIX_RE.match(text.strip())
    if not match:
        return None, text
    label = _HORIZONTAL_SPACE_RE.sub(" ", match.group("label")).strip()
    rest = match.group("rest").strip()
    return label, rest


def _is_generic_colon_section_heading(line: str, next_line: str | None = None) -> bool:
    """Conservatively detect unlisted ``Heading: ...`` lines that start a new section."""
    match = _GENERIC_COLON_HEADING_RE.match(line)
    if not match:
        return False

    heading = match.group("heading").strip()
    body = match.group("body").strip()
    if _INGREDIENT_SUBLABEL_RE.match(heading):
        return False

    heading_words = heading.split()
    if len(heading_words) > 3:
        return False

    if not body:
        if next_line is None:
            return True
        if _STOP_SECTION_HEADING_RE.match(next_line) or _is_non_ingredient_prose_line(next_line):
            return True
        if "!" in next_line or "?" in next_line:
            return True
        return "," not in next_line

    body_words = [word.strip(".,;:()[]{}\"'").lower() for word in body.split()]
    if "!" in body or "?" in body:
        return True
    if _PROSE_LINE_OPENER_RE.match(body):
        return True
    if len(body_words) >= 3 and any(word in _COLON_HEADING_PROSE_WORDS for word in body_words):
        return True
    return False


def _is_non_ingredient_prose_line(line: str) -> bool:
    """Return True if a line clearly represents instructions or marketing prose."""
    if _PROSE_LINE_OPENER_RE.match(line):
        return True
    if "," in line:
        return False
    words = [word.strip(".,;:()[]{}\"'").lower() for word in line.split()]
    if len(words) >= 5 and any(word in _PROSE_STOP_WORDS for word in words):
        return True
    return False


def _is_stop_section_line(line: str, next_line: str | None = None) -> bool:
    """Return True if ``line`` clearly marks the start of non-ingredient content."""
    if _STOP_SECTION_HEADING_RE.match(line):
        return True
    if _is_generic_colon_section_heading(line, next_line=next_line):
        return True
    if "!" in line or "?" in line:
        return True
    if _is_non_ingredient_prose_line(line):
        return True
    return False


def _truncate_before_inline_stop_section(
    line: str,
    next_line: str | None = None,
) -> tuple[str, bool]:
    """Strip any same-line trailing section (e.g., ``Directions:``) after ingredients."""
    if _STOP_SECTION_HEADING_RE.match(line) or _is_generic_colon_section_heading(
        line, next_line=next_line
    ):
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


def _line_ends_with_terminal_period(line: str) -> bool:
    return line.endswith(".") and not _TERMINAL_ABBREV_RE.search(line)


def extract_ingredients_section(cleaned_text: str) -> tuple[bool, str]:
    """Detect the INGREDIENTS section and return its bounded lines joined by newlines."""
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
        next_line = _next_non_empty_line(lines, header_idx + 1)
        cleaned_inline, hit_inline_stop = _truncate_before_inline_stop_section(
            inline_text, next_line=next_line
        )
        if cleaned_inline:
            section_lines.append(cleaned_inline)
        if hit_inline_stop:
            return True, "\n".join(section_lines).strip()
        if _line_ends_with_terminal_period(cleaned_inline):
            if next_line is None or _match_ingredient_sublabel(next_line)[0] is None:
                return True, "\n".join(section_lines).strip()

    for idx in range(header_idx + 1, len(lines)):
        line = lines[idx]

        if not line:
            if not section_lines:
                continue
            next_line = _next_non_empty_line(lines, idx + 1)
            if next_line is None:
                break
            after_next = _next_non_empty_line(lines, idx + 2)
            if _is_stop_section_line(next_line, next_line=after_next):
                break
            if "," not in next_line and _match_ingredient_sublabel(next_line)[0] is None:
                break
            continue

        if section_lines and _line_ends_with_terminal_period(section_lines[-1]):
            if _match_ingredient_sublabel(line)[0] is None:
                break

        next_line = _next_non_empty_line(lines, idx + 1)
        cleaned_line, hit_inline_stop = _truncate_before_inline_stop_section(
            line, next_line=next_line
        )
        if not cleaned_line:
            break
        section_lines.append(cleaned_line)

        if hit_inline_stop:
            break
        if _line_ends_with_terminal_period(cleaned_line):
            if next_line is None or _match_ingredient_sublabel(next_line)[0] is None:
                break

    return True, "\n".join(section_lines).strip()


def _matched_parenthesis_positions(text: str) -> tuple[set[int], set[int]]:
    """Return index sets for properly paired ``(`` and ``)`` characters."""
    matched_opens: set[int] = set()
    matched_closes: set[int] = set()
    open_stack: list[int] = []

    for idx, ch in enumerate(text):
        if ch == "(":
            open_stack.append(idx)
        elif ch == ")" and open_stack:
            open_idx = open_stack.pop()
            matched_opens.add(open_idx)
            matched_closes.add(idx)

    return matched_opens, matched_closes


def _has_unbalanced_parentheses(text: str) -> bool:
    """Return True if ``text`` contains unmatched or misordered ``(`` / ``)``."""
    depth = 0
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return True
    return depth != 0


def split_ingredient_items(section_text: str) -> list[str]:
    """Split an ingredient block on list commas without breaking numeric prefixes or matched parentheses."""
    if not section_text:
        return []

    normalized = _HORIZONTAL_SPACE_RE.sub(" ", section_text.replace("\n", " ")).strip()
    if not normalized:
        return []

    matched_opens, matched_closes = _matched_parenthesis_positions(normalized)
    items: list[str] = []
    current: list[str] = []
    paren_depth = 0
    length = len(normalized)

    for idx, ch in enumerate(normalized):
        if idx in matched_opens:
            paren_depth += 1
        elif idx in matched_closes and paren_depth > 0:
            paren_depth -= 1

        if ch == "," and paren_depth == 0:
            prev_is_digit = idx > 0 and normalized[idx - 1].isdigit()
            next_is_digit = idx + 1 < length and normalized[idx + 1].isdigit()
            if not (prev_is_digit and next_is_digit):
                items.append("".join(current))
                current = []
                continue

        current.append(ch)

    if current:
        items.append("".join(current))

    return items


def _strip_candidate_noise(raw_item: str) -> str:
    candidate = _HORIZONTAL_SPACE_RE.sub(" ", raw_item).strip()
    candidate = _LEADING_NOISE_RE.sub("", candidate).strip()
    candidate = _TRAILING_NOISE_RE.sub("", candidate).strip()
    return candidate


def clean_ingredient_candidate(raw_item: str) -> str | None:
    """Clean a single candidate entry and return ``None`` if empty, malformed, or noise."""
    candidate = _strip_candidate_noise(raw_item)

    alnum_only = _NON_ALNUM_RE.sub("", candidate)
    if len(alnum_only) < 2:
        return None
    if not any(ch.isalpha() for ch in candidate):
        return None
    if _has_unbalanced_parentheses(candidate):
        return None
    if "!" in candidate or "?" in candidate:
        return None
    if _NON_INGREDIENT_EXACT_OR_PHRASE_RE.search(candidate):
        return None

    words = [word.strip(".,;:()[]{}\"'").lower() for word in candidate.split()]
    if len(words) >= 6 and any(word in _PROSE_STOP_WORDS for word in words):
        return None

    return candidate


def _group_section_segments(section_text: str) -> list[tuple[str | None, str]]:
    """Split bounded section text into ``(sublabel, joined_text)`` segments."""
    segments: list[tuple[str | None, str]] = []
    current_label: str | None = None
    buffer: list[str] = []

    for line in section_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue

        label, rest = _match_ingredient_sublabel(stripped)
        if label is not None:
            if buffer:
                segments.append((current_label, " ".join(buffer).strip()))
                buffer = []
            current_label = label
            if rest:
                buffer.append(rest)
            continue

        buffer.append(stripped)

    if buffer:
        segments.append((current_label, " ".join(buffer).strip()))

    return segments


def process_ocr_text(raw_text: str) -> OCRTextProcessingResult:
    """Normalize raw OCR text and extract ordered main and labeled ingredients."""
    cleaned_text = normalize_ocr_text(raw_text)
    section_found, section_text = extract_ingredients_section(cleaned_text)

    if not section_found or not section_text:
        return OCRTextProcessingResult(
            cleaned_text=cleaned_text,
            ingredient_section_found=section_found,
            ingredients=[],
            labeled_ingredients={},
            malformed_candidates=[],
        )

    ingredients: list[str] = []
    labeled_ingredients: dict[str, list[str]] = {}
    malformed_candidates: list[str] = []

    for segment_label, segment_text in _group_section_segments(section_text):
        active_label = segment_label
        for raw_item in split_ingredient_items(segment_text):
            stripped_item = _strip_candidate_noise(raw_item)
            inline_label, inline_rest = _match_ingredient_sublabel(stripped_item)
            if inline_label is not None:
                active_label = inline_label
                raw_item = inline_rest
                stripped_item = _strip_candidate_noise(raw_item)

            if _has_unbalanced_parentheses(stripped_item):
                if stripped_item:
                    malformed_candidates.append(stripped_item)
                continue

            cleaned_item = clean_ingredient_candidate(raw_item)
            if cleaned_item is None:
                continue

            if active_label is None:
                ingredients.append(cleaned_item)
            else:
                labeled_ingredients.setdefault(active_label, []).append(cleaned_item)

    return OCRTextProcessingResult(
        cleaned_text=cleaned_text,
        ingredient_section_found=True,
        ingredients=ingredients,
        labeled_ingredients=labeled_ingredients,
        malformed_candidates=malformed_candidates,
    )
