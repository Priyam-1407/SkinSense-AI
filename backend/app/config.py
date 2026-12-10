"""Application configuration for SkinSense backend.

Configuration values are read explicitly from process environment variables
(``os.environ``) with safe defaults. ``.env`` files are not automatically loaded
by the application because no dotenv loader is included in project dependencies.
"""

from dataclasses import dataclass
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BASE_DIR.parent
DEFAULT_UPLOAD_DIR = BASE_DIR / "uploads"
DEFAULT_PRODUCT_SUBDIR = "products"
DEFAULT_MAX_UPLOAD_SIZE_BYTES = 5 * 1024 * 1024  # 5 MiB
DEFAULT_UPLOAD_CHUNK_SIZE_BYTES = 64 * 1024  # 64 KiB
DEFAULT_INGREDIENTS_KB_PATH = REPO_ROOT / "data" / "ingredients_kb.json"
DEFAULT_MIN_SIMILARITY_THRESHOLD = 0.65
DEFAULT_TOP_K_CANDIDATES = 5
DEFAULT_EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def _parse_positive_int(env_var: str, default: int) -> int:
    raw = os.environ.get(env_var)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{env_var} must be a positive integer.") from exc
    if value <= 0:
        raise ValueError(f"{env_var} must be greater than zero.")
    return value


def _resolve_upload_dir() -> Path:
    raw = os.environ.get("UPLOAD_DIR")
    if raw is None or not raw.strip():
        return DEFAULT_UPLOAD_DIR.resolve()
    return Path(raw.strip()).expanduser().resolve()


@dataclass(frozen=True)
class UploadSettings:
    """Settings controlling product image upload validation and storage.

    Note:
        ``max_file_size_bytes`` enforces an application-level streaming read
        limit when consuming ``UploadFile``. It does not alone enforce an
        incoming HTTP request-body size limit before multipart parsing/spooling;
        enforce hard body limits at the reverse proxy or ASGI server layer.
    """

    upload_dir: Path
    product_subdir: str = DEFAULT_PRODUCT_SUBDIR
    max_file_size_bytes: int = DEFAULT_MAX_UPLOAD_SIZE_BYTES
    chunk_size_bytes: int = DEFAULT_UPLOAD_CHUNK_SIZE_BYTES


def get_upload_settings() -> UploadSettings:
    """Build ``UploadSettings`` from current ``os.environ`` values."""
    return UploadSettings(
        upload_dir=_resolve_upload_dir(),
        product_subdir=DEFAULT_PRODUCT_SUBDIR,
        max_file_size_bytes=_parse_positive_int(
            "MAX_UPLOAD_SIZE_BYTES",
            DEFAULT_MAX_UPLOAD_SIZE_BYTES,
        ),
        chunk_size_bytes=_parse_positive_int(
            "UPLOAD_CHUNK_SIZE_BYTES",
            DEFAULT_UPLOAD_CHUNK_SIZE_BYTES,
        ),
    )


def _parse_similarity_threshold(env_var: str, default: float) -> float:
    raw = os.environ.get(env_var)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"{env_var} must be a float between 0.0 and 1.0.") from exc
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{env_var} must be between 0.0 and 1.0.")
    return value


def _resolve_kb_path() -> Path:
    raw = os.environ.get("INGREDIENTS_KB_PATH")
    if raw is None or not raw.strip():
        return DEFAULT_INGREDIENTS_KB_PATH.resolve()
    return Path(raw.strip()).expanduser().resolve()


@dataclass(frozen=True)
class MatchingSettings:
    """Settings for ingredient knowledge-base loading and candidate matching."""

    kb_path: Path
    min_similarity_threshold: float = DEFAULT_MIN_SIMILARITY_THRESHOLD
    top_k_candidates: int = DEFAULT_TOP_K_CANDIDATES
    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL_NAME


def get_matching_settings() -> MatchingSettings:
    """Build ``MatchingSettings`` from current ``os.environ`` values."""
    model_name = os.environ.get("MATCHING_EMBEDDING_MODEL", "").strip()
    return MatchingSettings(
        kb_path=_resolve_kb_path(),
        min_similarity_threshold=_parse_similarity_threshold(
            "MATCHING_MIN_SIMILARITY",
            DEFAULT_MIN_SIMILARITY_THRESHOLD,
        ),
        top_k_candidates=_parse_positive_int(
            "MATCHING_TOP_K_CANDIDATES",
            DEFAULT_TOP_K_CANDIDATES,
        ),
        embedding_model_name=model_name or DEFAULT_EMBEDDING_MODEL_NAME,
    )
