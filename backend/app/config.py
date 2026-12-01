"""Application configuration for SkinSense backend.

Configuration values are read explicitly from process environment variables
(``os.environ``) with safe defaults. ``.env`` files are not automatically loaded
by the application because no dotenv loader is included in project dependencies.
"""

from dataclasses import dataclass
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_UPLOAD_DIR = BASE_DIR / "uploads"
DEFAULT_PRODUCT_SUBDIR = "products"
DEFAULT_MAX_UPLOAD_SIZE_BYTES = 5 * 1024 * 1024  # 5 MiB
DEFAULT_UPLOAD_CHUNK_SIZE_BYTES = 64 * 1024  # 64 KiB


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
