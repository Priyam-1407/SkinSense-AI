# SkinSense Code Review & Verification

## 1. `backend/app/config.py`

```python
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
```

---

## 2. `backend/app/services/image_upload.py`

```python
"""Product image validation and safe disk persistence service."""

from dataclasses import dataclass
import logging
import os
from pathlib import Path, PurePosixPath
import re
import tempfile
import uuid

from fastapi import UploadFile, status

from app.config import UploadSettings, get_upload_settings
from app.models.upload import ImageUploadResponse

logger = logging.getLogger(__name__)

_MIN_HEADER_BYTES = 12
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")


@dataclass(frozen=True)
class ImageFormatSpec:
    """Canonical specification for a supported image format."""

    format_name: str
    mime_type: str
    canonical_ext: str
    allowed_exts: frozenset[str]


_JPEG_SPEC = ImageFormatSpec(
    format_name="jpeg",
    mime_type="image/jpeg",
    canonical_ext=".jpg",
    allowed_exts=frozenset({".jpg", ".jpeg"}),
)
_PNG_SPEC = ImageFormatSpec(
    format_name="png",
    mime_type="image/png",
    canonical_ext=".png",
    allowed_exts=frozenset({".png"}),
)
_WEBP_SPEC = ImageFormatSpec(
    format_name="webp",
    mime_type="image/webp",
    canonical_ext=".webp",
    allowed_exts=frozenset({".webp"}),
)

ALLOWED_IMAGE_SPECS: tuple[ImageFormatSpec, ...] = (_JPEG_SPEC, _PNG_SPEC, _WEBP_SPEC)
ALLOWED_MIME_TYPES: frozenset[str] = frozenset(spec.mime_type for spec in ALLOWED_IMAGE_SPECS)


class UploadValidationError(Exception):
    """Raised when an uploaded file fails client-facing validation checks."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class UploadStorageError(Exception):
    """Raised when storing a validated upload fails unexpectedly on the server."""

    def __init__(self, detail: str = "Failed to store uploaded image.") -> None:
        super().__init__(detail)
        self.detail = detail


def detect_image_format(header: bytes) -> ImageFormatSpec | None:
    """Detect an allowed image format purely from leading magic bytes.

    This check is independent of client-supplied MIME types and filenames.
    WEBP detection verifies both the leading ``RIFF`` container header and the
    ``WEBP`` signature at byte offset 8.
    """
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return _PNG_SPEC
    if header.startswith(b"\xff\xd8\xff"):
        return _JPEG_SPEC
    if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WEBP":
        return _WEBP_SPEC
    return None


def sanitize_original_filename(raw_filename: str | None) -> str | None:
    """Return a safe display-only basename or ``None`` if unusable.

    Client filenames are never used to construct filesystem paths.
    """
    if not raw_filename:
        return None
    # Split on both POSIX and Windows separators regardless of server OS.
    basename = raw_filename.replace("\\", "/").rsplit("/", 1)[-1]
    cleaned = _CONTROL_CHARS_RE.sub("", basename).strip()
    if not cleaned or cleaned in {".", ".."}:
        return None
    return cleaned


def _validate_declared_metadata(
    declared_content_type: str | None,
    original_filename: str | None,
    detected: ImageFormatSpec,
) -> None:
    """Verify optional client metadata does not conflict with binary signature."""
    if declared_content_type is not None:
        normalized_mime = declared_content_type.split(";", 1)[0].strip().lower()
        if normalized_mime and normalized_mime not in ALLOWED_MIME_TYPES:
            raise UploadValidationError(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail="Only JPEG, PNG, and WEBP images are allowed.",
            )
        if normalized_mime and normalized_mime != detected.mime_type:
            raise UploadValidationError(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file content does not match its declared Content-Type.",
            )

    if original_filename:
        ext = PurePosixPath(original_filename).suffix.lower()
        if ext and ext not in detected.allowed_exts:
            raise UploadValidationError(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded filename extension does not match the image content.",
            )


def _resolve_target_directory(settings: UploadSettings) -> tuple[Path, Path]:
    """Resolve and verify the dedicated product upload directory."""
    subdir = settings.product_subdir
    if not subdir or subdir in {".", ".."} or "/" in subdir or "\\" in subdir:
        raise UploadStorageError("Invalid upload directory configuration.")

    base_dir = settings.upload_dir.resolve()
    target_dir = (base_dir / subdir).resolve()
    if not target_dir.is_relative_to(base_dir):
        raise UploadStorageError("Invalid upload directory configuration.")

    target_dir.mkdir(parents=True, exist_ok=True)
    # Re-resolve after mkdir to ensure no symlink escapes the configured root.
    resolved_base = base_dir.resolve()
    resolved_target = target_dir.resolve()
    if not resolved_target.is_relative_to(resolved_base) or not resolved_target.is_dir():
        raise UploadStorageError("Invalid upload directory configuration.")
    return resolved_base, resolved_target


def _ensure_within_directory(candidate: Path, directory: Path) -> Path:
    resolved = candidate.resolve()
    if not resolved.is_relative_to(directory):
        raise UploadStorageError("Resolved file path escapes upload directory.")
    return resolved


async def _read_header_and_validate(
    upload_file: UploadFile,
    settings: UploadSettings,
    original_filename: str | None,
) -> tuple[ImageFormatSpec, bytes, int]:
    """Read initial bytes from the stream, enforce size limit, and detect format."""
    header_buf = bytearray()
    total_bytes = 0

    while len(header_buf) < _MIN_HEADER_BYTES:
        chunk = await upload_file.read(settings.chunk_size_bytes)
        if not chunk:
            break
        total_bytes += len(chunk)
        if total_bytes > settings.max_file_size_bytes:
            raise UploadValidationError(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=(
                    f"File exceeds the maximum allowed size of "
                    f"{settings.max_file_size_bytes} bytes."
                ),
            )
        header_buf.extend(chunk)

    if total_bytes == 0:
        raise UploadValidationError(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    detected = detect_image_format(bytes(header_buf[:_MIN_HEADER_BYTES]))
    if detected is None:
        raise UploadValidationError(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Invalid or unsupported image file. Only JPEG, PNG, and WEBP images are allowed.",
        )

    _validate_declared_metadata(upload_file.content_type, original_filename, detected)
    return detected, bytes(header_buf), total_bytes


async def save_product_image(
    upload_file: UploadFile,
    settings: UploadSettings | None = None,
) -> ImageUploadResponse:
    """Validate and persist an uploaded product image safely to disk.

    Note:
        Application-level streaming limits stop reading once
        ``settings.max_file_size_bytes`` is exceeded, but do not alone enforce
        an incoming HTTP request-body limit before multipart parsing/spooling.
    """
    active_settings = settings or get_upload_settings()
    original_filename = sanitize_original_filename(upload_file.filename)

    detected, initial_bytes, total_bytes = await _read_header_and_validate(
        upload_file=upload_file,
        settings=active_settings,
        original_filename=original_filename,
    )

    try:
        _, target_dir = _resolve_target_directory(active_settings)
    except UploadStorageError:
        raise
    except OSError as exc:
        logger.exception("Failed to prepare upload directory: %s", exc)
        raise UploadStorageError() from exc

    file_id = uuid.uuid4().hex
    final_filename = f"{file_id}{detected.canonical_ext}"
    final_path = _ensure_within_directory(target_dir / final_filename, target_dir)

    temp_path: Path | None = None
    tmp_handle = None

    try:
        tmp_handle = tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target_dir,
            prefix=f".{file_id}_",
            suffix=".tmp",
            delete=False,
        )
        temp_path = _ensure_within_directory(Path(tmp_handle.name), target_dir)
        tmp_handle.write(initial_bytes)

        while True:
            chunk = await upload_file.read(active_settings.chunk_size_bytes)
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > active_settings.max_file_size_bytes:
                raise UploadValidationError(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    detail=(
                        f"File exceeds the maximum allowed size of "
                        f"{active_settings.max_file_size_bytes} bytes."
                    ),
                )
            tmp_handle.write(chunk)

        tmp_handle.flush()
        os.fsync(tmp_handle.fileno())
        tmp_handle.close()
        tmp_handle = None

        os.replace(temp_path, final_path)
        temp_path = None
    except UploadValidationError:
        raise
    except OSError as exc:
        logger.exception("I/O error while saving uploaded product image: %s", exc)
        raise UploadStorageError() from exc
    except Exception as exc:
        logger.exception("Unexpected error while saving uploaded product image: %s", exc)
        raise UploadStorageError() from exc
    finally:
        if tmp_handle is not None:
            try:
                tmp_handle.close()
            except OSError:
                pass
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                logger.warning("Failed to remove temporary upload file.")

    relative_storage_path = f"{active_settings.product_subdir}/{final_filename}"
    return ImageUploadResponse(
        message="Product image uploaded successfully",
        file_id=file_id,
        filename=final_filename,
        original_filename=original_filename,
        content_type=detected.mime_type,
        size_bytes=total_bytes,
        storage_path=relative_storage_path,
    )
```

---

## 3. `backend/app/routes/upload.py`

```python
"""Product image upload routes."""

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status

from app.config import UploadSettings, get_upload_settings
from app.models.upload import ImageUploadResponse
from app.services.image_upload import (
    UploadStorageError,
    UploadValidationError,
    save_product_image,
)

router = APIRouter(tags=["Uploads"])


@router.post(
    "/upload",
    response_model=ImageUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a product image",
    description=(
        "Accepts a JPEG, PNG, or WEBP image via multipart/form-data, validates "
        "its binary signature and streaming size limit, and stores it under a "
        "server-generated UUID filename."
    ),
)
async def upload_image(
    file: UploadFile = File(...),
    settings: UploadSettings = Depends(get_upload_settings),
) -> ImageUploadResponse:
    """Handle multipart product image uploads."""
    try:
        return await save_product_image(file, settings=settings)
    except UploadValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    except UploadStorageError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=exc.detail,
        ) from exc
    finally:
        await file.close()
```

---

## 4. `backend/app/models/upload.py`

```python
"""Pydantic response schemas for image upload endpoints."""

from pydantic import BaseModel, Field


class ImageUploadResponse(BaseModel):
    """Structured response returned after a product image upload succeeds."""

    message: str = Field(..., description="Human-readable upload status message.")
    file_id: str = Field(..., description="Server-generated unique identifier for the image.")
    filename: str = Field(..., description="Server-generated unique filename stored on disk.")
    original_filename: str | None = Field(
        default=None,
        description="Sanitized basename of the client-supplied filename, if provided.",
    )
    content_type: str = Field(..., description="Signature-verified MIME type of the image.")
    size_bytes: int = Field(..., ge=1, description="Exact size of the stored image in bytes.")
    storage_path: str = Field(
        ...,
        description="Relative storage path within the upload root (never an absolute host path).",
    )
```

---

## 5. `backend/app/main.py`

```python
from fastapi import FastAPI

from app.routes.upload import router as upload_router

app = FastAPI(
    title="SkinSense AI",
    description="AI-powered skincare ingredient analysis",
    version="1.0.0",
)

app.include_router(upload_router)


@app.get("/")
def home():
    return {
        "message": "Welcome to SkinSense AI",
        "status": "Application is running",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
    }
```

---

## 6. Test Execution Output

Command executed from `C:\Users\priya\Documents\GitHub\SkinSense`:

```powershell
.\backend\venv\Scripts\python.exe C:\Users\priya\.gemini\antigravity\brain\c43620ee-4721-4580-9b7b-429c74cba48d\scratch\verify_upload.py
```

Exit code: `0`

```text
I/O error while saving uploaded product image: disk full C:\secret\path
Traceback (most recent call last):
  File "C:\Users\priya\Documents\GitHub\SkinSense\backend\app\services\image_upload.py", line 265, in save_product_image
    os.replace(temp_path, final_path)
    ~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^
  File "C:\Program Files\WindowsApps\PythonSoftwareFoundation.Python.3.13_3.13.3824.0_x64__qbz5n2kfra8p0\Lib\unittest\mock.py", line 1169, in __call__
    return self._mock_call(*args, **kwargs)
           ~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^
  File "C:\Program Files\WindowsApps\PythonSoftwareFoundation.Python.3.13_3.13.3824.0_x64__qbz5n2kfra8p0\Lib\unittest\mock.py", line 1173, in _execute_mock_call
    return self._execute_mock_call(*args, **kwargs)
           ~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^
  File "C:\Program Files\WindowsApps\PythonSoftwareFoundation.Python.3.13_3.13.3824.0_x64__qbz5n2kfra8p0\Lib\unittest\mock.py", line 1234, in _execute_mock_call
    raise effect
OSError: disk full C:\secret\path
PASS: GET / preserved
PASS: GET /health preserved
PASS: Valid JPEG upload (8a304d40b802472dbda69ac980ee9a15.jpg)
PASS: Valid PNG upload + path traversal filename neutralized
PASS: Valid WEBP upload (RIFF + WEBP verified)
PASS: RIFF/AVI spoofed as image/webp rejected (415)
PASS: Plain text spoofed as image/png rejected (415)
PASS: PNG bytes declared as image/jpeg rejected (400)
PASS: PNG bytes with .jpg extension rejected (400)
PASS: Empty file rejected (400)
PASS: Oversized file rejected (413) with zero partial files left
PASS: Missing required 'file' field rejected (422)
PASS: Extensionless + missing MIME PNG detected independently by signature
PASS: Storage OSError sanitized (no internal details) and temp file removed
ALL 14 CHECKS PASSED
```
