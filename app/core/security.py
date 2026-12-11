"""Security helpers for filename sanitization, path traversal guards, and upload checks."""

from __future__ import annotations

import re
from pathlib import Path

from app.core.exceptions import (
    FileTooLargeError,
    SecurityValidationError,
    UnsupportedFileTypeError,
)

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._\- ]+")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")


def sanitize_filename(filename: str) -> str:
    """Return a safe display filename stripped of directory components and control chars."""
    if not filename or not filename.strip():
        raise SecurityValidationError("Filename cannot be empty.")

    if "\x00" in filename:
        raise SecurityValidationError("Filename contains null bytes.")

    # Reject raw traversal patterns before extracting basename
    normalized = filename.replace("\\", "/")
    if ".." in Path(normalized).parts:
        raise SecurityValidationError("Filename contains path traversal sequences.")

    base = Path(normalized).name.strip()
    base = _CONTROL_CHARS_RE.sub("", base)
    base = _SAFE_FILENAME_RE.sub("_", base).strip(". ")

    if not base:
        raise SecurityValidationError("Filename is invalid after sanitization.")

    return base[:200]


def validate_file_extension(filename: str, allowed_extensions: frozenset[str]) -> str:
    """Validate and return the normalized lowercase file extension."""
    sanitized = sanitize_filename(filename)
    ext = Path(sanitized).suffix.lower()
    if not ext or ext not in allowed_extensions:
        raise UnsupportedFileTypeError(
            f"File extension '{ext or 'none'}' is not supported.",
            details={"allowed_extensions": sorted(allowed_extensions)},
        )
    return ext


def validate_file_size(size_bytes: int, max_size_bytes: int | None = None) -> None:
    """Ensure uploaded payload size is non-empty and within optional configured limits."""
    if size_bytes <= 0:
        raise SecurityValidationError("Uploaded file is empty.")
    if max_size_bytes is not None and max_size_bytes > 0 and size_bytes > max_size_bytes:
        raise FileTooLargeError(
            f"File exceeds maximum allowed size of {max_size_bytes} bytes.",
            details={"size_bytes": size_bytes, "max_size_bytes": max_size_bytes},
        )


def resolve_safe_path(base_dir: Path, *relative_parts: str) -> Path:
    """Resolve a path strictly inside base_dir, blocking any traversal escape."""
    resolved_base = base_dir.resolve()
    for part in relative_parts:
        if not part or "\x00" in part:
            raise SecurityValidationError("Invalid path segment.")
        normalized = part.replace("\\", "/")
        if normalized.startswith("/") or ".." in Path(normalized).parts:
            raise SecurityValidationError("Path traversal attempt detected.")

    candidate = (resolved_base.joinpath(*relative_parts)).resolve()
    try:
        candidate.relative_to(resolved_base)
    except ValueError as exc:
        raise SecurityValidationError("Resolved path escapes storage root.") from exc

    return candidate
