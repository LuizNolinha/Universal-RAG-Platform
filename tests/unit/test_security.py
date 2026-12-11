"""Unit tests for security helpers: filename sanitization, extensions, size, path traversal."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.core.exceptions import (
    FileTooLargeError,
    SecurityValidationError,
    UnsupportedFileTypeError,
)
from app.core.security import (
    resolve_safe_path,
    sanitize_filename,
    validate_file_extension,
    validate_file_size,
)


def test_sanitize_filename_accepts_normal_name() -> None:
    assert sanitize_filename("contrato_2026.pdf") == "contrato_2026.pdf"


def test_sanitize_filename_blocks_path_traversal() -> None:
    with pytest.raises(SecurityValidationError):
        sanitize_filename("../../etc/passwd")


def test_sanitize_filename_blocks_null_byte() -> None:
    with pytest.raises(SecurityValidationError):
        sanitize_filename("report.pdf\x00.exe")


def test_sanitize_filename_strips_special_chars() -> None:
    cleaned = sanitize_filename("relatório $pecial (v1).pdf")
    assert cleaned.endswith(".pdf")
    assert "/" not in cleaned
    assert "\\" not in cleaned


def test_validate_file_extension_accepts_allowed() -> None:
    allowed = frozenset({".pdf", ".txt", ".md"})
    assert validate_file_extension("DOC.PDF", allowed) == ".pdf"


def test_validate_file_extension_rejects_disallowed() -> None:
    allowed = frozenset({".pdf", ".txt"})
    with pytest.raises(UnsupportedFileTypeError):
        validate_file_extension("malware.exe", allowed)


def test_validate_file_size_checks_empty_and_limit() -> None:
    validate_file_size(100, 1024)
    validate_file_size(10 * 1024 * 1024 * 1024, None)
    with pytest.raises(SecurityValidationError):
        validate_file_size(0, 1024)
    with pytest.raises(FileTooLargeError):
        validate_file_size(2048, 1024)


def test_resolve_safe_path_contains_within_root(tmp_path: Path) -> None:
    resolved = resolve_safe_path(tmp_path, "proj_1", "doc_1", "file.txt")
    assert resolved.parent.parent.parent == tmp_path.resolve()


@pytest.mark.parametrize(
    "bad_segments",
    [
        ("../escape.txt",),
        ("proj_1", "..", "..", "secret.txt"),
        ("/etc/passwd",),
        ("proj\x00id", "doc.txt"),
    ],
)
def test_resolve_safe_path_blocks_escape(tmp_path: Path, bad_segments: tuple[str, ...]) -> None:
    with pytest.raises(SecurityValidationError):
        resolve_safe_path(tmp_path, *bad_segments)
