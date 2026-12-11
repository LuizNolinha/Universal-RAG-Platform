"""Domain port interfaces for document parsing and binary/media processing."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from app.domain.entities.document import ParsedDocument


@runtime_checkable
class DocumentParser(Protocol):
    """Adapter contract for extracting structured text and metadata from a file format."""

    supported_extensions: frozenset[str]

    def can_parse(self, filename: str, content_type: str | None = None) -> bool: ...

    def parse(self, file_path: Path, original_filename: str) -> ParsedDocument: ...


@runtime_checkable
class BinaryMediaProcessor(Protocol):
    """Extension port for OCR or multimodal processing of images/binary files."""

    supported_extensions: frozenset[str]

    def can_process(self, filename: str, content_type: str | None = None) -> bool: ...

    def process(self, file_path: Path, original_filename: str) -> ParsedDocument: ...
