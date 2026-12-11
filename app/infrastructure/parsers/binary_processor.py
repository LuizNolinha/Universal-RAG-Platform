"""Extension point for binary/image files requiring OCR or multimodal extraction."""

from __future__ import annotations

from pathlib import Path

from app.core.exceptions import UnsupportedFileTypeError
from app.domain.entities.document import ParsedDocument

IMAGE_AND_BINARY_EXTENSIONS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".tiff", ".bmp", ".gif"}
)


class UnconfiguredBinaryMediaProcessor:
    """Default placeholder signaling when OCR/multimodal processing is required.

    To enable OCR or multimodal extraction in the future, implement
    `BinaryMediaProcessor` and register it on `ParserRegistry`.
    """

    supported_extensions: frozenset[str] = IMAGE_AND_BINARY_EXTENSIONS

    def can_process(self, filename: str, content_type: str | None = None) -> bool:
        return Path(filename).suffix.lower() in self.supported_extensions

    def process(self, file_path: Path, original_filename: str) -> ParsedDocument:
        raise UnsupportedFileTypeError(
            f"Binary/image file '{original_filename}' requires an OCR or multimodal "
            "BinaryMediaProcessor adapter, which is not configured."
        )
