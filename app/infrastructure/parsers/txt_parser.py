"""Plain text (.txt) document parser with automatic encoding detection."""

from __future__ import annotations

from pathlib import Path

from app.core.exceptions import DocumentParseError
from app.domain.entities.document import ParsedDocument, ParsedSection
from app.infrastructure.parsers.base import BaseExtensionParser, decode_text_bytes


class TXTParser(BaseExtensionParser):
    """Extracts text and line metadata from plain text files."""

    supported_extensions: frozenset[str] = frozenset({".txt"})

    def parse(self, file_path: Path, original_filename: str) -> ParsedDocument:
        try:
            raw = file_path.read_bytes()
            text, encoding = decode_text_bytes(raw)
            cleaned = text.replace("\r\n", "\n").strip()
            if not cleaned:
                raise DocumentParseError(f"TXT file '{original_filename}' is empty.")

            line_count = cleaned.count("\n") + 1
            return ParsedDocument(
                filename=original_filename,
                file_type=".txt",
                sections=[
                    ParsedSection(
                        content=cleaned,
                        location=f"lines:1-{line_count}",
                    )
                ],
                metadata={"encoding": encoding, "line_count": line_count},
            )
        except DocumentParseError:
            raise
        except Exception as exc:
            raise DocumentParseError(
                f"Failed to parse TXT '{original_filename}': {exc}"
            ) from exc
