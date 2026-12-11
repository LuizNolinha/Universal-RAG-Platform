"""Markdown (.md) parser preserving heading hierarchy as location metadata."""

from __future__ import annotations

import re
from pathlib import Path

from app.core.exceptions import DocumentParseError
from app.domain.entities.document import ParsedDocument, ParsedSection
from app.infrastructure.parsers.base import BaseExtensionParser, decode_text_bytes

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


class MarkdownParser(BaseExtensionParser):
    """Splits Markdown documents by heading sections while keeping full content."""

    supported_extensions: frozenset[str] = frozenset({".md"})

    def parse(self, file_path: Path, original_filename: str) -> ParsedDocument:
        try:
            raw = file_path.read_bytes()
            text, encoding = decode_text_bytes(raw)
            normalized = text.replace("\r\n", "\n").strip()
            if not normalized:
                raise DocumentParseError(f"Markdown file '{original_filename}' is empty.")

            sections: list[ParsedSection] = []
            current_heading = "document"
            buffer: list[str] = []
            headings: list[str] = []

            for line in normalized.splitlines():
                match = _HEADING_RE.match(line)
                if match:
                    if buffer:
                        content = "\n".join(buffer).strip()
                        if content:
                            sections.append(
                                ParsedSection(
                                    content=content,
                                    location=f"heading:{current_heading}",
                                )
                            )
                        buffer = []
                    current_heading = match.group(2).strip()
                    headings.append(current_heading)
                    buffer.append(line)
                else:
                    buffer.append(line)

            if buffer:
                content = "\n".join(buffer).strip()
                if content:
                    sections.append(
                        ParsedSection(
                            content=content,
                            location=f"heading:{current_heading}",
                        )
                    )

            return ParsedDocument(
                filename=original_filename,
                file_type=".md",
                sections=sections,
                metadata={"encoding": encoding, "headings": headings[:50]},
            )
        except DocumentParseError:
            raise
        except Exception as exc:
            raise DocumentParseError(
                f"Failed to parse Markdown '{original_filename}': {exc}"
            ) from exc
