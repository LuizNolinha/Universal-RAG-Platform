"""HTML document parser stripping non-content tags and preserving page title."""

from __future__ import annotations

import re
from pathlib import Path

from bs4 import BeautifulSoup

from app.core.exceptions import DocumentParseError
from app.domain.entities.document import ParsedDocument, ParsedSection
from app.infrastructure.parsers.base import BaseExtensionParser, decode_text_bytes

_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


class HTMLParser(BaseExtensionParser):
    """Extracts clean visible text and title metadata from HTML documents."""

    supported_extensions: frozenset[str] = frozenset({".html", ".htm"})

    def parse(self, file_path: Path, original_filename: str) -> ParsedDocument:
        try:
            raw = file_path.read_bytes()
            text, encoding = decode_text_bytes(raw)
            soup = BeautifulSoup(text, "lxml")

            title = (
                soup.title.string.strip()
                if soup.title and soup.title.string
                else None
            )

            for tag in soup(["script", "style", "noscript", "svg", "iframe"]):
                tag.decompose()

            extracted = soup.get_text(separator="\n")
            lines = [line.strip() for line in extracted.splitlines() if line.strip()]
            cleaned = _MULTI_NEWLINE_RE.sub("\n\n", "\n".join(lines)).strip()

            if not cleaned:
                raise DocumentParseError(
                    f"HTML file '{original_filename}' contains no extractable text."
                )

            metadata = {"encoding": encoding}
            if title:
                metadata["title"] = title

            return ParsedDocument(
                filename=original_filename,
                file_type=Path(original_filename).suffix.lower() or ".html",
                sections=[
                    ParsedSection(
                        content=cleaned,
                        location=f"title:{title}" if title else "html:body",
                    )
                ],
                metadata=metadata,
            )
        except DocumentParseError:
            raise
        except Exception as exc:
            raise DocumentParseError(
                f"Failed to parse HTML '{original_filename}': {exc}"
            ) from exc
