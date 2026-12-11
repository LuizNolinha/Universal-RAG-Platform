"""PDF document parser preserving per-page provenance."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pypdf import PdfReader

from app.core.exceptions import DocumentParseError
from app.domain.entities.document import ParsedDocument, ParsedSection
from app.infrastructure.parsers.base import BaseExtensionParser


class PDFParser(BaseExtensionParser):
    """Extracts text page-by-page from PDF documents using pypdf."""

    supported_extensions: frozenset[str] = frozenset({".pdf"})

    def parse(self, file_path: Path, original_filename: str) -> ParsedDocument:
        try:
            reader = PdfReader(str(file_path))
            if reader.is_encrypted:
                raise DocumentParseError(
                    f"PDF '{original_filename}' is encrypted and cannot be extracted."
                )

            sections: list[ParsedSection] = []
            for page_idx, page in enumerate(reader.pages, start=1):
                text = (page.extract_text() or "").strip()
                if text:
                    sections.append(
                        ParsedSection(
                            content=text,
                            page=page_idx,
                            location=f"page:{page_idx}",
                        )
                    )

            if not sections:
                raise DocumentParseError(
                    f"PDF '{original_filename}' contains no extractable text "
                    "(scanned PDFs require an OCR BinaryMediaProcessor)."
                )

            pdf_meta: dict[str, Any] = dict(reader.metadata or {})
            metadata = {
                "page_count": len(reader.pages),
                "author": str(pdf_meta.get("/Author", "")) or None,
                "title": str(pdf_meta.get("/Title", "")) or None,
            }
            cleaned_meta = {k: v for k, v in metadata.items() if v is not None}

            return ParsedDocument(
                filename=original_filename,
                file_type=".pdf",
                sections=sections,
                metadata=cleaned_meta,
            )
        except DocumentParseError:
            raise
        except Exception as exc:
            raise DocumentParseError(
                f"Failed to parse PDF '{original_filename}': {exc}"
            ) from exc
