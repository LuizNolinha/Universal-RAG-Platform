"""DOCX document parser extracting paragraphs and tables."""

from __future__ import annotations

from pathlib import Path

from docx import Document as DocxDocument

from app.core.exceptions import DocumentParseError
from app.domain.entities.document import ParsedDocument, ParsedSection
from app.infrastructure.parsers.base import BaseExtensionParser


class DOCXParser(BaseExtensionParser):
    """Extracts paragraphs and tables from Word (.docx) documents."""

    supported_extensions: frozenset[str] = frozenset({".docx"})

    def parse(self, file_path: Path, original_filename: str) -> ParsedDocument:
        try:
            doc = DocxDocument(str(file_path))
            sections: list[ParsedSection] = []

            paragraph_lines = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
            if paragraph_lines:
                sections.append(
                    ParsedSection(
                        content="\n\n".join(paragraph_lines),
                        location=f"paragraphs:1-{len(paragraph_lines)}",
                    )
                )

            for table_idx, table in enumerate(doc.tables, start=1):
                rows_text: list[str] = []
                for row in table.rows:
                    cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                    if any(cells):
                        rows_text.append(" | ".join(cells))
                if rows_text:
                    sections.append(
                        ParsedSection(
                            content="\n".join(rows_text),
                            location=f"table:{table_idx}",
                        )
                    )

            if not sections:
                raise DocumentParseError(
                    f"DOCX file '{original_filename}' contains no extractable text."
                )

            core_props = doc.core_properties
            metadata = {
                "paragraph_count": len(paragraph_lines),
                "table_count": len(doc.tables),
                "title": core_props.title or None,
                "author": core_props.author or None,
            }
            cleaned_meta = {k: v for k, v in metadata.items() if v is not None}

            return ParsedDocument(
                filename=original_filename,
                file_type=".docx",
                sections=sections,
                metadata=cleaned_meta,
            )
        except DocumentParseError:
            raise
        except Exception as exc:
            raise DocumentParseError(
                f"Failed to parse DOCX '{original_filename}': {exc}"
            ) from exc
