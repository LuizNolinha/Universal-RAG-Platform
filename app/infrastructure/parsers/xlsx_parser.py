"""Excel (.xlsx) parser extracting sheet-by-sheet header-aware rows."""

from __future__ import annotations

from pathlib import Path

from openpyxl import load_workbook

from app.core.exceptions import DocumentParseError
from app.domain.entities.document import ParsedDocument, ParsedSection
from app.infrastructure.parsers.base import BaseExtensionParser


class XLSXParser(BaseExtensionParser):
    """Extracts tabular content per worksheet from Excel (.xlsx) workbooks."""

    supported_extensions: frozenset[str] = frozenset({".xlsx"})

    def parse(self, file_path: Path, original_filename: str) -> ParsedDocument:
        workbook = None
        try:
            workbook = load_workbook(filename=str(file_path), read_only=True, data_only=True)
            sections: list[ParsedSection] = []
            sheet_names: list[str] = []

            for sheet in workbook.worksheets:
                sheet_names.append(sheet.title)
                raw_rows = [
                    ["" if cell is None else str(cell).strip() for cell in row]
                    for row in sheet.iter_rows(values_only=True)
                ]
                non_empty_rows = [r for r in raw_rows if any(r)]
                if not non_empty_rows:
                    continue

                headers = [
                    col or f"col_{idx}" for idx, col in enumerate(non_empty_rows[0], start=1)
                ]
                data_rows = non_empty_rows[1:]
                lines: list[str] = []
                if data_rows:
                    for row in data_rows:
                        pairs = [
                            f"{headers[idx]}: {val}"
                            for idx, val in enumerate(row)
                            if idx < len(headers) and val
                        ]
                        if pairs:
                            lines.append(" | ".join(pairs))
                else:
                    lines.append(" | ".join(headers))

                if lines:
                    sections.append(
                        ParsedSection(
                            content="\n".join(lines),
                            location=f"sheet:{sheet.title}",
                        )
                    )

            if not sections:
                raise DocumentParseError(
                    f"XLSX file '{original_filename}' contains no extractable cells."
                )

            return ParsedDocument(
                filename=original_filename,
                file_type=".xlsx",
                sections=sections,
                metadata={"sheets": sheet_names, "sheet_count": len(sheet_names)},
            )
        except DocumentParseError:
            raise
        except Exception as exc:
            raise DocumentParseError(
                f"Failed to parse XLSX '{original_filename}': {exc}"
            ) from exc
        finally:
            if workbook is not None:
                workbook.close()
