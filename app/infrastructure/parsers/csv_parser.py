"""CSV parser preserving column headers and row ranges."""

from __future__ import annotations

import csv
import io
from pathlib import Path

from app.core.exceptions import DocumentParseError
from app.domain.entities.document import ParsedDocument, ParsedSection
from app.infrastructure.parsers.base import BaseExtensionParser, decode_text_bytes

_ROWS_PER_SECTION = 50


class CSVParser(BaseExtensionParser):
    """Extracts header-aware structured text from CSV files."""

    supported_extensions: frozenset[str] = frozenset({".csv"})

    def parse(self, file_path: Path, original_filename: str) -> ParsedDocument:
        try:
            raw = file_path.read_bytes()
            text, encoding = decode_text_bytes(raw)
            if not text.strip():
                raise DocumentParseError(f"CSV file '{original_filename}' is empty.")

            sample = text[:4096]
            try:
                dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
            except csv.Error:
                dialect = csv.excel

            reader = csv.reader(io.StringIO(text), dialect=dialect)
            rows = [row for row in reader if any(cell.strip() for cell in row)]
            if not rows:
                raise DocumentParseError(f"CSV file '{original_filename}' contains no rows.")

            headers = [h.strip() or f"col_{i}" for i, h in enumerate(rows[0], start=1)]
            data_rows = rows[1:] if len(rows) > 1 else []

            formatted_rows: list[str] = []
            if data_rows:
                for row in data_rows:
                    pairs = [
                        f"{headers[idx]}: {val.strip()}"
                        for idx, val in enumerate(row)
                        if idx < len(headers) and val.strip()
                    ]
                    if pairs:
                        formatted_rows.append(" | ".join(pairs))
            else:
                formatted_rows.append(" | ".join(headers))

            sections: list[ParsedSection] = []
            for start in range(0, len(formatted_rows), _ROWS_PER_SECTION):
                batch = formatted_rows[start : start + _ROWS_PER_SECTION]
                end_row = start + len(batch)
                sections.append(
                    ParsedSection(
                        content="\n".join(batch),
                        location=f"rows:{start + 1}-{end_row}",
                    )
                )

            return ParsedDocument(
                filename=original_filename,
                file_type=".csv",
                sections=sections,
                metadata={
                    "encoding": encoding,
                    "columns": headers,
                    "row_count": len(data_rows),
                },
            )
        except DocumentParseError:
            raise
        except Exception as exc:
            raise DocumentParseError(
                f"Failed to parse CSV '{original_filename}': {exc}"
            ) from exc
