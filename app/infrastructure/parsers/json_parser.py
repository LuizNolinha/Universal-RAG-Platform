"""JSON document parser converting structured objects into traceable text sections."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.core.exceptions import DocumentParseError
from app.domain.entities.document import ParsedDocument, ParsedSection
from app.infrastructure.parsers.base import BaseExtensionParser, decode_text_bytes


def _flatten_json(value: Any, prefix: str = "") -> list[str]:
    lines: list[str] = []
    if isinstance(value, dict):
        for k, v in value.items():
            key_path = f"{prefix}.{k}" if prefix else str(k)
            lines.extend(_flatten_json(v, key_path))
    elif isinstance(value, list):
        for idx, item in enumerate(value):
            key_path = f"{prefix}[{idx}]"
            lines.extend(_flatten_json(item, key_path))
    else:
        rendered = "null" if value is None else str(value)
        lines.append(f"{prefix}: {rendered}" if prefix else rendered)
    return lines


class JSONParser(BaseExtensionParser):
    """Extracts structured key-path sections from JSON files."""

    supported_extensions: frozenset[str] = frozenset({".json"})

    def parse(self, file_path: Path, original_filename: str) -> ParsedDocument:
        try:
            raw = file_path.read_bytes()
            text, encoding = decode_text_bytes(raw)
            data = json.loads(text)

            sections: list[ParsedSection] = []
            if isinstance(data, dict):
                for key, val in data.items():
                    lines = _flatten_json(val, str(key))
                    if lines:
                        sections.append(
                            ParsedSection(
                                content="\n".join(lines),
                                location=f"path:{key}",
                            )
                        )
            elif isinstance(data, list):
                for idx, item in enumerate(data):
                    lines = _flatten_json(item, f"[{idx}]")
                    if lines:
                        sections.append(
                            ParsedSection(
                                content="\n".join(lines),
                                location=f"path:[{idx}]",
                            )
                        )
            else:
                content = str(data).strip()
                if content:
                    sections.append(ParsedSection(content=content, location="path:$"))

            if not sections:
                raise DocumentParseError(
                    f"JSON file '{original_filename}' contains no extractable content."
                )

            return ParsedDocument(
                filename=original_filename,
                file_type=".json",
                sections=sections,
                metadata={"encoding": encoding, "root_type": type(data).__name__},
            )
        except DocumentParseError:
            raise
        except json.JSONDecodeError as exc:
            raise DocumentParseError(
                f"Invalid JSON in '{original_filename}': {exc}"
            ) from exc
        except Exception as exc:
            raise DocumentParseError(
                f"Failed to parse JSON '{original_filename}': {exc}"
            ) from exc
