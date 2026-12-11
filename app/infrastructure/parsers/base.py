"""Shared base helper for extension-based document parsers."""

from __future__ import annotations

from pathlib import Path

from charset_normalizer import from_bytes


class BaseExtensionParser:
    """Reusable extension matching helper for concrete parser adapters."""

    supported_extensions: frozenset[str] = frozenset()

    def can_parse(self, filename: str, content_type: str | None = None) -> bool:
        return Path(filename).suffix.lower() in self.supported_extensions


def decode_text_bytes(raw: bytes) -> tuple[str, str]:
    """Decode bytes using UTF-8 fast-path with charset-normalizer fallback."""
    try:
        return raw.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        best = from_bytes(raw).best()
        if best is not None:
            return str(best), best.encoding
        return raw.decode("latin-1", errors="replace"), "latin-1"
