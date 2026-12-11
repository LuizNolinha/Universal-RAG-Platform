"""Extensible ParserRegistry (Open/Closed Principle) for auto-detecting document parsers."""

from __future__ import annotations

from pathlib import Path

from app.core.exceptions import UnsupportedFileTypeError
from app.domain.entities.document import ParsedDocument
from app.domain.interfaces.parser import BinaryMediaProcessor, DocumentParser
from app.infrastructure.parsers.binary_processor import UnconfiguredBinaryMediaProcessor
from app.infrastructure.parsers.csv_parser import CSVParser
from app.infrastructure.parsers.docx_parser import DOCXParser
from app.infrastructure.parsers.html_parser import HTMLParser
from app.infrastructure.parsers.json_parser import JSONParser
from app.infrastructure.parsers.markdown_parser import MarkdownParser
from app.infrastructure.parsers.pdf_parser import PDFParser
from app.infrastructure.parsers.txt_parser import TXTParser
from app.infrastructure.parsers.xlsx_parser import XLSXParser


class ParserRegistry:
    """Registry that resolves the proper DocumentParser without coupling core logic."""

    def __init__(
        self,
        parsers: list[DocumentParser] | None = None,
        binary_processors: list[BinaryMediaProcessor] | None = None,
    ) -> None:
        self._parsers: list[DocumentParser] = list(parsers or [])
        self._binary_processors: list[BinaryMediaProcessor] = list(
            binary_processors or [UnconfiguredBinaryMediaProcessor()]
        )

    def register(self, parser: DocumentParser) -> None:
        """Register an additional DocumentParser adapter at runtime."""
        self._parsers.insert(0, parser)

    def register_binary_processor(self, processor: BinaryMediaProcessor) -> None:
        """Register an OCR or multimodal BinaryMediaProcessor adapter."""
        self._binary_processors.insert(0, processor)

    @property
    def supported_extensions(self) -> frozenset[str]:
        exts: set[str] = set()
        for parser in self._parsers:
            exts.update(parser.supported_extensions)
        return frozenset(exts)

    def resolve(
        self, filename: str, content_type: str | None = None
    ) -> DocumentParser | None:
        for parser in self._parsers:
            if parser.can_parse(filename, content_type):
                return parser
        return None

    def parse(
        self,
        file_path: Path,
        original_filename: str,
        *,
        content_type: str | None = None,
    ) -> ParsedDocument:
        parser = self.resolve(original_filename, content_type)
        if parser is not None:
            return parser.parse(file_path, original_filename)

        for processor in self._binary_processors:
            if processor.can_process(original_filename, content_type):
                return processor.process(file_path, original_filename)

        raise UnsupportedFileTypeError(
            f"No parser registered for file '{original_filename}'.",
            details={"supported_extensions": sorted(self.supported_extensions)},
        )


def build_default_parser_registry() -> ParserRegistry:
    """Create a ParserRegistry preloaded with the 8 initial format adapters."""
    return ParserRegistry(
        parsers=[
            PDFParser(),
            TXTParser(),
            MarkdownParser(),
            DOCXParser(),
            CSVParser(),
            JSONParser(),
            HTMLParser(),
            XLSXParser(),
        ]
    )
