"""Unit tests for all 8 document parsers, error handling, and ParserRegistry extensibility."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from docx import Document as DocxDocument
from openpyxl import Workbook

from app.core.exceptions import DocumentParseError, UnsupportedFileTypeError
from app.domain.entities.document import ParsedDocument, ParsedSection
from app.infrastructure.parsers.registry import build_default_parser_registry


def _build_minimal_pdf(pages_text: list[str]) -> bytes:
    """Create a valid multi-page PDF with real text streams using built-in Helvetica font."""
    objects: list[bytes] = []
    # 1: Catalog, 2: Pages, 3: Font
    page_obj_nums: list[int] = []
    content_obj_nums: list[int] = []
    next_id = 4
    for _ in pages_text:
        page_obj_nums.append(next_id)
        content_obj_nums.append(next_id + 1)
        next_id += 2

    kids_str = " ".join(f"{num} 0 R" for num in page_obj_nums)
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    pages_obj = (
        f"2 0 obj\n<< /Type /Pages /Kids [{kids_str}] /Count {len(pages_text)} >>\nendobj\n"
    ).encode()
    objects.append(pages_obj)
    objects.append(
        b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
    )

    for p_num, c_num, text in zip(page_obj_nums, content_obj_nums, pages_text, strict=True):
        safe_text = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({safe_text}) Tj ET".encode("latin-1")
        objects.append(
            (
                f"{p_num} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> /Contents {c_num} 0 R >>\nendobj\n"
            ).encode()
        )
        objects.append(
            f"{c_num} 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode()
            + stream
            + b"\nendstream\nendobj\n"
        )

    header = b"%PDF-1.4\n"
    offsets: list[int] = []
    body = bytearray(header)
    for obj in objects:
        offsets.append(len(body))
        body.extend(obj)

    xref_pos = len(body)
    xref_lines = [f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()]
    for offset in offsets:
        xref_lines.append(f"{offset:010d} 00000 n \n".encode())
    trailer = (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n"
    ).encode()
    return bytes(body) + b"".join(xref_lines) + trailer


def test_pdf_parser_extracts_pages_and_metadata(tmp_path: Path) -> None:
    pdf_file = tmp_path / "contrato.pdf"
    pdf_file.write_bytes(
        _build_minimal_pdf(
            [
                "Clausula primeira: pagamento em 30 dias.",
                "Clausula segunda: garantia de 12 meses.",
            ]
        )
    )
    registry = build_default_parser_registry()
    parsed = registry.parse(pdf_file, "contrato.pdf")

    assert parsed.file_type == ".pdf"
    assert len(parsed.sections) == 2
    assert parsed.sections[0].page == 1
    assert "30 dias" in parsed.sections[0].content
    assert parsed.sections[1].page == 2
    assert "12 meses" in parsed.sections[1].content
    assert parsed.metadata["page_count"] == 2


def test_txt_parser_supports_utf8_and_latin1(tmp_path: Path) -> None:
    registry = build_default_parser_registry()

    utf8_file = tmp_path / "notas.txt"
    utf8_file.write_text("Linha 1: configuração.\nLinha 2: arquitetura.", encoding="utf-8")
    parsed_utf8 = registry.parse(utf8_file, "notas.txt")
    assert parsed_utf8.file_type == ".txt"
    assert "configuração" in parsed_utf8.full_text
    assert parsed_utf8.metadata["line_count"] == 2

    latin1_file = tmp_path / "legado.txt"
    latin1_file.write_bytes("Relatório financeiro de março.".encode("latin-1"))
    parsed_latin = registry.parse(latin1_file, "legado.txt")
    assert "financeiro" in parsed_latin.full_text


def test_markdown_parser_preserves_headings(tmp_path: Path) -> None:
    md_file = tmp_path / "manual.md"
    md_file.write_text(
        "# Introdução\nBem-vindo à plataforma.\n\n## Instalação\nExecute docker compose up.\n",
        encoding="utf-8",
    )
    registry = build_default_parser_registry()
    parsed = registry.parse(md_file, "manual.md")

    assert parsed.file_type == ".md"
    assert len(parsed.sections) == 2
    assert parsed.sections[0].location == "heading:Introdução"
    assert parsed.sections[1].location == "heading:Instalação"
    assert parsed.metadata["headings"] == ["Introdução", "Instalação"]


def test_docx_parser_extracts_paragraphs_and_tables(tmp_path: Path) -> None:
    docx_file = tmp_path / "spec.docx"
    doc = DocxDocument()
    doc.add_paragraph("Especificação técnica do sistema RAG.")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Módulo"
    table.cell(0, 1).text = "Responsabilidade"
    table.cell(1, 0).text = "Ingestion"
    table.cell(1, 1).text = "Parsers e Chunking"
    doc.save(str(docx_file))

    registry = build_default_parser_registry()
    parsed = registry.parse(docx_file, "spec.docx")

    assert parsed.file_type == ".docx"
    assert len(parsed.sections) == 2
    assert "Especificação técnica" in parsed.sections[0].content
    assert parsed.sections[1].location == "table:1"
    assert "Ingestion | Parsers e Chunking" in parsed.sections[1].content


def test_csv_parser_extracts_headers_and_rows(tmp_path: Path) -> None:
    csv_file = tmp_path / "clientes.csv"
    csv_file.write_text("nome,plano,valor\nAcme,Enterprise,1500\nBeta,Pro,500\n", encoding="utf-8")

    registry = build_default_parser_registry()
    parsed = registry.parse(csv_file, "clientes.csv")

    assert parsed.file_type == ".csv"
    assert parsed.metadata["columns"] == ["nome", "plano", "valor"]
    assert parsed.metadata["row_count"] == 2
    assert "nome: Acme | plano: Enterprise | valor: 1500" in parsed.full_text


def test_json_parser_flattens_nested_structure(tmp_path: Path) -> None:
    json_file = tmp_path / "config.json"
    json_file.write_text(
        json.dumps({"sla": {"response_hours": 4, "support": "24x7"}, "regions": ["us", "br"]}),
        encoding="utf-8",
    )
    registry = build_default_parser_registry()
    parsed = registry.parse(json_file, "config.json")

    assert parsed.file_type == ".json"
    assert len(parsed.sections) == 2
    assert parsed.sections[0].location == "path:sla"
    assert "sla.response_hours: 4" in parsed.full_text
    assert "regions[1]: br" in parsed.full_text


def test_html_parser_strips_scripts_and_styles(tmp_path: Path) -> None:
    html_file = tmp_path / "pagina.html"
    html_file.write_text(
        "<html><head><title>Política</title><style>body{color:red}</style></head>"
        "<body><h1>Termos</h1><script>alert('xss')</script><p>Prazo de 15 dias.</p></body></html>",
        encoding="utf-8",
    )
    registry = build_default_parser_registry()
    parsed = registry.parse(html_file, "pagina.html")

    assert parsed.file_type == ".html"
    assert parsed.metadata["title"] == "Política"
    assert "Prazo de 15 dias." in parsed.full_text
    assert "alert" not in parsed.full_text
    assert "color:red" not in parsed.full_text


def test_xlsx_parser_extracts_multiple_sheets(tmp_path: Path) -> None:
    xlsx_file = tmp_path / "financeiro.xlsx"
    wb = Workbook()
    ws1 = wb.active
    assert ws1 is not None
    ws1.title = "Receitas"
    ws1.append(["Mes", "Valor"])
    ws1.append(["Janeiro", 10000])

    ws2 = wb.create_sheet("Custos")
    ws2.append(["Item", "Total"])
    ws2.append(["Cloud", 2500])
    wb.save(str(xlsx_file))
    wb.close()

    registry = build_default_parser_registry()
    parsed = registry.parse(xlsx_file, "financeiro.xlsx")

    assert parsed.file_type == ".xlsx"
    assert len(parsed.sections) == 2
    assert parsed.sections[0].location == "sheet:Receitas"
    assert "Mes: Janeiro | Valor: 10000" in parsed.sections[0].content
    assert parsed.sections[1].location == "sheet:Custos"
    assert "Item: Cloud | Total: 2500" in parsed.sections[1].content


def test_corrupted_and_unsupported_files_raise_domain_errors(tmp_path: Path) -> None:
    registry = build_default_parser_registry()

    bad_pdf = tmp_path / "broken.pdf"
    bad_pdf.write_bytes(b"not a real pdf binary stream")
    with pytest.raises(DocumentParseError):
        registry.parse(bad_pdf, "broken.pdf")

    bad_json = tmp_path / "broken.json"
    bad_json.write_text("{invalid json", encoding="utf-8")
    with pytest.raises(DocumentParseError):
        registry.parse(bad_json, "broken.json")

    image_file = tmp_path / "scan.png"
    image_file.write_bytes(b"\x89PNG\r\n\x1a\n")
    with pytest.raises(UnsupportedFileTypeError, match="OCR"):
        registry.parse(image_file, "scan.png")


def test_custom_parser_can_be_registered_without_modifying_core(tmp_path: Path) -> None:
    class CustomRSTParser:
        supported_extensions = frozenset({".rst"})

        def can_parse(self, filename: str, content_type: str | None = None) -> bool:
            return filename.lower().endswith(".rst")

        def parse(self, file_path: Path, original_filename: str) -> ParsedDocument:
            return ParsedDocument(
                filename=original_filename,
                file_type=".rst",
                sections=[ParsedSection(content=file_path.read_text(encoding="utf-8"))],
            )

    registry = build_default_parser_registry()
    registry.register(CustomRSTParser())

    rst_file = tmp_path / "guide.rst"
    rst_file.write_text("Custom RST content", encoding="utf-8")
    parsed = registry.parse(rst_file, "guide.rst")
    assert parsed.file_type == ".rst"
    assert parsed.full_text == "Custom RST content"
