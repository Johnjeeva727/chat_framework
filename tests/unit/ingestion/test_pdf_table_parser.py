from __future__ import annotations

from types import SimpleNamespace

import app.infrastructure.parsers.pdf_parser as pdf_parser_module
from app.infrastructure.parsers.pdf_parser import PDFParser


class _FakePdfReader:
    def __init__(self, *_args, **_kwargs):
        self.pages = [SimpleNamespace(extract_text=lambda: "Policy Table\nCountry allowances listed below.")]


class _FakePlumberPage:
    def extract_tables(self):
        return [
            [
                ["Country", "Amount"],
                ["Poland", "₹2,000"],
                ["Germany", "$3,500"],
            ]
        ]


class _FakePlumberPdf:
    def __init__(self):
        self.pages = [_FakePlumberPage()]

    def close(self):
        return None


def test_pdf_parser_emits_page_and_table_blocks(monkeypatch):
    monkeypatch.setattr(pdf_parser_module, "PdfReader", _FakePdfReader)
    monkeypatch.setattr(pdf_parser_module.pdfplumber, "open", lambda *_args, **_kwargs: _FakePlumberPdf())

    parsed = PDFParser().parse(b"%PDF-1.4 fake", {"file_name": "onsite-policy.pdf"})

    assert parsed.parse_strategy == "page_aware_with_tables"
    assert len(parsed.blocks) == 2

    page_block = parsed.blocks[0]
    table_block = parsed.blocks[1]

    assert page_block.block_type == "pdf_page"
    assert page_block.extra_metadata["content_block_type"] == "pdf_page"

    assert table_block.block_type == "table"
    assert "Row 1: Country: Poland; Amount: ₹2,000" in table_block.text
    assert table_block.extra_metadata["content_block_type"] == "table"
    assert table_block.extra_metadata["source_document"] == "onsite-policy.pdf"
    assert table_block.extra_metadata["row_count"] == 2
    assert table_block.extra_metadata["columns"] == ["Country", "Amount"]
