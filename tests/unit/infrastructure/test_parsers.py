from __future__ import annotations

import io

import pandas as pd

from app.infrastructure.cache.request_cache_policy import RequestCachePolicy
from app.infrastructure.parsers.html_parser import HTMLParser
from app.infrastructure.parsers.json_parser import JSONParser
from app.infrastructure.parsers.parser_factory import CONTENT_TYPE_MAP, ParserFactory
from app.infrastructure.parsers.xlsx_parser import XLSXParser
from app.infrastructure.parsers.csv_parser import CSVParser


def test_xlsx_parser_groups_table_and_preserves_ranges():
    frame = pd.DataFrame(
        [
            {"Tenure Band": "0-6 months", "Leave Days": 5, "Allowance": 2000},
            {"Tenure Band": "6-12 months", "Leave Days": 8, "Allowance": 3000},
            {"Tenure Band": "12-24 months", "Leave Days": 12, "Allowance": 4000},
            {"Tenure Band": "24-36 months", "Leave Days": 15, "Allowance": 5000},
            {"Tenure Band": ">36 months", "Leave Days": 18, "Allowance": 6000},
        ]
    )
    buffer = io.BytesIO()
    frame.to_excel(buffer, index=False)
    parser = XLSXParser()

    parsed = parser.parse(buffer.getvalue(), {"content_type": "xlsx"})

    assert len(parsed.blocks) == 1
    text = parsed.blocks[0].text
    assert "Row 4: Tenure Band: 24-36 months" in text
    assert "Row 5: Tenure Band: >36 months" in text
    assert "range_label: 24 to 36 months" in text


def test_csv_parser_groups_rows_and_adds_range_labels():
    content = (
        "Tenure Band,Leave Days,Allowance\n"
        "0-6 months,5,2000\n"
        "6-12 months,8,3000\n"
        "24-36 months,15,5000\n"
        ">36 months,18,6000\n"
    ).encode("utf-8")
    parser = CSVParser()

    parsed = parser.parse(content, {"content_type": "csv"})

    assert len(parsed.blocks) == 1
    text = parsed.blocks[0].text
    assert "Row 3: Tenure Band: 24-36 months" in text
    assert "range_label: 24 to 36 months" in text
    assert "greater than 36 months" in text


def test_html_parser_strips_tags_and_preserves_headings():
    content = (
        "<html><body><h1>Leave Policy</h1>"
        "<p>Employees are eligible for annual leave.</p>"
        "<ul><li>Carry-forward allowed</li></ul>"
        "</body></html>"
    ).encode("utf-8")
    parser = HTMLParser()

    parsed = parser.parse(content, {"content_type": "html"})

    assert parsed.blocks
    assert all("<" not in block.text for block in parsed.blocks)
    assert any(block.section_title == "Leave Policy" for block in parsed.blocks)


def test_json_parser_extracts_key_values():
    content = b'{"policy_type":"leave","country":"india","rules":{"carry_forward":true}}'
    parser = JSONParser()

    parsed = parser.parse(content, {"content_type": "json"})

    assert parsed.blocks
    text = parsed.blocks[0].text
    assert "policy_type: leave" in text
    assert "country: india" in text
    assert "rules:" in text


def test_cache_bypass_for_history_reference_queries():
    policy = RequestCachePolicy(default_ttl_seconds=900, tool_ttl_seconds=300, rag_ttl_seconds=900)

    first = policy.classify(message="what did I ask you before?", user_id="u1", org_id="o1")
    second = policy.classify(message="summarize our conversation", user_id="u1", org_id="o1")

    assert first.cache_class == "non-cacheable"
    assert second.cache_class == "non-cacheable"
    assert first.bypass_reason == "history_reference_bypass"
    assert second.bypass_reason == "history_reference_bypass"


def test_parser_factory_routes_all_supported_content_types():
    expected = {
        "pdf",
        "docx",
        "doc",
        "ppt",
        "pptx",
        "xlsx",
        "xls",
        "ods",
        "csv",
        "tsv",
        "txt",
        "md",
        "markdown",
        "log",
        "html",
        "htm",
        "json",
        "jsonl",
        "rtf",
        "odt",
        "eml",
        "xml",
    }
    assert expected.issubset(set(CONTENT_TYPE_MAP.keys()))

    factory = ParserFactory()
    parsed = factory.parse(b"hello world", {"content_type": "txt"})
    assert parsed.parser_name == "TextParser"


def test_rtf_parser_has_plain_text_fallback():
    factory = ParserFactory()
    parsed = factory.parse(b"{\\rtf1\\ansi This is rtf}", {"content_type": "rtf"})
    assert parsed.parser_name == "RTFParser"
    assert "This is rtf" in (parsed.text or "")


def test_parser_factory_normalizes_mime_for_tsv_parsing():
    factory = ParserFactory()
    content = b"col1\tcol2\nA\tB\n"

    parsed = factory.parse(
        content,
        {
            "content_type": "text/tab-separated-values; charset=utf-8",
            "file_name": "sample.tsv",
        },
    )

    assert parsed.parser_name == "CSVParser"
    assert parsed.blocks
    assert "col1: A" in parsed.blocks[0].text
