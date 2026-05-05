from __future__ import annotations

import logging
from typing import Any, Dict

from app.domain.rag.document_models import ParsedDocument
from app.infrastructure.parsers.csv_parser import CSVParser
from app.infrastructure.parsers.docx_parser import DOCXParser
from app.infrastructure.parsers.eml_parser import EMLParser
from app.infrastructure.parsers.html_parser import HTMLParser
from app.infrastructure.parsers.json_parser import JSONParser
from app.infrastructure.parsers.odt_parser import ODTParser
from app.infrastructure.parsers.pdf_parser import PDFParser
from app.infrastructure.parsers.ppt_parser import PPTParser
from app.infrastructure.parsers.rtf_parser import RTFParser
from app.infrastructure.parsers.text_parser import TextParser
from app.infrastructure.parsers.xml_parser import XMLParser
from app.infrastructure.parsers.xlsx_parser import XLSXParser

logger = logging.getLogger(__name__)

CONTENT_TYPE_MAP = {
    "pdf": PDFParser,
    "docx": DOCXParser,
    "doc": DOCXParser,
    "ppt": PPTParser,
    "pptx": PPTParser,
    "xlsx": XLSXParser,
    "xls": XLSXParser,
    "ods": XLSXParser,
    "csv": CSVParser,
    "tsv": CSVParser,
    "txt": TextParser,
    "md": TextParser,
    "markdown": TextParser,
    "log": TextParser,
    "html": HTMLParser,
    "htm": HTMLParser,
    "json": JSONParser,
    "jsonl": JSONParser,
    "rtf": RTFParser,
    "odt": ODTParser,
    "eml": EMLParser,
    "xml": XMLParser,
}

MIME_TO_CONTENT_TYPE = {
    "application/pdf": "pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
    "application/msword": "doc",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": "pptx",
    "application/vnd.ms-powerpoint": "ppt",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": "xlsx",
    "application/vnd.ms-excel": "xls",
    "text/csv": "csv",
    "text/tab-separated-values": "tsv",
    "text/plain": "txt",
    "text/markdown": "md",
    "text/html": "html",
    "application/json": "json",
    "application/x-ndjson": "jsonl",
    "application/rtf": "rtf",
    "text/rtf": "rtf",
    "application/vnd.oasis.opendocument.text": "odt",
    "message/rfc822": "eml",
    "application/xml": "xml",
    "text/xml": "xml",
}


class ParserFactory:
    """
    Factory to return appropriate parser based on file type

    Supported:
    - PDF
    - DOCX
    - PPT/PPTX
    - XLSX/XLS/ODS
    - CSV/TSV
    - TXT/MD/LOG
    - HTML/HTM
    - JSON/JSONL
    - RTF/ODT/EML/XML
    - Fallback Text Parser

    Extensible:
    - Add new parsers easily
    """

    def __init__(self) -> None:
        self._pdf = PDFParser()
        self._docx = DOCXParser()
        self._ppt = PPTParser()
        self._xlsx = XLSXParser()
        self._csv = CSVParser()
        self._html = HTMLParser()
        self._json = JSONParser()
        self._rtf = RTFParser()
        self._odt = ODTParser()
        self._eml = EMLParser()
        self._xml = XMLParser()
        self._text = TextParser()
        self._parsers = {
            PDFParser: self._pdf,
            DOCXParser: self._docx,
            PPTParser: self._ppt,
            XLSXParser: self._xlsx,
            CSVParser: self._csv,
            HTMLParser: self._html,
            JSONParser: self._json,
            RTFParser: self._rtf,
            ODTParser: self._odt,
            EMLParser: self._eml,
            XMLParser: self._xml,
            TextParser: self._text,
        }

    # =========================================================
    # PUBLIC API
    # =========================================================

    def parse(self, content: bytes, metadata: Dict[str, Any]) -> ParsedDocument:
        """
        High-level parse method used by RAG pipeline

        Args:
            content (bytes)
            metadata (dict) → must contain 'content_type'

        Returns:
            ParsedDocument
        """

        content_type = self._normalize_content_type(metadata)

        if not content_type:
            logger.warning("[ParserFactory] Missing content_type. Falling back to TextParser.")
            content_type = "txt"

        try:
            parser_class = CONTENT_TYPE_MAP.get(content_type, TextParser)
            parser = self._parsers.get(parser_class, self._text)
            logger.debug("[ParserFactory] Using parser: %s for content_type=%s", parser.__class__.__name__, content_type)
            normalized_metadata = dict(metadata or {})
            normalized_metadata["content_type"] = content_type
            return parser.parse(content, normalized_metadata)
        except Exception as e:
            logger.error(
                f"[ParserFactory] Failed parsing {metadata.get('source')}: {str(e)}"
            )
            return ParsedDocument(
                text=f"ParserFactory error for {content_type}: {e}",
                blocks=[],
                parser_name="ParserFactory",
                parse_strategy="error",
            )

    def _normalize_content_type(self, metadata: Dict[str, Any]) -> str:
        raw = str(metadata.get("content_type") or "").strip().lower()
        if ";" in raw:
            raw = raw.split(";", 1)[0].strip()
        if raw in CONTENT_TYPE_MAP:
            return raw
        if raw in MIME_TO_CONTENT_TYPE:
            return MIME_TO_CONTENT_TYPE[raw]
        if "/" in raw and raw in MIME_TO_CONTENT_TYPE:
            return MIME_TO_CONTENT_TYPE[raw]

        filename = str(metadata.get("file_name") or metadata.get("source") or "").strip()
        if "." in filename:
            ext = filename.rsplit(".", 1)[-1].lower()
            if ext in CONTENT_TYPE_MAP:
                return ext
        return raw
