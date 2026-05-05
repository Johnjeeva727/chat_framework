from __future__ import annotations

import logging
import os
import re
import subprocess
import tempfile
from typing import Any, Dict

from app.domain.rag.document_models import ParsedBlock, ParsedDocument
from app.infrastructure.parsers.base import BaseParser

logger = logging.getLogger(__name__)


class RTFParser(BaseParser):
    """Parse RTF content to plain text using striprtf with pandoc fallback."""

    def parse(self, content: bytes, metadata: Dict[str, Any]) -> ParsedDocument:
        try:
            text = self._parse_with_striprtf(content)
            if not text:
                text = self._parse_with_pandoc(content)
            if not text:
                text = self._parse_with_basic_strip(content)
            text = (text or "").strip()
            return ParsedDocument(
                text=text,
                blocks=[ParsedBlock(text=text, block_type="rtf_text")] if text else [],
                parser_name="RTFParser",
                parse_strategy="plain_text",
            )
        except Exception as exc:
            logger.exception("[RTFParser] Failed parsing RTF")
            return ParsedDocument(
                text=f"Parser error in RTFParser: {exc}",
                blocks=[],
                parser_name="RTFParser",
                parse_strategy="error",
            )

    def _parse_with_striprtf(self, content: bytes) -> str:
        try:
            from striprtf.striprtf import rtf_to_text  # type: ignore
        except Exception:
            return ""
        return rtf_to_text(content.decode("utf-8", errors="ignore"))

    def _parse_with_pandoc(self, content: bytes) -> str:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".rtf") as source:
            source.write(content)
            source_path = source.name
        with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as target:
            target_path = target.name
        try:
            subprocess.run(
                ["pandoc", source_path, "-t", "plain", "-o", target_path],
                check=True,
                capture_output=True,
                text=True,
            )
            with open(target_path, "r", encoding="utf-8", errors="ignore") as handle:
                return handle.read()
        except Exception:
            return ""
        finally:
            for path in (source_path, target_path):
                try:
                    os.remove(path)
                except OSError:
                    pass

    def _parse_with_basic_strip(self, content: bytes) -> str:
        raw = content.decode("utf-8", errors="ignore")
        # Remove RTF control words and groups for best-effort plain text fallback.
        no_controls = re.sub(r"\\[a-zA-Z]+-?\d* ?", " ", raw)
        no_braces = no_controls.replace("{", " ").replace("}", " ")
        cleaned = re.sub(r"\s+", " ", no_braces).strip()
        return cleaned
