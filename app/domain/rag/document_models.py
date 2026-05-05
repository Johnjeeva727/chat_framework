from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ParsedBlock:
    text: str
    block_type: str
    page_number: Optional[int] = None
    section_title: Optional[str] = None
    sheet_name: Optional[str] = None
    row_start: Optional[int] = None
    row_end: Optional[int] = None
    extra_metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ParsedDocument:
    text: str
    blocks: List[ParsedBlock]
    parser_name: str
    parse_strategy: str