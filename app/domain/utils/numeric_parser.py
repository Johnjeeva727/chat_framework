from __future__ import annotations

import re
from dataclasses import dataclass


_CURRENCY_RE = re.compile(r"[\u20b9$€£]")
_NUMBER_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")
_RANGE_RE = re.compile(
    r"(?P<start>-?\d+(?:,\d{3})*(?:\.\d+)?)\s*[-\u2013\u2014]\s*(?P<end>-?\d+(?:,\d{3})*(?:\.\d+)?)"
)

# Indian number system multipliers
_LAKH_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*lakh", re.IGNORECASE)
_CRORE_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*crore", re.IGNORECASE)
_THOUSAND_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*(?:thousand|k)\b", re.IGNORECASE)


@dataclass
class NumericParseResult:
    value: float | None
    normalized_text: str
    is_range: bool = False
    range_start: float | None = None
    range_end: float | None = None


def parse_numeric_value(value: str | None) -> NumericParseResult:
    text = (value or "").strip()
    if not text:
        return NumericParseResult(value=None, normalized_text="")

    normalized = _CURRENCY_RE.sub("", text)
    normalized = re.sub(r"\s+", " ", normalized).strip()

    # ── Indian number system: lakh and crore ─────────────────────────────────
    crore_match = _CRORE_RE.search(normalized)
    if crore_match:
        val = _safe_float(crore_match.group(1))
        if val is not None:
            return NumericParseResult(value=val * 10_000_000, normalized_text=normalized)

    lakh_match = _LAKH_RE.search(normalized)
    if lakh_match:
        val = _safe_float(lakh_match.group(1))
        if val is not None:
            return NumericParseResult(value=val * 100_000, normalized_text=normalized)

    thousand_match = _THOUSAND_RE.search(normalized)
    if thousand_match:
        val = _safe_float(thousand_match.group(1))
        if val is not None:
            return NumericParseResult(value=val * 1_000, normalized_text=normalized)
    # ─────────────────────────────────────────────────────────────────────────

    normalized_no_commas = normalized.replace(",", "")

    range_match = _RANGE_RE.search(normalized_no_commas)
    if range_match:
        start = _safe_float(range_match.group("start"))
        end = _safe_float(range_match.group("end"))
        midpoint = None if start is None or end is None else (start + end) / 2
        return NumericParseResult(
            value=midpoint,
            normalized_text=normalized,
            is_range=True,
            range_start=start,
            range_end=end,
        )

    number_match = _NUMBER_RE.search(normalized_no_commas)
    if not number_match:
        return NumericParseResult(value=None, normalized_text=normalized)

    return NumericParseResult(
        value=_safe_float(number_match.group(0)),
        normalized_text=normalized,
    )


def _safe_float(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        return float(str(value).replace(",", ""))
    except ValueError:
        return None