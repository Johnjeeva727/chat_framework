from __future__ import annotations

import re
from typing import Iterable, List


_RANGE_PATTERN = re.compile(
    r"^\s*(?P<start>\d+)\s*[-\u2013\u2014]\s*(?P<end>\d+)\s*(?P<unit>months?|yrs?|years?)?\s*$",
    re.IGNORECASE,
)
_GT_PATTERN = re.compile(
    r"^\s*>\s*(?P<value>\d+)\s*(?P<unit>months?|yrs?|years?)?\s*$",
    re.IGNORECASE,
)
_LT_PATTERN = re.compile(
    r"^\s*<\s*(?P<value>\d+)\s*(?P<unit>months?|yrs?|years?)?\s*$",
    re.IGNORECASE,
)

# Excel serial date epoch
_EXCEL_EPOCH_DAYS = 25569  # days between 1900-01-01 and 1970-01-01
_SECONDS_PER_DAY = 86400

# Month abbreviations for DD-Mon-YYYY formatting
_MONTH_ABBR = [
    "", "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
]


def _format_date(dt) -> str:
    """Format a datetime-like object as DD-Mon-YYYY."""
    try:
        return f"{dt.day:02d}-{_MONTH_ABBR[dt.month]}-{dt.year}"
    except Exception:
        return str(dt).strip()


def _try_excel_serial(value: float) -> str | None:
    """
    Try to convert an Excel serial date float to DD-Mon-YYYY.
    Excel serials for year 2000+ are roughly 36526-99999.
    """
    try:
        import datetime
        if 30000 < value < 80000:  # reasonable range for dates 1982-2119
            epoch = datetime.datetime(1899, 12, 30)
            dt = epoch + datetime.timedelta(days=value)
            return _format_date(dt)
    except Exception:
        pass
    return None


def normalize_cell(value: object) -> str:
    if value is None:
        return ""

    # Handle Python datetime / date objects directly
    try:
        import datetime as dt_module
        if isinstance(value, (dt_module.datetime, dt_module.date)):
            return _format_date(value)
    except Exception:
        pass

    # Handle pandas Timestamp
    try:
        import pandas as pd
        if isinstance(value, pd.Timestamp):
            if pd.isna(value):
                return ""
            return _format_date(value)
    except Exception:
        pass

    # Handle float that might be an Excel serial date
    try:
        if isinstance(value, float) and not (value != value):  # not NaN
            serial_attempt = _try_excel_serial(value)
            if serial_attempt:
                return serial_attempt
    except Exception:
        pass

    return str(value).strip()


def is_row_empty(cells: Iterable[str]) -> bool:
    return all((cell or "").strip() == "" for cell in cells)


def infer_range_label(cell_value: str, header: str = "") -> str | None:
    text = (cell_value or "").strip()
    if not text:
        return None

    range_match = _RANGE_PATTERN.match(text)
    if range_match:
        unit = _normalize_unit(range_match.group("unit"), header)
        return f"{range_match.group('start')} to {range_match.group('end')} {unit}"

    gt_match = _GT_PATTERN.match(text)
    if gt_match:
        unit = _normalize_unit(gt_match.group("unit"), header)
        return f"greater than {gt_match.group('value')} {unit}"

    lt_match = _LT_PATTERN.match(text)
    if lt_match:
        unit = _normalize_unit(lt_match.group("unit"), header)
        return f"less than {lt_match.group('value')} {unit}"

    return None


def forward_fill(values: List[str]) -> List[str]:
    output: List[str] = []
    previous = ""
    for value in values:
        cleaned = (value or "").strip()
        if cleaned:
            previous = cleaned
            output.append(cleaned)
            continue
        output.append(previous)
    return output


def _normalize_unit(unit: str | None, header: str) -> str:
    if unit:
        lowered = unit.lower()
        if lowered in {"yr", "yrs", "year", "years"}:
            return "years"
        return "months"

    header_text = (header or "").lower()
    if any(token in header_text for token in ("year", "yr", "tenure", "experience")):
        return "years"
    return "months"