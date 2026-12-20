"""Helpers shared by the dataset loaders."""

import hashlib
import html
import json
import re
from datetime import date
from pathlib import Path


def day(value) -> str | None:
    """The date part (YYYY-MM-DD) of a timestamp, or None when it is missing or not a date.

    Placeholders such as ``9999-12-31`` (WorldReasoner's "no date") and impossible calendar
    dates count as missing: years outside 1900..2100 are never real publication dates here.
    """
    s = "" if value is None else str(value).strip()[:10]
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return None
    try:
        parsed = date.fromisoformat(s)
    except ValueError:
        return None
    return s if 1900 <= parsed.year <= 2100 else None


def short_hash(text: str, n: int = 12) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:n]


def strip_html(text: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", text or ""))).strip()


def yes_no(value) -> str:
    """Booleans as the answer strings "Yes" / "No"; anything else as a string."""
    if isinstance(value, bool):
        return "Yes" if value else "No"
    return "" if value is None else str(value).strip()


def decode_json(value):
    """A value some releases give JSON-encoded in a string (options, ground truth); else as it is."""
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except ValueError:
        return value


def require(path: Path, hint: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: {hint}")
    return path
