"""Small normalisers shared by the loaders, the outside records and the stages: a date, a value some
sources give JSON-encoded, a name; and a day so many days later."""

import json
import re
import unicodedata
from datetime import date, timedelta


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


def shift(day: str, days: int) -> str:
    """The day so many days later (earlier when negative)."""
    return (date.fromisoformat(day) + timedelta(days=days)).isoformat()


def decode_json(value):
    """A value some releases give JSON-encoded in a string (options, ground truth); else as it is."""
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except ValueError:
        return value


def name_key(text: str) -> str:
    """A name without accents, case and punctuation: two spellings of one name have the same key."""
    s = unicodedata.normalize("NFKD", text or "")
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()
