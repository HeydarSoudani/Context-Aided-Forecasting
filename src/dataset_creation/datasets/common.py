"""Helpers shared by the dataset loaders."""

import hashlib
import html
import re
from pathlib import Path


def day(value) -> str | None:
    """The date part (YYYY-MM-DD) of a timestamp, or None when it is missing or not a date."""
    s = "" if value is None else str(value).strip()
    return s[:10] if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s[:10]) else None


def short_hash(text: str, n: int = 12) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:n]


def strip_html(text: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", text or ""))).strip()


def yes_no(value) -> str:
    """Booleans as the answer strings "Yes" / "No"; anything else as a string."""
    if isinstance(value, bool):
        return "Yes" if value else "No"
    return "" if value is None else str(value).strip()


def require(path: Path, hint: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: {hint}")
    return path
