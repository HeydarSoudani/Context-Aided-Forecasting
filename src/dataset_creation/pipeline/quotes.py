"""Is a quote in the text it is said to come from? Every LLM step that reads a passage must quote it, and
code checks the quote here, the same way in every stage."""

import re
import unicodedata

_SIGNS = str.maketrans("‘’“”‐‑‒–—−", "''\"\"------")


def plain(text: str) -> str:
    """The text without what does not matter in a comparison: case, spaces, invisible characters, the kind
    of quotation marks and dashes, and full stops and quotation marks at the ends."""
    text = unicodedata.normalize("NFKC", text or "").translate(_SIGNS)
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")   # zero-width characters of web pages
    return re.sub(r"\s+", " ", text).strip(" .…\"'").lower()


def quoted(quote: str | None, text: str) -> bool:
    """Is the quote in the text (compared as ``plain``)?"""
    q = plain(quote or "")
    return bool(q) and q in plain(text)
