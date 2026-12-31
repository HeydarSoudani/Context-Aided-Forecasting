"""When two documents are the same: ``url_key``, else ``text_key``. Two documents with the same key are one. (Of two with the same
title the texts are compared: dataset_creation/shared/text.py.)
"""

import hashlib
import re
from urllib.parse import parse_qsl, urlencode, urlsplit

_TRACKING = re.compile(r"^(utm_.*|fbclid|gclid|ref|cmpid|ncid|ocid|mc_cid|mc_eid)$", re.I)


def url_key(url: str) -> str | None:
    """Scheme, ``www.``, fragment, trailing slash and tracking parameters do not count."""
    try:
        parts = urlsplit((url or "").strip())
    except ValueError:
        return None
    host = parts.netloc.lower().removeprefix("www.")
    if not host:
        return None
    query = urlencode(sorted((k, v) for k, v in parse_qsl(parts.query) if not _TRACKING.match(k)))
    return f"{host}{parts.path.rstrip('/')}" + (f"?{query}" if query else "")


def text_key(text: str, min_words: int = 50) -> str | None:
    words = re.findall(r"\w+", (text or "").lower())
    return hashlib.sha1(" ".join(words).encode()).hexdigest() if len(words) >= min_words else None
