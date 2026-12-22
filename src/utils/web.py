"""Requests to the outside: a throttle, GET with retries, the forms of a page's URL, and a check of
which services this machine reaches. (The Wayback captures of a page: stages/source/recovery/wayback.py.)
"""

import re
import threading
import time
from dataclasses import dataclass

USER_AGENT = "Mozilla/5.0 (compatible; dataset-rehydration; research use)"
BROWSER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"


class Throttle:
    """At most one request per ``interval`` seconds across threads (the Wayback Machine asks for this)."""

    def __init__(self, interval: float):
        self.interval, self.lock, self.next = interval, threading.Lock(), 0.0

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            delay = max(0.0, self.next - now)
            self.next = max(now, self.next) + self.interval
        if delay:
            time.sleep(delay)


def fetch(session, url: str, throttle: Throttle | None, timeout: int = 40, tries: int = 4, **kw):
    """(response or None, status): ``ok``; ``gone`` (403/404/410/451: final); ``error`` (timeouts,
    rate limits, server errors after every try: worth trying again later)."""
    import requests

    for attempt in range(tries):
        if throttle:
            throttle.wait()
        try:
            r = session.get(url, timeout=timeout, **kw)
        except requests.RequestException:
            r = None
        if r is not None and r.status_code == 200:
            return r, "ok"
        if r is not None and r.status_code in (403, 404, 410, 451):
            return None, "gone"
        if attempt + 1 < tries:
            time.sleep(min(120, 5 * 2 ** attempt))
    return None, "error"


_ARCHIVED = re.compile(r"^https?://web\.archive\.org/web/(\d{14})(?:id_)?/(.+)$")


def original_url(url: str) -> tuple[str, str | None]:
    """Some release URLs are already Wayback URLs: (the page's own URL, that capture's timestamp)."""
    m = _ARCHIVED.match(url)
    return (m.group(2), m.group(1)) if m else (url, None)


def url_variants(url: str, extended: bool = False) -> list[str]:
    """The URL, then without its query string: tracking parameters hide a page from the Wayback index.

    ``extended`` adds the forms a page is often archived under: the other trailing slash, the
    AMP page (``/amp``) and the mobile host (``m.``). Scheme and ``www.`` need no variant:
    the Wayback index ignores them.
    """
    bare = url.split("#", 1)[0].split("?", 1)[0]
    out = [url] if bare == url else [url, bare]
    if extended:
        from urllib.parse import urlsplit, urlunsplit

        p = urlsplit(bare)
        path = p.path.rstrip("/")
        host = p.netloc.removeprefix("www.")
        for variant in (urlunsplit((p.scheme, p.netloc, path if p.path.endswith("/") else path + "/", "", "")),
                        urlunsplit((p.scheme, p.netloc, path + "/amp", "", "")) if path and not path.endswith("/amp") else None,
                        urlunsplit((p.scheme, "m." + host, p.path, "", "")) if host and not host.startswith("m.") else None):
            if variant and variant not in out:
                out.append(variant)
    return out


def reachable(url: str, timeout: int = 15) -> bool:
    import requests

    try:
        return requests.head(url, timeout=timeout).status_code < 500
    except requests.RequestException:
        return False


@dataclass(frozen=True)
class Online:
    """Which services this machine reaches (Snellius compute nodes reach none). Checked one by
    one: the Wayback Machine is often down while the rest of the internet is not."""

    hub: bool        # huggingface.co: the releases, forecast-news, the language model
    wayback: bool    # web.archive.org: the captures step complete fetches

    @property
    def any(self) -> bool:
        return self.hub or self.wayback

    def __str__(self) -> str:
        if self.hub and self.wayback:
            return ""
        if not self.any:
            return "(no internet here)"
        return "(the Wayback Machine does not answer)" if self.hub else "(huggingface.co does not answer)"


def online() -> Online:
    return Online(hub=reachable("https://huggingface.co/"), wayback=reachable("https://web.archive.org/"))
