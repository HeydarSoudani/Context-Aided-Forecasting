"""Fetching pages again: a throttle, GET with retries, the Wayback captures of a page
(``find_captures``: the CDX index, else the availability API), the URL forms a page is archived
under, and a check of which services this machine reaches.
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


def cdx(session, throttle: Throttle, url: str, tries: int = 4) -> tuple[list[str], bool]:
    """(capture timestamps, oldest first; whether the index answered)."""
    r, status = fetch(session, "http://web.archive.org/cdx/search/cdx", throttle, tries=tries,
                      params={"url": url, "output": "json", "fl": "timestamp,digest", "filter": "statuscode:200",
                              "collapse": "digest", "limit": "500"})
    if r is None:
        return [], status == "gone"
    try:
        return [x[0] for x in r.json()[1:]], True
    except ValueError:
        return [], False


def order(rows: list[str], published: str | None, limit: int, spread: bool) -> list[str]:
    """Captures to try: nearest the publication date first, alternating after / before it; with
    ``spread``, half of them nearest and half evenly spread over the rest of the archive's history.
    The latest capture is always added."""
    if not rows:
        return []
    day0 =(published or "").replace("-", "")[:8] or rows[-1][:8]
    after = [t for t in rows if t[:8] >= day0]
    before = [t for t in rows if t[:8] < day0][::-1]
    near = []
    for pair in zip(after, before):
        near.extend(pair)
    near += after[len(before):] + before[len(after):]
    if not spread or len(near) <= limit:
        picked = near[:limit]
    else:
        picked = near[:limit // 2]
        chosen = set(picked)
        rest = [t for t in rows if t not in chosen]
        n = limit - len(picked)
        picked += [rest[round(i * (len(rest) - 1) / max(1, n - 1))] for i in range(n)] if rest else []
    return list(dict.fromkeys([*picked, rows[-1]]))


def available(session, throttle: Throttle, url: str, published: str | None, tries: int = 4) -> tuple[str | None, bool]:
    """(the capture the availability API calls closest to ``published``, or None; whether the lookup failed)."""
    r, fetched = fetch(session, "http://archive.org/wayback/available", throttle, tries=tries,
                       params={"url": url, "timestamp": (published or "").replace("-", "")[:8]})
    try:
        closest = (r.json().get("archived_snapshots") or {}).get("closest") if r is not None else None
    except ValueError:
        return None, True
    if closest and closest.get("available"):
        return closest["timestamp"], False
    return None, fetched == "error"


def find_captures(session, throttle: Throttle, url: str, published: str | None, limit: int, extended: bool = False,
                  pinned: str | None = None, status=None) -> tuple[list[tuple[str, str]], str, bool]:
    """Wayback captures to try, best first, as (timestamp, url); how they were found; and whether
    a lookup failed (the index did not answer), so that "no capture" may not be final.

    In order: the capture the URL itself names (a release URL can be a Wayback URL), the capture
    the release pinned (``pinned``), then the index's captures nearest ``published`` for the URL
    and, with ``extended``, for its other forms; the availability API when the index has none.
    """
    url, embedded = original_url(url)
    found, how, lookup_error = [], [], False
    for stamp, name in ((embedded, "url"), (pinned, "pin")):
        if stamp and (stamp, url) not in found:
            found.append((stamp, url))
            how.append(name)
    tries = 6 if extended else 4
    any_rows = False
    variants = url_variants(url, extended)
    for k, variant in enumerate(variants, 1):
        if status:
            status(f"index lookup {k}/{len(variants)}")
        rows, answered = cdx(session, throttle, variant, tries)
        lookup_error |= not answered
        if rows:
            any_rows = True
            how.append("cdx" if variant == url else "cdx_variant")
            stamps = {t for t, _ in found}   # one capture often answers for several URL forms
            for t in order(rows, published, limit, spread=extended):
                if t not in stamps:
                    found.append((t, variant))
                    stamps.add(t)
            if not extended:
                break
    if not any_rows:
        for variant in variants:
            stamp, failed = available(session, throttle, variant, published, tries)
            lookup_error |= failed
            if stamp:
                if (stamp, variant) not in found:
                    found.append((stamp, variant))
                how.append("available")
                break
    return found[:limit + 2], "+".join(how) or "none", lookup_error


def capture_url(timestamp: str, url: str) -> str:
    """The capture as the page was served (``id_``: without the Wayback toolbar and rewritten links)."""
    return f"http://web.archive.org/web/{timestamp}id_/{url}"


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
