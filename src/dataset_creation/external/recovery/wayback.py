"""The Wayback captures of a page (``find_captures``): the CDX index, else the availability API. Every request to the Wayback
Machine goes through one ``service``, which raises ``ServiceDown`` when it stops answering or keeps refusing us (passes.py ends the pass)."""

from utils.web import WAYBACK, Service, Throttle, fetch, original_url, url_variants


def service(interval: float, index_interval: float) -> Service:
    """One request per ``interval`` seconds, and one search of the CDX index per ``index_interval``: the index allows about 30 a minute
    and the captures about 600 (the limits behind the defaults of the Python package ``wayback``, June 2026)."""
    return Service(interval, WAYBACK, "the Wayback Machine", slower={"/cdx/": index_interval})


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
