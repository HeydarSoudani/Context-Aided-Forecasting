"""Rebuild the text of WorldReasoner articles, which the release does not ship.

The release gives, per article, the URL, the publication date and SHA-256 hashes of
the text spans its authors kept (``rehydration/`` in data_raw/worldreasoner/). This
module fetches the page again and keeps a span only when its hash matches, so the
recovered text is exactly the authors' text or nothing.

Per article:
  1. captures: the capture the authors pinned, else Wayback captures of the URL
     (CDX index; the availability API when the index fails), nearest the
     publication date first (looked up with and without the URL's query string);
     last, the live page;
  2. extraction: the page as Markdown, the way the authors' static extractor does it
     (bs4 + markdownify on <article> / <main> / <body>), plus the whole body as a
     second rendering;
  3. verification: ``exact`` when the whole normalised page hashes to the release's
     value; else each span is searched at word starts and accepted on a hash match
     (``span_recovered``). Spans found in any capture are kept.

Results go to data_raw/worldreasoner/rehydrated/: ``articles.jsonl`` (article id and
recovered text) and ``log.jsonl`` (one line per attempt: verdict, spans, capture).
Both are appended, so a run can be stopped and resumed.

The release also withholds the wording of its 88 Polymarket questions. ``fetch_markets``
gets it from Polymarket's public Gamma API by the market (condition) id in the question
id, into ``markets.jsonl``.

The normalisation and the span search follow the release's own code
(github.com/cyzus/worldreasoner, MIT: ``article_normalizer.py``, ``web_fetch.py``,
``verify_rehydration.py``); they have to, or no hash would match.
"""

import gzip
import hashlib
import html
import json
import logging
import re
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from utils.io import append_jsonl, iter_jsonl
from utils.paths import RAW_ROOT

log = logging.getLogger(__name__)

RAW = RAW_ROOT / "worldreasoner"
OUT = RAW / "rehydrated"
USER_AGENT = "Mozilla/5.0 (compatible; dataset-rehydration; research use)"
RECOVERED = ("exact", "span_recovered")

# ── the release's normalisation (article-normalizer-v5) ─────────────────────────────
_MD_IMAGE = re.compile(r"!\[([^\]\r\n]*)\]\([^)\r\n]*\)")
_MD_LINK = re.compile(r"\[([^\]\r\n]+)\]\([^)\r\n]*\)")
_HTML_TAG = re.compile(r"</?[A-Za-z][^>\r\n]*>")
_MD_HEADING = re.compile(r"(?m)^\s{0,3}#{1,6}\s+")
_MD_LIST = re.compile(r"(?m)^\s*[-+*]\s+")
_FOLD = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'", "\u2032": "'", "\u00b4": "'", "\u02bc": "'", "`": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u201f": '"', "\u2033": '"',
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2015": "-", "\u2212": "-",
    "\u00ad": "", "\u200b": "", "\u200c": "", "\u200d": "", "\ufeff": "", "\u2060": "",
    "\u00a0": " ", "\u2009": " ", "\u202f": " ", "\u2002": " ", "\u2003": " ", "\u200a": " ",
    "\u2026": "\ue000",
})


def normalize_text(content: str) -> str:
    content = content.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    content = "\n".join(line.rstrip() for line in content.splitlines())
    return re.sub(r"\n{4,}", "\n\n\n", content).strip()


def normalize_for_traceability(text: str) -> str:
    visible = html.unescape(text or "")
    visible = _MD_IMAGE.sub(r"\1", visible)
    visible = _MD_LINK.sub(r"\1", visible)
    visible = _HTML_TAG.sub(" ", visible)
    visible = _MD_HEADING.sub("", visible)
    visible = _MD_LIST.sub("", visible)
    visible = visible.replace("**", "").replace("__", "").replace("~~", "").replace("`", "")
    visible = visible.translate(_FOLD).replace("\ue000", "...")
    return " ".join(visible.split())


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ── extraction (the release's static_html_markdown) ─────────────────────────────────
def renderings(page: str) -> list[str]:
    """The page as Markdown: the article container first, then the whole body."""
    from bs4 import BeautifulSoup
    from markdownify import markdownify

    soup = BeautifulSoup(page, "html.parser")
    for br in soup.find_all("br"):
        br.insert_before("\n")
        br.unwrap()
    for image in soup.find_all("img"):
        if str(image.get("src", "")).lower().startswith("data:"):
            image.replace_with(image.get("alt", ""))
    for element in soup.select("script, style, nav, footer, aside, form, svg, noscript"):
        element.decompose()
    for header in soup.find_all("header"):
        if header.find_parent(["article", "main"]) is None:
            header.decompose()
    out = []
    container = soup.find("article") or soup.find("main") or soup.find(attrs={"role": "main"}) or soup.body
    for node in (container, soup.body):
        if node is not None:
            text = markdownify(str(node), heading_style="ATX").strip()
            if text and text not in out:
                out.append(text)
    return out


# ── verification ────────────────────────────────────────────────────────────────────
def locate(text: str, spans: list[dict], todo: set[int], key: str) -> dict[int, int]:
    """Span index -> start offset in ``text``, for the spans whose hash matches a window."""
    by_len: dict[int, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for i in todo:
        s = spans[i]
        by_len[s["trace_len"] if key == "trace_sha256" else s["span"][1] - s["span"][0]][s[key]].append(i)
    starts = [0] + [i + 1 for i, ch in enumerate(text) if ch in (" ", "\n")]
    found, n = {}, len(text)
    for length, wanted in by_len.items():
        remaining = set(wanted)
        for p in starts:
            if not remaining or p + length > n:
                break
            h = sha(text[p:p + length])
            if h in remaining:
                for i in wanted[h]:
                    found[i] = p
                remaining.discard(h)
    return found


def verify(markdown: str, manifest: dict, spans: list[dict], have: dict[int, str]) -> str:
    """Add the spans this rendering verifies to ``have``; returns "exact" on a full-page match."""
    norm = normalize_text(markdown)
    if sha(norm) == manifest["normalized_content_hash"]:
        pieces = [norm[a:b] for a, b in manifest["retained_char_spans"]]
        if sha("\n\n".join(pieces)) == manifest["rehydrated_sha256"]:
            have.update(enumerate(pieces))
            return "exact"
    trace = normalize_for_traceability(norm)
    todo = set(range(len(spans))) - set(have)
    for i, p in locate(trace, spans, todo, "trace_sha256").items():
        have[i] = trace[p:p + spans[i]["trace_len"]]
    todo -= set(have)
    for i, p in locate(norm, spans, todo, "exact_sha256").items():
        have[i] = norm[p:p + spans[i]["span"][1] - spans[i]["span"][0]]
    return ""


# ── fetching ────────────────────────────────────────────────────────────────────────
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


def get(session, url: str, throttle: Throttle | None, timeout: int = 40, tries: int = 4, **kw):
    """GET with retries on rate limits and server errors; None when it keeps failing."""
    import requests

    for attempt in range(tries):
        if throttle:
            throttle.wait()
        try:
            r = session.get(url, timeout=timeout, **kw)
        except requests.RequestException:
            r = None
        if r is not None and r.status_code == 200:
            return r
        if r is not None and r.status_code in (403, 404, 410, 451):
            return None
        time.sleep(min(60, 5 * 2 ** attempt))
    return None


_ARCHIVED = re.compile(r"^https?://web\.archive\.org/web/(\d{14})(?:id_)?/(.+)$")


def original_url(url: str) -> tuple[str, str | None]:
    """Some release URLs are already Wayback URLs: (the page's own URL, that capture's timestamp)."""
    m = _ARCHIVED.match(url)
    return (m.group(2), m.group(1)) if m else (url, None)


def url_variants(url: str) -> list[str]:
    """The URL, then without its query string: tracking parameters hide a page from the Wayback index."""
    bare = url.split("#", 1)[0].split("?", 1)[0]
    return [url] if bare == url else [url, bare]


def _cdx(session, throttle: Throttle, url: str) -> list[str]:
    r = get(session, "http://web.archive.org/cdx/search/cdx", throttle,
            params={"url": url, "output": "json", "fl": "timestamp,digest", "filter": "statuscode:200",
                    "collapse": "digest", "limit": "200"})
    try:
        return [x[0] for x in r.json()[1:]] if r is not None else []
    except ValueError:
        return []


def captures(session, throttle: Throttle, url: str, published: str | None, pin: dict | None,
             limit: int) -> tuple[list[tuple[str, str]], str]:
    """Wayback captures to try, best first, as (timestamp, url), and how they were found."""
    url, embedded = original_url(url)
    found, how = [], []
    for stamp, name in ((embedded, "url"), ((pin or {}).get("timestamp"), "pin")):
        if stamp and (stamp, url) not in found:
            found.append((stamp, url))
            how.append(name)
    target = (published or "").replace("-", "")[:8]
    for variant in url_variants(url):
        rows = _cdx(session, throttle, variant)
        if rows:
            how.append("cdx")
            day0 = target or rows[-1][:8]
            after = [t for t in rows if t[:8] >= day0]
            before = [t for t in rows if t[:8] < day0][::-1]
            ordered = []
            for pair in zip(after, before):        # alternate outward from the publication date
                ordered.extend(pair)
            ordered += after[len(before):] + before[len(after):]
            for t in [*ordered[:limit], rows[-1]]:  # and always the latest capture
                if (t, variant) not in found:
                    found.append((t, variant))
            break
    else:
        for variant in url_variants(url):
            r = get(session, "http://archive.org/wayback/available", throttle, params={"url": variant, "timestamp": target})
            try:
                closest = (r.json().get("archived_snapshots") or {}).get("closest") if r is not None else None
            except ValueError:
                closest = None
            if closest and closest.get("available"):
                if (closest["timestamp"], variant) not in found:
                    found.append((closest["timestamp"], variant))
                how.append("available")
                break
    return found[:limit + 2], "+".join(how) or "none"


def rehydrate_one(session, throttle: Throttle, manifest: dict, spans: list[dict], pin: dict | None,
                  max_captures: int = 4, live: bool = True) -> tuple[dict, str]:
    """(log entry, recovered text) for one article. The text is "" when no span was verified."""
    have, tried, verdict = {}, [], ""
    stamps, how = captures(session, throttle, manifest["url"], manifest.get("published_date"), pin, max_captures)
    sources = [(f"wayback:{t}", f"http://web.archive.org/web/{t}id_/{u}", throttle) for t, u in stamps]
    if live:
        sources.append(("live", original_url(manifest["url"])[0], None))
    for name, target, th in sources:
        r = get(session, target, th, tries=3 if th else 1, timeout=40 if th else 20)
        if r is None or not r.text:
            tried.append(f"{name}:fetch_failed")
            continue
        before = len(have)
        try:
            for md in renderings(r.text):
                verdict = verify(md, manifest, spans, have) or verdict
                if verdict == "exact" or len(have) == len(spans):
                    break
        except Exception as e:  # a page the parser cannot handle must not stop the run
            tried.append(f"{name}:parse_error:{type(e).__name__}")
            continue
        tried.append(f"{name}:+{len(have) - before}")
        if verdict == "exact" or len(have) == len(spans):
            break
    total = sum(s["trace_len"] for s in spans) or 1
    covered = sum(spans[i]["trace_len"] for i in have)
    if not verdict:
        verdict = "span_recovered" if have else ("no_capture" if not stamps else "mismatch")
    entry = {"article_id": manifest["article_id"], "verdict": verdict, "spans_total": len(spans),
             "spans_verified": len(have), "char_coverage_pct": round(100 * covered / total, 1),
             "captures_found_by": how, "tried": tried}
    return entry, "\n\n".join(have[i] for i in sorted(have))


# ── the run ─────────────────────────────────────────────────────────────────────────
def load_release() -> tuple[dict, dict, dict]:
    """article id -> manifest row, spans, authors' pin."""
    with gzip.open(RAW / "rehydration" / "copyright_safe_rehydration_manifest.jsonl.gz", "rt", encoding="utf-8") as f:
        manifest = {r["article_id"]: r for r in map(json.loads, f)}
    with gzip.open(RAW / "rehydration" / "copyright_safe_span_hashes.jsonl.gz", "rt", encoding="utf-8") as f:
        spans = {r["article_id"]: r["spans"] for r in map(json.loads, f)}
    pins = {p["article_id"]: p.get("pin") for p in iter_jsonl(RAW / "rehydration" / "wayback_pins.jsonl")}
    return manifest, spans, pins


def recovered_texts() -> dict[str, str]:
    """article id -> recovered text, for the loader. The last entry of an article wins."""
    path = OUT / "articles.jsonl"
    return {r["article_id"]: r["text"] for r in iter_jsonl(path)} if path.is_file() else {}


def last_verdicts() -> dict[str, dict]:
    path = OUT / "log.jsonl"
    return {r["article_id"]: r for r in iter_jsonl(path)} if path.is_file() else {}


def run(article_ids: list[str], workers: int = 4, interval: float = 0.7, retry: bool = False,
        max_captures: int = 4, live: bool = True) -> dict:
    """Rehydrate the given articles; skips those already tried unless ``retry`` (then the unrecovered ones are redone)."""
    import requests

    manifest, spans, pins = load_release()
    done = last_verdicts()
    todo, skipped = [], {"not_in_manifest": 0, "already_done": 0}
    for a in dict.fromkeys(article_ids):
        if a not in manifest or a not in spans:
            skipped["not_in_manifest"] += 1
        elif a in done and (not retry or done[a]["verdict"] in RECOVERED):
            skipped["already_done"] += 1
        else:
            todo.append(a)
    log.info("rehydrate: %d to do, skipped %s", len(todo), skipped)
    throttle, write, local = Throttle(interval), threading.Lock(), threading.local()

    def work(a: str) -> dict:
        if not hasattr(local, "session"):
            local.session = requests.Session()
            local.session.headers["User-Agent"] = USER_AGENT
        entry, text = rehydrate_one(local.session, throttle, manifest[a], spans[a], pins.get(a), max_captures, live)
        with write:
            if text:
                append_jsonl(OUT / "articles.jsonl", {"article_id": a, "text": text})
            append_jsonl(OUT / "log.jsonl", entry)
        return entry

    counts: dict[str, int] = defaultdict(int)
    with ThreadPoolExecutor(workers) as pool:
        for n, future in enumerate(as_completed([pool.submit(work, a) for a in todo]), 1):
            counts[future.result()["verdict"]] += 1
            if n % 25 == 0 or n == len(todo):
                log.info("rehydrate: %d/%d %s", n, len(todo), dict(counts))
    return {"todo": len(todo), **skipped, "verdicts": dict(counts)}


# ── Polymarket question text ────────────────────────────────────────────────────────
GAMMA = "https://gamma-api.polymarket.com/markets"
MARKET_FIELDS = ("question", "description", "outcomes", "startDate", "endDate", "closedTime", "slug", "clobTokenIds")


EVENTS = "https://gamma-api.polymarket.com/events"


def market_id(question_id: str) -> str | None:
    """The Polymarket condition id of a question id "polymarket_0x...", else None."""
    return question_id.split("_", 1)[1] if question_id.startswith("polymarket_0x") else None


def event_id(question_id: str) -> str | None:
    """The Polymarket event id of a question id "polymarket_event_<n>", else None."""
    prefix = "polymarket_event_"
    return question_id[len(prefix):] if question_id.startswith(prefix) else None


def _event_row(event: dict) -> dict:
    """A multi-outcome event in the shape of a market: its title is the question and the
    names of its markets are the outcomes."""
    members = event.get("markets") or []
    return {"question": event.get("title"), "description": event.get("description"),
            "outcomes": [m.get("groupItemTitle") or m.get("question") for m in members],
            "startDate": event.get("startDate"), "endDate": event.get("endDate"),
            "closedTime": event.get("closedTime") or max((m.get("closedTime") or "" for m in members), default=None),
            "slug": event.get("slug"), "clobTokenIds": [m.get("clobTokenIds") for m in members]}


def markets() -> dict[str, dict]:
    """question id -> the market as fetched, for the loader."""
    path = OUT / "markets.jsonl"
    return {r["question_id"]: r for r in iter_jsonl(path)} if path.is_file() else {}


def fetch_markets(question_ids: list[str], interval: float = 0.5) -> dict:
    """Fetch the markets not fetched yet; returns counts."""
    import requests

    have, session, counts = markets(), requests.Session(), defaultdict(int)
    session.headers["User-Agent"] = USER_AGENT
    throttle = Throttle(interval)
    for qid in question_ids:
        cid, eid = market_id(qid), event_id(qid)
        if cid is None and eid is None:
            counts["not_a_polymarket_id"] += 1
            continue
        if qid in have:
            counts["already_done"] += 1
            continue
        if eid is not None:
            r = get(session, f"{EVENTS}/{eid}", throttle)
            event = r.json() if r is not None else None
            if not isinstance(event, dict) or not event.get("title"):
                counts["not_found"] += 1
                continue
            append_jsonl(OUT / "markets.jsonl", {"question_id": qid, "kind": "event", **_event_row(event)})
            counts["fetched"] += 1
            continue
        r = get(session, GAMMA, throttle, params={"condition_ids": cid, "closed": "true"})
        rows = r.json() if r is not None else []
        if not rows:  # a market still open is not returned with closed=true
            r = get(session, GAMMA, throttle, params={"condition_ids": cid})
            rows = r.json() if r is not None else []
        market = next((m for m in rows if (m.get("conditionId") or "").lower() == cid.lower()), None)
        if market is None:
            counts["not_found"] += 1
            continue
        append_jsonl(OUT / "markets.jsonl", {"question_id": qid, **{k: market.get(k) for k in MARKET_FIELDS}})
        counts["fetched"] += 1
    return dict(counts)
