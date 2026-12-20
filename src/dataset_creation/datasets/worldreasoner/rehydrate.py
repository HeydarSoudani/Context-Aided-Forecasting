"""Rebuild the text of WorldReasoner articles, which the release does not ship.

The release gives, per article, the URL, the publication date and SHA-256 hashes of
the text spans its authors kept (``rehydration/`` in data_raw/worldreasoner/). This
module fetches the page again and keeps a span only when its hash matches, so the
recovered text is exactly the authors' text or nothing.

Per article, from two sources:
  0. our forecast-news download (``from_forecast_news``, no network): the article found by URL,
     its title + content verified like a page;
  1. captures: the capture the authors pinned, else Wayback captures of the URL
     (CDX index; the availability API when the index fails), nearest the
     publication date first (looked up with and without the URL's query string);
     last, the live page (a browser's user agent);
  2. extraction: the page as Markdown, the way the authors' static extractor does it
     (bs4 + markdownify on <article> / <main> / <body>), plus the whole body as a
     second rendering;
  3. verification: ``exact`` when the whole normalised page hashes to the release's
     value; else each span is searched at word starts and accepted on a hash match
     (``span_recovered``). Spans found in any capture are kept.

Attempts add up: each starts from the spans earlier attempts verified, and only adds. A first
pass tries each article once; retry passes redo the failed ones (``lookup_failed``: the index
or a capture kept failing, ``no_capture``, ``mismatch``) and the partly recovered ones with the
extended search: more captures spread over the archive's history, URL variants (trailing slash,
AMP, mobile host), more patience with slow answers and with the live page.

Results go to data_raw/worldreasoner/rehydrated/: ``articles.jsonl`` (article id, recovered text
and the verified spans by index; the last entry of an article holds all it has) and ``log.jsonl``
(one line per attempt: verdict, coverage so far, spans gained, sources tried). Both are
appended, so a run can be stopped and resumed.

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
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dataset_creation.datasets.web import (BROWSER_AGENT, USER_AGENT, Throttle, fetch, get, online,  # noqa: F401
                                           original_url, url_variants)
from dataset_creation.datasets.web import cdx as _cdx
from dataset_creation.datasets.web import order as _order
from utils.io import append_jsonl, iter_jsonl
from utils.paths import RAW_ROOT

log = logging.getLogger(__name__)

RAW = RAW_ROOT / "worldreasoner"
OUT = RAW / "rehydrated"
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


# ── fetching (the shared pieces are in datasets/web.py) ──────────────────────────────
def captures(session, throttle: Throttle, url: str, published: str | None, pin: dict | None,
             limit: int, extended: bool = False, status=None) -> tuple[list[tuple[str, str]], str, bool]:
    """Wayback captures to try, best first, as (timestamp, url); how they were found; and whether
    a lookup failed (the index did not answer), so that "no capture" may not be final."""
    url, embedded = original_url(url)
    found, how, lookup_error = [], [], False
    for stamp, name in ((embedded, "url"), ((pin or {}).get("timestamp"), "pin")):
        if stamp and (stamp, url) not in found:
            found.append((stamp, url))
            how.append(name)
    tries = 6 if extended else 4
    any_rows = False
    variants = url_variants(url, extended)
    for k, variant in enumerate(variants, 1):
        if status:
            status(f"index lookup {k}/{len(variants)}")
        rows, answered = _cdx(session, throttle, variant, tries)
        lookup_error |= not answered
        if rows:
            any_rows = True
            how.append("cdx" if variant == url else "cdx_variant")
            stamps = {t for t, _ in found}   # one capture often answers for several URL forms
            for t in _order(rows, published, limit, spread=extended):
                if t not in stamps:
                    found.append((t, variant))
                    stamps.add(t)
            if not extended:
                break
    if not any_rows:
        target = (published or "").replace("-", "")[:8]
        for variant in url_variants(url, extended):
            r, fetched = fetch(session, "http://archive.org/wayback/available", throttle, tries=tries,
                               params={"url": variant, "timestamp": target})
            lookup_error |= fetched == "error"
            try:
                closest = (r.json().get("archived_snapshots") or {}).get("closest") if r is not None else None
            except ValueError:
                closest, lookup_error = None, True
            if closest and closest.get("available"):
                if (closest["timestamp"], variant) not in found:
                    found.append((closest["timestamp"], variant))
                how.append("available")
                break
    return found[:limit + 2], "+".join(how) or "none", lookup_error


def coverage_pct(spans: list[dict], have: dict[int, str]) -> float:
    total = sum(s["trace_len"] for s in spans) or 1
    return round(100 * sum(spans[i]["trace_len"] for i in have) / total, 1)


def try_page(text: str, manifest: dict, spans: list[dict], have: dict[int, str]) -> str:
    """Verify every rendering of one fetched page; returns "exact" on a full-page match."""
    verdict = ""
    for md in renderings(text):
        verdict = verify(md, manifest, spans, have) or verdict
        if verdict == "exact" or len(have) == len(spans):
            break
    return verdict


def rehydrate_one(session, throttle: Throttle, manifest: dict, spans: list[dict], pin: dict | None,
                  max_captures: int = 4, live: bool = True, have: dict[int, str] | None = None,
                  extended: bool = False, status=None) -> tuple[dict, dict[int, str]]:
    """(log entry, spans verified) for one article, starting from the spans ``have`` verified by
    earlier attempts: an attempt only adds spans, never loses them.

    Verdicts: ``exact``, ``span_recovered`` (some spans), and when no span is verified:
    ``lookup_failed`` (the Wayback index or a capture kept failing: worth retrying),
    ``no_capture`` (no capture found), ``mismatch`` (captures fetched, no span matched)."""
    have = dict(have or {})
    start, tried, verdict = len(have), [], ""
    stamps, how, transient = captures(session, throttle, manifest["url"], manifest.get("published_date"), pin,
                                      max_captures, extended, status)
    sources = [(f"wayback:{t}", f"http://web.archive.org/web/{t}id_/{u}", throttle) for t, u in stamps]
    if live:
        sources.append(("live", original_url(manifest["url"])[0], None))
    for k, (name, target, th) in enumerate(sources, 1):
        if status:
            status(f"{'live page' if th is None else 'capture ' + name.split(':', 1)[1]} ({k}/{len(sources)})")
        if th is None:   # the live page: a browser's user agent; more patience on a retry
            r, fetched = fetch(session, target, None, tries=3 if extended else 1, timeout=40 if extended else 20,
                               headers={"User-Agent": BROWSER_AGENT})
        else:
            r, fetched = fetch(session, target, th, tries=4 if extended else 3, timeout=60 if extended else 40)
        if r is None or not r.text:
            tried.append(f"{name}:{'fetch_failed' if fetched == 'ok' else fetched}")
            transient |= th is not None and fetched == "error"
            continue
        before = len(have)
        try:
            verdict = try_page(r.text, manifest, spans, have) or verdict
        except ImportError:     # a broken environment, not a bad page: stop the run
            raise
        except Exception as e:  # a page the parser cannot handle must not stop the run
            tried.append(f"{name}:parse_error:{type(e).__name__}")
            transient = True    # not a verdict on the page: try again later
            continue
        tried.append(f"{name}:+{len(have) - before}")
        if verdict == "exact" or len(have) == len(spans):
            break
    if not verdict:
        verdict = ("span_recovered" if have else "lookup_failed" if transient
                   else "no_capture" if not stamps else "mismatch")
    entry = {"article_id": manifest["article_id"], "verdict": verdict, "spans_total": len(spans),
             "spans_verified": len(have), "char_coverage_pct": coverage_pct(spans, have),
             "new_spans": len(have) - start, "captures_found_by": how, "tried": tried,
             "source": "web", "extended": extended}
    return entry, have


# ── what earlier attempts recovered ─────────────────────────────────────────────────
def load_release() -> tuple[dict, dict, dict]:
    """article id -> manifest row, spans, authors' pin."""
    with gzip.open(RAW / "rehydration" / "copyright_safe_rehydration_manifest.jsonl.gz", "rt", encoding="utf-8") as f:
        manifest = {r["article_id"]: r for r in map(json.loads, f)}
    with gzip.open(RAW / "rehydration" / "copyright_safe_span_hashes.jsonl.gz", "rt", encoding="utf-8") as f:
        spans = {r["article_id"]: r["spans"] for r in map(json.loads, f)}
    pins = {p["article_id"]: p.get("pin") for p in iter_jsonl(RAW / "rehydration" / "wayback_pins.jsonl")}
    return manifest, spans, pins


def recovered_texts() -> dict[str, str]:
    """article id -> recovered text, for the loader. The last entry of an article wins (it holds
    every span recovered so far)."""
    path = OUT / "articles.jsonl"
    return {r["article_id"]: r["text"] for r in iter_jsonl(path)} if path.is_file() else {}


def last_verdicts() -> dict[str, dict]:
    """article id -> its last log entry (verdict and coverage of everything recovered so far)."""
    path = OUT / "log.jsonl"
    return {r["article_id"]: r for r in iter_jsonl(path)} if path.is_file() else {}


def web_attempts() -> dict[str, int]:
    """article id -> attempts at the web (Wayback / live page); entries without ``source`` are web."""
    path = OUT / "log.jsonl"
    out: dict[str, int] = defaultdict(int)
    if path.is_file():
        for r in iter_jsonl(path):
            if r.get("source", "web") == "web":
                out[r["article_id"]] += 1
    return out


def prior_spans(entry: dict | None, spans: list[dict]) -> dict[int, str]:
    """The spans an article's last articles.jsonl entry holds. Entries written before spans were
    stored (text only) are matched against the span hashes again."""
    if not entry:
        return {}
    if "spans" in entry:
        return {int(i): t for i, t in entry["spans"].items()}
    have: dict[int, str] = {}
    trace = normalize_for_traceability(entry["text"])
    for i, p in locate(trace, spans, set(range(len(spans))), "trace_sha256").items():
        have[i] = trace[p:p + spans[i]["trace_len"]]
    todo = set(range(len(spans))) - set(have)
    for i, p in locate(entry["text"], spans, todo, "trace_sha256").items():   # stored pieces as they are:
        have[i] = entry["text"][p:p + spans[i]["trace_len"]]                    # normalising twice can change them
    todo -= set(have)
    for i, p in locate(entry["text"], spans, todo, "exact_sha256").items():
        have[i] = entry["text"][p:p + spans[i]["span"][1] - spans[i]["span"][0]]
    return have


def _latest_articles() -> dict[str, dict]:
    """article id -> its last articles.jsonl entry. Entries written before spans were stored are
    merged (their texts joined), since a later one may hold fewer spans than an earlier one."""
    path = OUT / "articles.jsonl"
    out: dict[str, dict] = {}
    if path.is_file():
        for r in iter_jsonl(path):
            old = out.get(r["article_id"])
            if "spans" not in r and old is not None and "spans" not in old:
                r = {"article_id": r["article_id"], "text": old["text"] + "\n\n" + r["text"]}
            out[r["article_id"]] = r
    return out


def _record(entry: dict, have: dict[int, str], lock: threading.Lock) -> None:
    """Append the attempt to log.jsonl, and the article's spans so far to articles.jsonl when it gained any."""
    with lock:
        if entry.get("new_spans"):
            append_jsonl(OUT / "articles.jsonl", {
                "article_id": entry["article_id"], "text": "\n\n".join(have[i] for i in sorted(have)),
                "spans": {str(i): have[i] for i in sorted(have)}})
        append_jsonl(OUT / "log.jsonl", entry)


# ── source 1: our own forecast-news download (no network) ───────────────────────────
def from_forecast_news(article_ids: list[str]) -> dict:
    """Look the articles up by URL in the downloaded forecast-news days and verify their spans
    against its text (title + content). Only articles that gain spans are logged.

    Which articles were looked up against which days is kept in ``forecast_news_lookup.json``:
    an article already looked up against the same days is not looked up again."""
    import pyarrow.parquet as pq

    from dataset_creation.corpora import forecast_news
    from dataset_creation.corpora.store import url_key

    manifest, spans, _ = load_release()
    latest, last = _latest_articles(), last_verdicts()
    days = forecast_news.local_days()
    days_sig = f"{len(days)}:{days[0] if days else ''}:{days[-1] if days else ''}"
    memo_path = OUT / "forecast_news_lookup.json"
    memo = json.loads(memo_path.read_text()) if memo_path.is_file() else {}
    seen = set(memo.get("articles", [])) if memo.get("days") == days_sig else set()
    wanted: dict[str, list[str]] = defaultdict(list)
    for a in dict.fromkeys(article_ids):
        if a not in manifest or a not in spans or a in seen:
            continue
        if last.get(a, {}).get("verdict") == "exact" or last.get(a, {}).get("char_coverage_pct", 0) >= 100:
            continue
        url = original_url(manifest[a]["url"])[0]
        for variant in url_variants(url):
            k = url_key(variant)
            if k and a not in wanted[k]:
                wanted[k].append(a)
    from utils.progress import StepBar, say

    looked_up = {a for v in wanted.values() for a in v}
    if not looked_up:
        say(f"[forecast-news lookup] nothing new: every article was looked up against these {len(days)} days")
        return {"articles_looked_up": 0}
    say(f"[forecast-news lookup] {len({a for v in wanted.values() for a in v})} articles "
        f"({len(wanted)} URL forms), {len(days)} days to scan")
    lock, counts = threading.Lock(), defaultdict(int)
    bar = StepBar(len(days), "[forecast-news lookup] days", unit="day", report_every=0.1)
    for day in days:
        for path in sorted(forecast_news.day_dir(day).glob("articles_b*.parquet")):
            urls = pq.read_table(path, columns=["url"]).column("url").to_pylist()
            rows = [i for i, u in enumerate(urls) if u and url_key(u) in wanted]
            if not rows:
                continue
            table = pq.read_table(path, columns=["url", "title", "content"]).take(rows).to_pylist()
            for row in table:
                for a in wanted[url_key(row["url"])]:
                    counts["url_matches"] += 1
                    have = prior_spans(latest.get(a), spans[a])
                    start = len(have)
                    verdict = ""
                    for text in (f"# {row['title'] or ''}\n\n{row['content'] or ''}", row["content"] or ""):
                        verdict = verify(text, manifest[a], spans[a], have) or verdict
                    if len(have) == start and verdict != "exact":
                        continue
                    entry = {"article_id": a, "verdict": verdict or "span_recovered", "spans_total": len(spans[a]),
                             "spans_verified": len(have), "char_coverage_pct": coverage_pct(spans[a], have),
                             "new_spans": len(have) - start, "captures_found_by": "forecast_news",
                             "tried": [f"forecast_news:{day}:+{len(have) - start}"], "source": "forecast_news"}
                    _record(entry, have, lock)
                    latest[a] = {"article_id": a, "spans": {str(i): t for i, t in have.items()}}
                    counts["improved"] += 1
        bar.note = f"URL matches {counts['url_matches']}, articles improved {counts['improved']}"
        bar.update()
    bar.close()
    OUT.mkdir(parents=True, exist_ok=True)
    memo_path.write_text(json.dumps({"days": days_sig, "articles": sorted(seen | looked_up)}))
    return {"articles_looked_up": len({a for v in wanted.values() for a in v}), **counts}


# ── source 2: the Wayback Machine, then the live page ───────────────────────────────
FAILED = ("lookup_failed", "no_capture", "mismatch")


def run(article_ids: list[str], workers: int = 4, interval: float = 0.7, retry: bool = False,
        max_captures: int = 4, live: bool = True, partial_below: float = 90.0, max_attempts: int = 4,
        extended: bool | None = None, label: str = "rehydrate", deadline: float | None = None) -> dict:
    """One pass over the given articles.

    First pass (``retry`` false): the articles never tried on the web, unless already complete.
    Retry pass: the articles whose last attempt failed (``FAILED``) or recovered under
    ``partial_below`` % of the text, with fewer than ``max_attempts`` web attempts. A retry
    uses the extended search (more captures, URL variants, more patience) unless ``extended``
    says otherwise. Every attempt starts from the spans already recovered and only adds.
    ``deadline`` (a ``time.monotonic()`` value): articles not started by then are left for the
    next run (``out_of_time`` in the result)."""
    import requests

    extended = retry if extended is None else extended
    manifest, spans, pins = load_release()
    last, attempts, latest = last_verdicts(), web_attempts(), _latest_articles()
    todo, skipped = [], defaultdict(int)
    for a in dict.fromkeys(article_ids):
        e = last.get(a)
        complete = e is not None and (e["verdict"] == "exact" or e["char_coverage_pct"] >= 100)
        if a not in manifest or a not in spans:
            skipped["not_in_manifest"] += 1
        elif complete:
            skipped["complete"] += 1
        elif not retry:
            if attempts.get(a):
                skipped["already_tried"] += 1
            else:
                todo.append(a)
        elif not attempts.get(a):
            skipped["never_tried"] += 1
        elif attempts[a] >= max_attempts:
            skipped["max_attempts"] += 1
        elif e["verdict"] in FAILED or e["char_coverage_pct"] < partial_below:
            todo.append(a)
        else:
            skipped["good_enough"] += 1
    from utils.progress import WorkerBars, say

    say(f"[{label}] {len(todo)} articles to do; skipped {dict(skipped)}")
    throttle, lock, local = Throttle(interval), threading.Lock(), threading.local()
    slots = iter(range(workers))
    bars = WorkerBars(len(todo), label, workers, quiet_report=300)

    def work(a: str) -> dict | None:
        if deadline is not None and time.monotonic() > deadline:
            return None
        if not hasattr(local, "session"):
            local.session = requests.Session()
            local.session.headers["User-Agent"] = USER_AGENT
            with lock:
                local.slot = next(slots)
        slot = local.slot
        before = last.get(a, {}).get("char_coverage_pct", 0.0)
        entry, have = rehydrate_one(local.session, throttle, manifest[a], spans[a], pins.get(a), max_captures, live,
                                    have=prior_spans(latest.get(a), spans[a]), extended=extended,
                                    status=lambda text: bars.status(slot, f"{a[:40]}: {text}"))
        _record(entry, have, lock)
        bars.done(slot, a[:40], f"{entry['verdict']} {before:g}% -> {entry['char_coverage_pct']:g}%"
                  + (f", +{entry['new_spans']} spans" if entry["new_spans"] else ""),
                  ok=entry["verdict"] in RECOVERED)
        return entry

    counts: dict[str, int] = defaultdict(int)
    improved = out_of_time = 0
    try:
        with ThreadPoolExecutor(workers) as pool:
            for future in as_completed([pool.submit(work, a) for a in todo]):
                entry = future.result()
                if entry is None:
                    out_of_time += 1
                    continue
                counts[entry["verdict"]] += 1
                improved += entry["new_spans"] > 0
    finally:
        bars.close()
    say(f"[{label}] pass done: {len(todo) - out_of_time} articles, {dict(counts)}, improved {improved}"
        + (f"; {out_of_time} left for the next run (time budget)" if out_of_time else ""))
    return {"todo": len(todo), "skipped": dict(skipped), "verdicts": dict(counts), "improved": improved,
            "out_of_time": out_of_time}


def report(article_ids: list[str]) -> dict:
    """How far the rehydration of these articles is: verdicts, recovered, coverage bands."""
    done = last_verdicts()
    mine = [done[a] for a in article_ids if a in done]
    cov = sorted(e["char_coverage_pct"] for e in mine if e["verdict"] in RECOVERED)
    return {"articles": len(article_ids), "tried": len(mine),
            "verdicts": dict(sorted(Counter(e["verdict"] for e in mine).items(), key=lambda kv: -kv[1])),
            "recovered": len(cov), "recovered_pct": round(100 * len(cov) / len(article_ids), 1) if article_ids else None,
            "median_coverage_pct_of_recovered": cov[len(cov) // 2] if cov else None,
            "recovered_coverage": {"100": sum(c >= 99.9 for c in cov), "90-100": sum(90 <= c < 99.9 for c in cov),
                                   "50-90": sum(50 <= c < 90 for c in cov), "<50": sum(c < 50 for c in cov)}}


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


def article_roles() -> dict[str, str]:
    """article id -> its role in WorldReasoner's cases (supporting / unlabelled), from stage source."""
    from utils.paths import DatasetPaths

    paths, roles = DatasetPaths("worldreasoner"), {}
    rows = list(iter_jsonl(paths.stage_file("source")))
    removed = paths.stage_dir("source") / "removed.jsonl"
    if removed.is_file():
        rows += [r["case"] for r in iter_jsonl(removed)]
    for case in rows:
        for ref in case["docs"]:
            roles.setdefault(ref["doc_id"].split("/", 1)[1], ref["role"])
    return roles


def main() -> None:
    """The state of the rehydration, readable while stage source runs (e.g. from a login node).

    python -m dataset_creation.datasets.worldreasoner.rehydrate --report [--role supporting]
    The rehydration itself runs inside stage source (datasets.worldreasoner.source.complete)."""
    import argparse

    ap = argparse.ArgumentParser(prog="python -m dataset_creation.datasets.worldreasoner.rehydrate",
                                 description=main.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", action="store_true", required=True, help="print the state of the rehydration")
    ap.add_argument("--role", default="all", choices=["supporting", "unlabelled", "all"])
    args = ap.parse_args()
    roles = article_roles()
    ids = [a for a, r in roles.items() if args.role == "all" or r == args.role]
    print(json.dumps({"role": args.role, **report(ids), "polymarket_questions_fetched": len(markets())}, indent=2))


if __name__ == "__main__":
    main()
