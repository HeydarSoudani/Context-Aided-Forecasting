"""Recover the text of ReFoRM documents that the release names by URL only.

Which documents: those without text that have a URL, except hosts listed in ``skip_hosts``
(by default FRED: a series page is a live data page, not a text; the value is in
``intermediate.resolution``). In the release that is the SEC filings that resolve questions
and the evidence the hindsight graphs of the ``memory`` split cite. The search snippets of
the ``test`` split keep their snippet text and are not touched.

Per document, in order:
  0. our forecast-news download (``from_forecast_news``, no network): the article found by URL
     on the days around its publication date;
  1. an SEC filing (``www.sec.gov/Archives/edgar/...-index.html``): the filing's index page, then
     its primary document (the 10-K / 10-Q itself). From sec.gov when a contact user agent is set
     (``sec_user_agent``, or the environment variable ``CAF_SEC_USER_AGENT``, as SEC requires),
     else from Wayback captures of the same two pages;
  2. any other page: Wayback captures nearest the publication date (CDX index; the
     availability API when the index has none), then the live page.

Extraction: an article's main text with trafilatura (boilerplate removed; the page's block
text when trafilatura finds little), a PDF's text with pypdf, a filing's whole body without its
hidden inline-XBRL header.

The release has no text hashes (unlike WorldReasoner), so a page cannot be proven to be the one
the authors read. A page is accepted (``verified``) when its extracted text has at least
``min_words`` words and, if the document has a title, at least ``min_title_match`` of the
title's words occur in the page's title or opening text. Otherwise the attempt's verdict says
why: ``title_mismatch``, ``too_short``, ``no_capture`` (none found), ``gone`` (every source
answered 403/404/410), ``lookup_failed`` (the index or a page kept failing: worth retrying).
For a filing, the page is accepted when the index page names a primary document of the form
in the title and that document has ``min_words`` words.

Results go to data_raw/reform/recovered/: ``articles.jsonl`` (the accepted text per document)
and ``log.jsonl`` (one line per attempt). Both are appended, so a run can be stopped and resumed;
a document accepted once is not tried again. Retry passes redo the failed documents with the
extended search (more captures spread over the archive's history, URL variants, more patience),
at most ``max_attempts`` web attempts per document and one for ``hard_hosts`` (paywalls, login walls).
"""

import json
import os
import re
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from urllib.parse import urljoin, urlsplit

from dataset_creation.datasets import web
from dataset_creation.schema import Doc
from utils.io import append_jsonl, iter_jsonl
from utils.paths import RAW_ROOT

RAW = RAW_ROOT / "reform"
OUT = RAW / "recovered"
ACCEPTED = "verified"
FAILED = ("lookup_failed", "no_capture", "title_mismatch", "too_short", "gone", "parse_error")


# ── which documents ─────────────────────────────────────────────────────────────────
def host(url: str) -> str:
    return urlsplit(url).netloc.lower().removeprefix("www.")


def _on(h: str, hosts) -> bool:
    return any(h == x or h.endswith("." + x) for x in hosts)


def is_filing(url: str) -> bool:
    return host(url) == "sec.gov" and "/Archives/edgar/" in url and url.endswith("-index.html")


def targets(docs: list[Doc], skip_hosts) -> tuple[list[Doc], Counter]:
    """The documents to recover, and why the others are left out."""
    out, left = [], Counter()
    for d in docs:
        if d.text:
            continue
        if not d.url:
            left["no_url"] += 1
        elif _on(host(d.url), skip_hosts):
            left[f"skipped_host:{host(d.url)}"] += 1
        else:
            out.append(d)
    return out, left


# ── extraction and the acceptance check ─────────────────────────────────────────────
_DROP = "script, style, noscript, svg, nav, footer, aside, form, iframe, button"
_BLOCK = ["p", "div", "tr", "li", "table", "section", "article", "blockquote", "pre", "dt", "dd",
          "h1", "h2", "h3", "h4", "h5", "h6"]
_HIDDEN = re.compile(r"display\s*:\s*none", re.I)


def block_text(node) -> str:
    """The node's text with a line per block element; inline elements (spans, small caps, links)
    stay inside their line, and table cells are joined by a space."""
    for br in node.find_all("br"):
        br.replace_with("\n")
    for el in node.find_all(["td", "th"]):
        el.append(" ")
    for el in node.find_all(_BLOCK):
        el.append("\n")
    lines = [" ".join(line.split()) for line in node.get_text("").splitlines()]
    return "\n".join(line for line in lines if line)


def _soup_title(soup) -> str:
    meta = soup.find("meta", attrs={"property": "og:title"}) or soup.find("meta", attrs={"name": "twitter:title"})
    title = (meta.get("content") if meta else "") or (soup.title.get_text(" ", strip=True) if soup.title else "")
    if not title and soup.find("h1"):
        title = soup.find("h1").get_text(" ", strip=True)
    return " ".join((title or "").split())


def extract_html(page: str, whole: bool = False) -> tuple[str, str]:
    """(page title, main text) of an HTML page.

    An article: trafilatura's main text (boilerplate removed); when it finds less than
    ``50`` words, the block text of the article container. ``whole`` (an SEC filing): the block
    text of the body, without the hidden inline-XBRL header."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(page, "html.parser")
    title = _soup_title(soup)
    if not whole:
        import trafilatura

        text = trafilatura.extract(page, include_comments=False, include_tables=True, favor_recall=True) or ""
        if len(text.split()) >= 50:
            return title, "\n\n".join(line.strip() for line in text.splitlines() if line.strip())
    for element in soup.select(_DROP):
        element.decompose()
    for element in soup.find_all(lambda t: t.name in ("ix:header",) or _HIDDEN.search(t.get("style") or "")):
        element.decompose()
    if not whole:
        for header in soup.find_all("header"):
            if header.find_parent(["article", "main"]) is None:
                header.decompose()
    container = (soup.body if whole else None) or soup.find("article") or soup.find("main") \
        or soup.find(attrs={"role": "main"}) or soup.body or soup
    return title, block_text(container)


def extract_pdf(content: bytes, max_pages: int = 80) -> tuple[str, str]:
    """(document title, text) of a PDF: the text of its first ``max_pages`` pages."""
    import io

    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(content))
    title = str((reader.metadata or {}).get("/Title") or "") if reader.metadata else ""
    pages = [(page.extract_text() or "") for page in reader.pages[:max_pages]]
    lines = [" ".join(line.split()) for text in pages for line in text.splitlines()]
    return " ".join(title.split()), "\n".join(line for line in lines if line)


def is_pdf(response) -> bool:
    return "pdf" in (response.headers.get("Content-Type") or "").lower() or response.content[:5] == b"%PDF-"


def extract(response, whole: bool = False) -> tuple[str, str]:
    """(title, text) of a fetched page, HTML or PDF."""
    if is_pdf(response):
        return extract_pdf(response.content)
    return extract_html(response.text, whole)


_WORD = re.compile(r"[a-z0-9]+")
_STOP = {"the", "and", "for", "with", "from", "that", "this", "are", "was", "has", "have", "its", "into", "over",
         "after", "amid", "about", "will", "says", "said", "new", "inc", "com"}


def title_words(title: str) -> set[str]:
    """The words of a title that count, without the outlet's name after a last " - " / " | "."""
    parts = re.split(r"\s+[-|–—]\s+", title)
    if len(parts) > 1 and len(parts[-1].split()) <= 4:
        title = " - ".join(parts[:-1])
    return {w for w in _WORD.findall(title.lower()) if len(w) > 2 and w not in _STOP}


def title_match(title: str, page_title: str, text: str) -> float | None:
    """Share of the title's words in the page's title and opening text; None without a usable title."""
    wanted = title_words(title)
    if len(wanted) < 2:
        return None
    seen = set(_WORD.findall(f"{page_title} {text[:4000]}".lower()))
    return round(len(wanted & seen) / len(wanted), 2)


def judge(doc: Doc, page_title: str, text: str, opts: dict) -> tuple[str, float | None]:
    score = title_match(doc.title, page_title, text)
    if len(text.split()) < opts["min_words"]:
        return "too_short", score
    if score is not None and score < opts["min_title_match"]:
        return "title_mismatch", score
    return ACCEPTED, score


# ── what earlier attempts recovered ─────────────────────────────────────────────────
def recovered() -> dict[str, dict]:
    """doc id -> its accepted text and how it was found (the loader merges these)."""
    path = OUT / "articles.jsonl"
    return {r["doc_id"]: r for r in iter_jsonl(path)} if path.is_file() else {}


def last_verdicts() -> dict[str, dict]:
    path = OUT / "log.jsonl"
    return {r["doc_id"]: r for r in iter_jsonl(path)} if path.is_file() else {}


def web_attempts() -> dict[str, int]:
    path, out = OUT / "log.jsonl", defaultdict(int)
    if path.is_file():
        for r in iter_jsonl(path):
            if r["source"] != "forecast_news":
                out[r["doc_id"]] += 1
    return out


def _record(entry: dict, found: dict | None, lock: threading.Lock) -> None:
    with lock:
        if found is not None:
            append_jsonl(OUT / "articles.jsonl", {"doc_id": entry["doc_id"], **found})
        append_jsonl(OUT / "log.jsonl", entry)


def _days_from(published: str | None, stamp: str | None) -> int | None:
    if not published or not stamp:
        return None
    try:
        return (date(int(stamp[:4]), int(stamp[4:6]), int(stamp[6:8])) - date.fromisoformat(published)).days
    except ValueError:
        return None


# ── source 0: our own forecast-news download (no network) ───────────────────────────
def from_forecast_news(docs: list[Doc], opts: dict) -> dict:
    """Look the documents up by URL in the forecast-news days around their publication date
    ([published - days_before, published + days_after]). Only accepted pages are logged; which
    documents were looked up against which days is kept in ``forecast_news_lookup.json``."""
    import pyarrow.parquet as pq

    from dataset_creation.corpora import forecast_news
    from dataset_creation.corpora.store import url_key
    from utils.progress import StepBar, say

    done = recovered()
    have = set(forecast_news.local_days())
    sig = f"{len(have)}:{min(have, default='')}:{max(have, default='')}:{opts['fn_days_before']}:{opts['fn_days_after']}"
    memo_path = OUT / "forecast_news_lookup.json"
    memo = json.loads(memo_path.read_text()) if memo_path.is_file() else {}
    seen = set(memo.get("docs", [])) if memo.get("days") == sig else set()
    by_day: dict[str, dict[str, list[Doc]]] = defaultdict(lambda: defaultdict(list))
    looked_up = set()
    for d in docs:
        if d.doc_id in done or d.doc_id in seen or not d.published or is_filing(d.url):
            continue
        p = date.fromisoformat(d.published)
        keys = {url_key(v) for v in web.url_variants(web.original_url(d.url)[0])} - {None}
        for n in range(-opts["fn_days_before"], opts["fn_days_after"] + 1):
            day = (p + timedelta(n)).isoformat()
            if day in have:
                for k in keys:
                    by_day[day][k].append(d)
        looked_up.add(d.doc_id)
    if not by_day:
        say(f"[reform forecast-news lookup] nothing to look up ({len(looked_up)} documents have no downloaded day)")
        _save_memo(memo_path, sig, seen | looked_up)
        return {"documents_looked_up": len(looked_up), "days": 0}
    say(f"[reform forecast-news lookup] {len(looked_up)} documents, {len(by_day)} days to scan")
    lock, counts = threading.Lock(), Counter()
    bar = StepBar(len(by_day), "[reform forecast-news lookup] days", unit="day", report_every=0.1)
    for day in sorted(by_day):
        wanted = by_day[day]
        for path in sorted(forecast_news.day_dir(day).glob("articles_b*.parquet")):
            urls = pq.read_table(path, columns=["url"]).column("url").to_pylist()
            rows = [i for i, u in enumerate(urls) if u and url_key(u) in wanted]
            if not rows:
                continue
            for row in pq.read_table(path, columns=["url", "title", "content"]).take(rows).to_pylist():
                for d in wanted[url_key(row["url"])]:
                    counts["url_matches"] += 1
                    if d.doc_id in done:
                        continue
                    text = (row["content"] or "").strip()
                    verdict, score = judge(d, row["title"] or "", text, opts)
                    if verdict != ACCEPTED:
                        counts[f"rejected_{verdict}"] += 1
                        continue
                    found = {"text": text, "page_title": row["title"] or "", "method": "forecast_news",
                             "capture": day, "title_match": score}
                    entry = {"doc_id": d.doc_id, "verdict": verdict, "source": "forecast_news", "method": "forecast_news",
                             "capture": day, "days_from_published": _days_from(d.published, day.replace("-", "")),
                             "title_match": score, "words": len(text.split()), "tried": [f"forecast_news:{day}"]}
                    _record(entry, found, lock)
                    done[d.doc_id] = found
                    counts["accepted"] += 1
        bar.note = f"URL matches {counts['url_matches']}, accepted {counts['accepted']}"
        bar.update()
    bar.close()
    _save_memo(memo_path, sig, seen | looked_up)
    return {"documents_looked_up": len(looked_up), "days": len(by_day), **counts}


def _save_memo(path, sig: str, ids: set[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"days": sig, "docs": sorted(ids)}))


# ── source 1: SEC filings ───────────────────────────────────────────────────────────
_FORM = re.compile(r"\b(10-K|10-Q|8-K|20-F|40-F|6-K|S-1)\b", re.I)


def primary_document(index_page: str, base: str, form: str | None) -> str | None:
    """The URL of the filing's primary document, from its index page (table "Document Format Files")."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(index_page, "html.parser")
    table = soup.find("table", attrs={"summary": "Document Format Files"}) or soup.find("table", class_="tableFile")
    if table is None:
        return None
    rows = []
    for tr in table.find_all("tr")[1:]:
        cells = tr.find_all("td")
        link = tr.find("a", href=True)
        if len(cells) >= 4 and link:
            href = link["href"].replace("/ix?doc=", "")
            rows.append((cells[3].get_text(strip=True).upper(), urljoin(base, href)))
    rows = [(t, u) for t, u in rows if u.lower().endswith((".htm", ".html", ".txt"))]
    if not rows:
        return None
    if form:
        for t, u in rows:
            if t == form.upper():
                return u
    return rows[0][1]


def _filing_page(session, url: str, published: str | None, sec_session, sec_throttle, throttle, tried: list,
                 extended: bool) -> tuple[str | None, str | None, bool]:
    """(page HTML or None, where it came from, whether a failure was transient)."""
    if sec_session is not None:
        r, status = web.fetch(sec_session, url, sec_throttle, tries=4)
        tried.append(f"sec:{status}")
        if r is not None and r.text:
            return r.text, "sec", False
    rows, answered = web.cdx(session, throttle, url, tries=6 if extended else 4)
    transient = not answered
    for stamp in reversed(rows[-(4 if extended else 2):]):   # filings do not change: latest first
        r, status = web.fetch(session, web.capture_url(stamp, url), throttle, tries=3)
        tried.append(f"wayback:{stamp}:{status}")
        transient |= status == "error"
        if r is not None and r.text:
            return r.text, f"wayback:{stamp}", False
    if not rows:
        tried.append("wayback:no_capture")
    return None, None, transient


def filing_one(session, throttle, sec_session, sec_throttle, doc: Doc, opts: dict, extended: bool):
    tried: list[str] = []
    m = _FORM.search(doc.title or "")
    form = m.group(1).upper() if m else None
    index, where, transient = _filing_page(session, doc.url, doc.published, sec_session, sec_throttle, throttle,
                                           tried, extended)
    found, verdict, words = None, "", 0
    if index is None:
        verdict = "lookup_failed" if transient else "no_capture"
    else:
        target = primary_document(index, doc.url, form)
        if target is None:
            verdict = "parse_error"
            tried.append("index:no_primary_document")
        else:
            page, where2, transient = _filing_page(session, target, doc.published, sec_session, sec_throttle,
                                                   throttle, tried, extended)
            if page is None:
                verdict = "lookup_failed" if transient else "no_capture"
            else:
                _, text = extract_html(page, whole=True)
                words = len(text.split())
                verdict = ACCEPTED if words >= opts["min_words"] else "too_short"
                if verdict == ACCEPTED:
                    found = {"text": text, "page_title": doc.title, "method": f"filing:{where2}",
                             "capture": where2.split(":", 1)[1] if ":" in where2 else None, "title_match": None,
                             "primary_document": target}
    entry = {"doc_id": doc.doc_id, "verdict": verdict, "source": "filing",
             "method": found["method"] if found else None, "capture": found["capture"] if found else None,
             "days_from_published": None, "title_match": None, "words": words, "tried": tried, "extended": extended}
    return entry, found


# ── source 2: Wayback captures, then the live page ──────────────────────────────────
_RANK = {"title_mismatch": 2, "too_short": 1}


def page_one(session, throttle, doc: Doc, opts: dict, extended: bool, status=None):
    url, embedded = web.original_url(doc.url)
    stamps: list[tuple[str, str]] = [(embedded, url)] if embedded else []
    transient, tried = False, []
    limit = opts["max_captures"] * (3 if extended else 1)
    variants = web.url_variants(url, extended)
    for k, variant in enumerate(variants, 1):
        if status:
            status(f"index lookup {k}/{len(variants)}")
        rows, answered = web.cdx(session, throttle, variant, tries=6 if extended else 4)
        transient |= not answered
        known = {t for t, _ in stamps}
        stamps += [(t, variant) for t in web.order(rows, doc.published, limit, spread=extended) if t not in known]
        if rows and not extended:
            break
    if not stamps:
        for variant in variants:
            stamp, failed = web.available(session, throttle, variant, doc.published)
            transient |= failed
            if stamp:
                stamps.append((stamp, variant))
                break
    sources = [(f"wayback:{t}", web.capture_url(t, u), throttle, t) for t, u in stamps[:limit + 2]]
    if opts["live"]:
        sources.append(("live", url, None, None))
    best: tuple[str, float | None, int] = ("", None, 0)
    found = None
    gone = 0
    for k, (name, target, th, stamp) in enumerate(sources, 1):
        if status:
            status(f"{name} ({k}/{len(sources)})")
        if th is None:
            r, fetched = web.fetch(session, target, None, tries=3 if extended else 1, timeout=40 if extended else 20,
                                   headers={"User-Agent": web.BROWSER_AGENT})
        else:
            r, fetched = web.fetch(session, target, th, tries=4 if extended else 3, timeout=60 if extended else 40)
        if r is None or not r.content:
            tried.append(f"{name}:{fetched}")
            gone += fetched == "gone"
            transient |= th is not None and fetched == "error"
            continue
        try:
            page_title, text = extract(r)
        except Exception as e:  # a page the parser cannot handle must not stop the run
            tried.append(f"{name}:parse_error:{type(e).__name__}")
            transient = True
            continue
        verdict, score = judge(doc, page_title, text, opts)
        tried.append(f"{name}:{verdict}")
        if verdict == ACCEPTED:
            found = {"text": text, "page_title": page_title, "method": "wayback" if stamp else "live",
                     "capture": stamp, "title_match": score}
            best = (verdict, score, len(text.split()))
            break
        if _RANK[verdict] > _RANK.get(best[0], 0):   # report the closest miss
            best = (verdict, score, len(text.split()))
    verdict = best[0] or ("lookup_failed" if transient else "gone" if sources and gone == len(sources)
                          else "no_capture")
    entry = {"doc_id": doc.doc_id, "verdict": verdict, "source": "web",
             "method": found["method"] if found else None, "capture": found["capture"] if found else None,
             "days_from_published": _days_from(doc.published, found["capture"]) if found else None,
             "title_match": best[1], "words": best[2], "tried": tried, "extended": extended}
    return entry, found


# ── a pass ──────────────────────────────────────────────────────────────────────────
def run(docs: list[Doc], opts: dict, retry: bool = False, label: str = "reform recover",
        deadline: float | None = None) -> dict:
    """One pass. First pass: the documents never tried on the web. Retry pass: those whose last
    attempt failed, with fewer than ``max_attempts`` web attempts (one for ``hard_hosts``), with
    the extended search. Documents not started by ``deadline`` are left for the next run."""
    import requests

    from utils.progress import WorkerBars, say

    done, last, attempts = recovered(), last_verdicts(), web_attempts()
    todo, skipped = [], Counter()
    for d in docs:
        n = attempts.get(d.doc_id, 0)
        cap = 1 if _on(host(d.url), opts["hard_hosts"]) else opts["max_attempts"]
        if d.doc_id in done:
            skipped["recovered"] += 1
        elif not retry:
            if n:
                skipped["already_tried"] += 1
            else:
                todo.append(d)
        elif not n:
            skipped["never_tried"] += 1
        elif n >= cap:
            skipped["max_attempts"] += 1
        elif last[d.doc_id]["verdict"] in FAILED:
            todo.append(d)
        else:
            skipped[f"last:{last[d.doc_id]['verdict']}"] += 1
    say(f"[{label}] {len(todo)} documents to do; skipped {dict(skipped)}")
    if not todo:
        return {"todo": 0, "skipped": dict(skipped), "verdicts": {}, "out_of_time": 0}

    ua = opts.get("sec_user_agent") or os.environ.get("CAF_SEC_USER_AGENT")
    throttle, sec_throttle = web.Throttle(opts["interval"]), web.Throttle(0.15)   # SEC allows 10 requests/s
    lock, local = threading.Lock(), threading.local()
    slots = iter(range(opts["workers"]))
    bars = WorkerBars(len(todo), label, opts["workers"], quiet_report=300)

    def work(d: Doc) -> dict | None:
        if deadline is not None and time.monotonic() > deadline:
            return None
        if not hasattr(local, "session"):
            local.session = requests.Session()
            local.session.headers["User-Agent"] = web.USER_AGENT
            local.sec = None
            if ua:
                local.sec = requests.Session()
                local.sec.headers["User-Agent"] = ua
            with lock:
                local.slot = next(slots)
        slot = local.slot
        if is_filing(d.url):
            bars.status(slot, f"{d.doc_id[:40]}: filing")
            entry, found = filing_one(local.session, throttle, local.sec, sec_throttle, d, opts, extended=retry)
        else:
            entry, found = page_one(local.session, throttle, d, opts, extended=retry,
                                    status=lambda text: bars.status(slot, f"{d.doc_id[:40]}: {text}"))
        _record(entry, found, lock)
        bars.done(slot, d.doc_id[:40], f"{entry['verdict']} ({entry['words']} words)", ok=found is not None)
        return entry

    counts, out_of_time = Counter(), 0
    try:
        with ThreadPoolExecutor(opts["workers"]) as pool:
            for future in as_completed([pool.submit(work, d) for d in todo]):
                entry = future.result()
                if entry is None:
                    out_of_time += 1
                else:
                    counts[entry["verdict"]] += 1
    finally:
        bars.close()
    say(f"[{label}] pass done: {len(todo) - out_of_time} documents, {dict(counts)}"
        + (f"; {out_of_time} left for the next run (time budget)" if out_of_time else ""))
    return {"todo": len(todo), "skipped": dict(skipped), "verdicts": dict(counts), "out_of_time": out_of_time}


def report(doc_ids: list[str]) -> dict:
    """How far the recovery of these documents is."""
    done, last = recovered(), last_verdicts()
    mine = [last[i] for i in doc_ids if i in last]
    methods = Counter(done[i]["method"].split(":")[0] for i in doc_ids if i in done)
    words = sorted(len(done[i]["text"].split()) for i in doc_ids if i in done)
    return {"documents": len(doc_ids), "tried": len(mine),
            "recovered": sum(i in done for i in doc_ids),
            "recovered_pct": round(100 * sum(i in done for i in doc_ids) / len(doc_ids), 1) if doc_ids else None,
            "by_method": dict(methods.most_common()),
            "median_words": words[len(words) // 2] if words else None,
            "last_verdicts": dict(Counter(e["verdict"] for e in mine).most_common())}


def main() -> None:
    """The state of the recovery, readable while stage source runs.

    python -m dataset_creation.datasets.reform.recover --report
    The recovery itself runs inside stage source (datasets.reform.source.complete)."""
    import argparse

    from utils.paths import DatasetPaths

    ap = argparse.ArgumentParser(prog="python -m dataset_creation.datasets.reform.recover", description=main.__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", action="store_true", required=True, help="print the state of the recovery")
    ap.parse_args()
    roles: dict[str, str] = {}
    for case in iter_jsonl(DatasetPaths("reform").stage_file("source")):
        for ref in case["docs"]:
            roles.setdefault(ref["doc_id"], ref["role"])
    tried = set(last_verdicts()) | set(recovered())
    out = {role: report([i for i, r in roles.items() if r == role and i in tried]) for role in sorted(set(roles.values()))}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
