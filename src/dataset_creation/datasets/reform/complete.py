"""Stage source, step complete, for ReFoRM: the text of the documents the release names by URL only.

Which documents: those without text that have a URL, except hosts listed in ``skip_hosts``
(by default FRED: a series page is a live data page, not a text; the value is in
``intermediate.resolution``). In the release that is the SEC filings that resolve questions
and the evidence the hindsight graphs of the ``memory`` split cite. The search snippets of
the ``test`` split keep their snippet text and are not touched.

``fetch``, in order:
  1. the forecast-news lookup (no network): the article found by URL on the days around its
     publication date;
  2. a first pass over every document: an SEC filing from sec.gov or Wayback (``filings.py``);
     any other page from the Wayback captures nearest the publication date (CDX index; the
     availability API when the index has none), then the live page;
  3. retry passes over the failed documents with the extended search (more captures spread over
     the archive's history, URL variants, more patience), at most ``max_attempts`` web attempts
     per document and one for ``hard_hosts`` (paywalls, login walls). A retry pass that recovers
     nothing ends the retries.

A page is accepted (``verified``) by ``extract.judge``. Otherwise the attempt's verdict says why:
``title_mismatch``, ``too_short``, ``no_capture`` (none found), ``gone`` (every source answered
403/404/410), ``lookup_failed`` (the index or a page kept failing: worth retrying).

Results go to data_raw/reform/recovered/: ``articles.jsonl`` (the accepted text per document)
and ``log.jsonl`` (one line per attempt). Both are appended, so a run can be stopped and resumed;
a document accepted once is not tried again, and a run after a complete one takes seconds.

``apply`` puts what was recovered so far into the loaded documents (``meta.recovery``: verdict,
method, capture, title match), whether or not ``fetch`` ran.
"""

import os
from collections import Counter, defaultdict
from datetime import date, timedelta

from dataset_creation.datasets.reform import OUT
from dataset_creation.datasets.reform.extract import ACCEPTED, extract, judge
from dataset_creation.datasets.reform.filings import filing_one, host, is_filing
from dataset_creation.pipeline import console
from dataset_creation.recovery import lookup, web
from dataset_creation.recovery.passes import Budget, run_pass
from dataset_creation.recovery.state import Store
from dataset_creation.schema import Case, Doc

# Overridden by the config's datasets.reform.source.complete.
DEFAULTS = {
    "enabled": True,           # false: fetch nothing; what was recovered before is still applied
    "skip_hosts": ["fred.stlouisfed.org"],   # data series pages: no text to recover
    "hard_hosts": ["linkedin.com", "statista.com", "haver.com", "ycharts.com"],   # one web attempt only
    "forecast_news": True,     # first look the documents up in our forecast-news download (no network)
    "fn_days_before": 3,       # ... on the days [published - before, published + after]
    "fn_days_after": 14,
    "sec_user_agent": None,    # contact user agent for sec.gov ("Name email"); else CAF_SEC_USER_AGENT;
                               # unset: filings come from Wayback captures
    "workers": 4,
    "interval": 0.7,           # seconds between two Wayback requests, across workers
    "max_captures": 3,         # Wayback captures per document (three times as many on a retry)
    "live": True,              # also try the live page
    "retry_passes": 2,         # after the first pass; stop when a pass recovers nothing
    "max_attempts": 3,         # web attempts per document at most
    "min_words": 80,           # an accepted page has at least this many words ...
    "min_title_match": 0.6,    # ... and this share of the document title's words (when it has a title)
    "max_hours": 4,            # time budget; null = none
}
FAILED = ("lookup_failed", "no_capture", "title_mismatch", "too_short", "gone", "parse_error")
STORE = Store(OUT, "doc_id")


# ── which documents ─────────────────────────────────────────────────────────────────
def _on(h: str, hosts) -> bool:
    return any(h == x or h.endswith("." + x) for x in hosts)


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


def _record(entry: dict, found: dict | None) -> None:
    STORE.record(entry, {"doc_id": entry["doc_id"], **found} if found is not None else None)


def _days_from(published: str | None, stamp: str | None) -> int | None:
    if not published or not stamp:
        return None
    try:
        return (date(int(stamp[:4]), int(stamp[4:6]), int(stamp[6:8])) - date.fromisoformat(published)).days
    except ValueError:
        return None


# ── the forecast-news lookup (no network) ───────────────────────────────────────────
def from_forecast_news(docs: list[Doc], opts: dict) -> dict:
    """Look the documents up by URL in the forecast-news days around their publication date
    ([published - fn_days_before, published + fn_days_after]). Only accepted pages are logged."""
    from dataset_creation.corpora import forecast_news

    done = STORE.articles()
    have = set(forecast_news.local_days())
    signature = f"{len(have)}:{min(have, default='')}:{max(have, default='')}:{opts['fn_days_before']}:{opts['fn_days_after']}"
    memo = lookup.Memo(OUT / "forecast_news_lookup.json", "docs")
    seen = memo.seen(signature)
    wanted: dict[str, dict[str, list[Doc]]] = defaultdict(lambda: defaultdict(list))
    looked_up = set()
    for d in docs:
        if d.doc_id in done or d.doc_id in seen or not d.published or is_filing(d.url):
            continue
        p = date.fromisoformat(d.published)
        keys = lookup.keys_of(d.url)
        for n in range(-opts["fn_days_before"], opts["fn_days_after"] + 1):
            day = (p + timedelta(n)).isoformat()
            if day in have:
                for k in keys:
                    wanted[day][k].append(d)
        looked_up.add(d.doc_id)
    if not wanted:
        console.detail("forecast-news lookup: nothing new (every document was looked up against these days)")
        memo.save(signature, seen | looked_up)
        return {"documents_looked_up": len(looked_up), "days": 0}
    console.detail(f"forecast-news lookup: {len(looked_up)} documents, {len(wanted)} days to scan")
    counts: Counter = Counter()

    def on_match(d: Doc, row: dict, day: str) -> None:
        counts["url_matches"] += 1
        if d.doc_id in done:
            return
        text = (row["content"] or "").strip()
        verdict, score = judge(d, row["title"] or "", text, opts)
        if verdict != ACCEPTED:
            counts[f"rejected_{verdict}"] += 1
            return
        found = {"text": text, "page_title": row["title"] or "", "method": "forecast_news",
                 "capture": day, "title_match": score}
        _record({"doc_id": d.doc_id, "verdict": verdict, "source": "forecast_news", "method": "forecast_news",
                 "capture": day, "days_from_published": _days_from(d.published, day.replace("-", "")),
                 "title_match": score, "words": len(text.split()), "tried": [f"forecast_news:{day}"]}, found)
        done[d.doc_id] = found
        counts["accepted"] += 1

    lookup.scan(wanted, on_match, "forecast-news lookup",
                lambda: f"URL matches {counts['url_matches']}, accepted {counts['accepted']}")
    memo.save(signature, seen | looked_up)
    return {"documents_looked_up": len(looked_up), "days": len(wanted), **counts}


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


# ── a pass over the web ─────────────────────────────────────────────────────────────
def one_pass(docs: list[Doc], opts: dict, *, retry: bool, label: str, budget: Budget) -> dict:
    """First pass: the documents never tried on the web. Retry pass: those whose last attempt
    failed, with fewer than ``max_attempts`` web attempts (one for ``hard_hosts``), with the
    extended search."""
    done, last, attempts = STORE.articles(), STORE.last(), STORE.web_attempts()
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
    console.detail(f"{label}: {len(todo)} documents to do; skipped {dict(skipped)}")
    ua = opts.get("sec_user_agent") or os.environ.get("CAF_SEC_USER_AGENT")
    throttle, sec_throttle = web.Throttle(opts["interval"]), web.Throttle(0.15)   # SEC allows 10 requests/s

    def setup(local) -> None:
        import requests

        local.sec = None
        if ua:
            local.sec = requests.Session()
            local.sec.headers["User-Agent"] = ua

    def attempt(d: Doc, local, status):
        if is_filing(d.url):
            status(f"{d.doc_id[:40]}: filing")
            entry, found = filing_one(local.session, throttle, local.sec, sec_throttle, d, opts, extended=retry)
        else:
            entry, found = page_one(local.session, throttle, d, opts, extended=retry,
                                    status=lambda text: status(f"{d.doc_id[:40]}: {text}"))
        _record(entry, found)
        return entry, found is not None, d.doc_id[:40], f"{entry['verdict']} ({entry['words']} words)"

    entries, out_of_time = run_pass(
        todo, attempt, label=label, workers=opts["workers"], budget=budget, setup=setup,
        note=lambda es: f"verified {sum(e['verdict'] == ACCEPTED for e in es)}")
    counts = Counter(e["verdict"] for e in entries)
    if todo:
        console.detail(f"{label}: done, {dict(counts)}"
                       + (f"; {out_of_time} left for the next run (time budget)" if out_of_time else ""))
    return {"todo": len(todo), "skipped": dict(skipped), "verdicts": dict(counts), "out_of_time": out_of_time}


# ── the step ────────────────────────────────────────────────────────────────────────
def _roles(cases: list[Case]) -> dict[str, str]:
    role: dict[str, str] = {}
    for c in cases:
        for ref in c.docs:
            role.setdefault(ref.doc_id, ref.role)
    return role


def _wanted(cases: list[Case], docs: list[Doc], skip_hosts) -> tuple[list[Doc], Counter]:
    """The documents of these cases to recover or already recovered, and those left out."""
    role, done = _roles(cases), STORE.articles()
    mine = [d for d in docs if d.doc_id in role]
    todo, left = targets([d for d in mine if d.doc_id not in done], skip_hosts)
    return todo + [d for d in mine if d.doc_id in done], left


def fetch(cases: list[Case], docs: list[Doc], opts: dict, budget: Budget, online: bool) -> dict:
    """Everything that fetches; returns its metrics (for the funnel). ``finished`` false means
    the time budget ran out or there is no internet: run stage source again to continue."""
    todo, _ = _wanted(cases, docs, opts["skip_hosts"])
    out: dict = {"sec": "sec.gov" if (opts["sec_user_agent"] or os.environ.get("CAF_SEC_USER_AGENT")) else "wayback"}
    console.detail(f"{len(todo)} documents named by URL only; filings from {out['sec']}")
    finished = True
    if opts["forecast_news"]:
        out["forecast_news"] = from_forecast_news(todo, opts)
    if online:
        passes = out["passes"] = [{"pass": "first", **one_pass(todo, opts, retry=False, label="first pass", budget=budget)}]
        finished &= not passes[-1]["out_of_time"]
        for n in range(1, opts["retry_passes"] + 1):
            if budget.over():
                finished = False
                break
            r = one_pass(todo, opts, retry=True, label=f"retry {n}", budget=budget)
            passes.append({"pass": f"retry {n}", **r})
            finished &= not r["out_of_time"]
            if not r["todo"] or not r["verdicts"].get(ACCEPTED):
                break
    else:
        finished = False
    out["finished"] = finished
    return out


def apply(cases: list[Case], docs: list[Doc]) -> None:
    """What was recovered so far, into the loaded documents; and the last verdict of every document tried."""
    by_id, texts = {d.doc_id: d for d in docs}, STORE.articles()
    for doc_id, entry in STORE.last().items():
        doc = by_id.get(doc_id)
        if doc is None:
            continue
        found = texts.get(doc_id)
        if found is not None:
            doc.text = found["text"]
        doc.meta["recovery"] = {"verdict": ACCEPTED if found else entry["verdict"],
                                **({k: found.get(k) for k in ("method", "capture", "title_match", "page_title")}
                                   if found else {})}


def _report(doc_ids: list[str], done: dict, last: dict) -> dict:
    mine = [last[i] for i in doc_ids if i in last]
    methods = Counter(done[i]["method"].split(":")[0] for i in doc_ids if i in done)
    words = sorted(len(done[i]["text"].split()) for i in doc_ids if i in done)
    return {"documents": len(doc_ids), "tried": len(mine),
            "recovered": sum(i in done for i in doc_ids),
            "recovered_pct": round(100 * sum(i in done for i in doc_ids) / len(doc_ids), 1) if doc_ids else None,
            "by_method": dict(methods.most_common()),
            "median_words": words[len(words) // 2] if words else None,
            "last_verdicts": dict(Counter(e["verdict"] for e in mine).most_common())}


def report(cases: list[Case], docs: list[Doc], opts: dict) -> dict:
    """How far the recovery is: all, the outcome documents, the evidence (for the funnel)."""
    todo, left = _wanted(cases, docs, opts["skip_hosts"])
    role, done, last = _roles(cases), STORE.articles(), STORE.last()
    groups = {"outcome": [d.doc_id for d in todo if role[d.doc_id] == "outcome"],
              "evidence": [d.doc_id for d in todo if role[d.doc_id] != "outcome"],
              "all": [d.doc_id for d in todo]}
    return {"documents": len(todo), "left_out": dict(left),
            "recovered": {g: _report(ids, done, last) for g, ids in groups.items()}}


def summary(metrics: dict) -> str:
    r = metrics["recovered"]
    left = sum(metrics["left_out"].values())
    return (f"{r['all']['recovered']}/{r['all']['documents']} documents named by URL have text "
            f"(outcome {r['outcome']['recovered']}/{r['outcome']['documents']})"
            + (f"; {left} left out ({', '.join(metrics['left_out'])})" if left else ""))
