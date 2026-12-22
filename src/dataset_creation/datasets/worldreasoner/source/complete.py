"""Stage source, step complete, for WorldReasoner: the article text and the Polymarket wording.

The release gives, per article, the URL, the publication date and hashes of the text spans its
authors kept. ``fetch`` gets the pages again and keeps a span only when its hash matches
(``spans.py``). In order:

  1. the wording of the Polymarket questions and the daily prices of their outcomes (``polymarket.py``);
  2. the forecast-news lookup (no network): the article found by URL in our download, its
     title + content verified like a page;
  3. a first pass over the supporting articles, then over the pools: the capture the authors
     pinned, else Wayback captures of the URL nearest the publication date (CDX index; the
     availability API when the index has none), last the live page (a browser's user agent);
  4. retry passes with the extended search (more captures spread over the archive's history, URL
     variants: trailing slash, AMP, mobile host; more patience) over the articles that failed
     (``lookup_failed``: the index or a capture kept failing, ``no_capture``, ``mismatch``), up to
     ``max_attempts`` web attempts each. An article recovered under ``partial_below`` % of its
     text is retried ``partial_retries`` times only: such a retry costs as much as any other and
     almost never adds a span. A retry pass that gains nothing ends the retries of its role.

Attempts add up: each starts from the spans earlier attempts verified, and only adds. Results go
to data_raw/worldreasoner/recovered/: ``articles.jsonl`` (article id, recovered text and the
verified spans by index; the last entry of an article holds all it has) and ``log.jsonl`` (one
line per attempt: verdict, coverage so far, spans gained, sources tried). Both are appended, so
a run can be stopped and resumed, and a run after a complete one takes seconds.

``apply`` puts what was recovered so far into the loaded cases and documents
(``meta.recovery``: verdict and coverage), whether or not ``fetch`` ran.
"""

import gzip
import json
from collections import Counter, defaultdict

from dataset_creation.corpora import lookup
from dataset_creation.datasets.worldreasoner import OUT, RAW
from dataset_creation.datasets.worldreasoner.source import polymarket
from dataset_creation.datasets.worldreasoner.source.spans import coverage_pct, prior_spans, try_page, verify
from dataset_creation.schema import Case, Doc
from dataset_creation.stages.source.recovery import wayback
from dataset_creation.stages.source.recovery.passes import Budget, run_pass
from dataset_creation.stages.source.recovery.state import Store
from utils import console
from utils import web
from utils.io import iter_jsonl
from utils.web import BROWSER_AGENT, Throttle, original_url

# Overridden by the config's datasets.worldreasoner.source.complete.
DEFAULTS = {
    "enabled": True,           # false: fetch nothing; what was recovered before is still applied
    "markets": True,           # the wording of the 88 Polymarket questions (minutes)
    "articles": "all",         # none | supporting | all (supporting + the pools)
    "forecast_news": True,     # first look the articles up in our forecast-news download (no network)
    "workers": 4,
    "interval": 0.7,           # seconds between two Wayback requests, across workers
    "retry_passes": 3,         # per role, after every first pass; stop when a pass gains nothing
    "max_attempts": 4,         # web attempts per article at most
    "partial_below": 90.0,     # an article recovered under this % of its text is "partial" ...
    "partial_retries": 1,      # ... and gets this many retries (they rarely gain anything); failed ones get all
    "live": True,              # also try the live page
}
RECOVERED = ("exact", "span_recovered")
FAILED = ("lookup_failed", "no_capture", "mismatch")
STORE = Store(OUT, "article_id")


# ── one article: captures, then the live page ───────────────────────────────────────
def fetch_one(session, throttle: Throttle, manifest: dict, spans: list[dict], pin: dict | None,
                  max_captures: int = 4, live: bool = True, have: dict[int, str] | None = None,
                  extended: bool = False, status=None) -> tuple[dict, dict[int, str]]:
    """(log entry, spans verified) for one article, starting from the spans ``have`` verified by
    earlier attempts: an attempt only adds spans, never loses them.

    Verdicts: ``exact``, ``span_recovered`` (some spans), and when no span is verified:
    ``lookup_failed`` (the Wayback index or a capture kept failing: worth retrying),
    ``no_capture`` (no capture found), ``mismatch`` (captures fetched, no span matched)."""
    have = dict(have or {})
    start, tried, verdict = len(have), [], ""
    stamps, how, transient = wayback.find_captures(session, throttle, manifest["url"], manifest.get("published_date"),
                                               max_captures, extended, pinned=(pin or {}).get("timestamp"), status=status)
    sources = [(f"wayback:{t}", wayback.capture_url(t, u), throttle) for t, u in stamps]
    if live:
        sources.append(("live", original_url(manifest["url"])[0], None))
    for k, (name, target, th) in enumerate(sources, 1):
        if status:
            status(f"{'live page' if th is None else 'capture ' + name.split(':', 1)[1]} ({k}/{len(sources)})")
        if th is None:   # the live page: a browser's user agent; more patience on a retry
            r, fetched = web.fetch(session, target, None, tries=3 if extended else 1, timeout=40 if extended else 20,
                               headers={"User-Agent": BROWSER_AGENT})
        else:
            r, fetched = web.fetch(session, target, th, tries=4 if extended else 3, timeout=60 if extended else 40)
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


# ── the release, and what earlier attempts recovered ────────────────────────────────
def load_release() -> tuple[dict, dict, dict]:
    """article id -> manifest row, spans, authors' pin."""
    with gzip.open(RAW / "rehydration" / "copyright_safe_rehydration_manifest.jsonl.gz", "rt", encoding="utf-8") as f:
        manifest = {r["article_id"]: r for r in map(json.loads, f)}
    with gzip.open(RAW / "rehydration" / "copyright_safe_span_hashes.jsonl.gz", "rt", encoding="utf-8") as f:
        spans = {r["article_id"]: r["spans"] for r in map(json.loads, f)}
    pins = {p["article_id"]: p.get("pin") for p in iter_jsonl(RAW / "rehydration" / "wayback_pins.jsonl")}
    return manifest, spans, pins


def _record(entry: dict, have: dict[int, str]) -> None:
    """The attempt, and the article's spans so far when it gained any."""
    STORE.record(entry, {"article_id": entry["article_id"], "text": "\n\n".join(have[i] for i in sorted(have)),
                         "spans": {str(i): have[i] for i in sorted(have)}} if entry.get("new_spans") else None)


def _complete(entry: dict | None) -> bool:
    return entry is not None and (entry["verdict"] == "exact" or entry["char_coverage_pct"] >= 100)


# ── the forecast-news lookup (no network) ───────────────────────────────────────────
def from_forecast_news(article_ids: list[str], release: tuple[dict, dict, dict]) -> dict:
    """Look the articles up by URL in every downloaded forecast-news day and verify their spans
    against its text (title + content). Only articles that gain spans are logged."""
    from dataset_creation.corpora import forecast_news

    manifest, spans, _ = release
    latest, last = STORE.articles(), STORE.last()
    days = forecast_news.local_days()
    signature = f"{len(days)}:{days[0] if days else ''}:{days[-1] if days else ''}"
    memo = lookup.Memo(OUT / "forecast_news_lookup.json", "articles")
    seen = memo.seen(signature)
    wanted: dict[str, list[str]] = defaultdict(list)
    for a in dict.fromkeys(article_ids):
        if a not in manifest or a not in spans or a in seen or _complete(last.get(a)):
            continue
        for k in lookup.keys_of(manifest[a]["url"]):
            wanted[k].append(a)
    looked_up = {a for v in wanted.values() for a in v}
    if not looked_up:
        console.detail(f"forecast-news lookup: nothing new (every article was looked up against these {len(days)} days)")
        return {"articles_looked_up": 0}
    console.detail(f"forecast-news lookup: {len(looked_up)} articles, {len(days)} days to scan")
    counts: dict[str, int] = defaultdict(int)

    def on_match(a: str, row: dict, day: str) -> None:
        counts["url_matches"] += 1
        have = prior_spans(latest.get(a))
        start, verdict = len(have), ""
        for text in (f"# {row['title'] or ''}\n\n{row['content'] or ''}", row["content"] or ""):
            verdict = verify(text, manifest[a], spans[a], have) or verdict
        if len(have) == start and verdict != "exact":
            return
        _record({"article_id": a, "verdict": verdict or "span_recovered", "spans_total": len(spans[a]),
                 "spans_verified": len(have), "char_coverage_pct": coverage_pct(spans[a], have),
                 "new_spans": len(have) - start, "captures_found_by": "forecast_news",
                 "tried": [f"forecast_news:{day}:+{len(have) - start}"], "source": "forecast_news"}, have)
        latest[a] = {"article_id": a, "spans": {str(i): t for i, t in have.items()}}
        counts["improved"] += 1

    lookup.scan({day: wanted for day in days}, on_match, "forecast-news lookup",
                lambda: f"URL matches {counts['url_matches']}, articles improved {counts['improved']}")
    memo.save(signature, seen | looked_up)
    return {"articles_looked_up": len(looked_up), **counts}


# ── a pass over the web ─────────────────────────────────────────────────────────────
def one_pass(article_ids: list[str], opts: dict, release: tuple[dict, dict, dict], *, retry: bool, label: str,
             budget: Budget) -> dict:
    """First pass (``retry`` false): the articles never tried on the web, unless already complete.
    Retry pass, with the extended search: those whose last attempt failed (``FAILED``), with fewer
    than ``max_attempts`` web attempts; and those recovered under ``partial_below`` % of the
    text, with fewer than ``partial_retries`` retries so far."""
    manifest, spans, pins = release
    last, attempts, latest = STORE.last(), STORE.web_attempts(), STORE.articles()
    retries = STORE.web_attempts(extended=True)
    todo, skipped = [], defaultdict(int)
    for a in dict.fromkeys(article_ids):
        e = last.get(a)
        if a not in manifest or a not in spans:
            skipped["not_in_manifest"] += 1
        elif _complete(e):
            skipped["complete"] += 1
        elif not retry:
            if attempts.get(a):
                skipped["already_tried"] += 1
            else:
                todo.append(a)
        elif not attempts.get(a):
            skipped["never_tried"] += 1
        elif attempts[a] >= opts["max_attempts"]:
            skipped["max_attempts"] += 1
        elif e["verdict"] in FAILED:
            todo.append(a)
        elif e["char_coverage_pct"] >= opts["partial_below"]:
            skipped["good_enough"] += 1
        elif retries.get(a, 0) >= opts["partial_retries"]:
            skipped["partial_retried"] += 1
        else:
            todo.append(a)
    console.detail(f"{label}: {len(todo)} articles to do; skipped {dict(skipped)}")
    throttle = Throttle(opts["interval"])

    def attempt(a: str, local, status):
        before = last.get(a, {}).get("char_coverage_pct", 0.0)
        entry, have = fetch_one(local.session, throttle, manifest[a], spans[a], pins.get(a),
                                    max_captures=12 if retry else 4, live=opts["live"],
                                    have=prior_spans(latest.get(a)), extended=retry,
                                    status=lambda text: status(f"{a[:40]}: {text}"))
        _record(entry, have)
        return (entry, entry["verdict"] in RECOVERED, a[:40],
                f"{entry['verdict']} {before:g}% -> {entry['char_coverage_pct']:g}%"
                + (f", +{entry['new_spans']} spans" if entry["new_spans"] else ""))

    entries, out_of_time = run_pass(
        todo, attempt, label=label, workers=opts["workers"], budget=budget,
        note=lambda es: f"improved {sum(e['new_spans'] > 0 for e in es)}")
    counts = Counter(e["verdict"] for e in entries)
    improved = sum(e["new_spans"] > 0 for e in entries)
    if todo:
        console.detail(f"{label}: done, {dict(counts)}, improved {improved}"
                       + (f"; {out_of_time} left for the next run (time budget)" if out_of_time else ""))
    return {"todo": len(todo), "skipped": dict(skipped), "verdicts": dict(counts), "improved": improved,
            "out_of_time": out_of_time}


# ── the step ────────────────────────────────────────────────────────────────────────
def _by_role(cases: list[Case]) -> dict[str, list[str]]:
    """role -> article ids, in the order of the cases."""
    by_role: dict[str, list[str]] = {"supporting": [], "unlabelled": []}
    for c in cases:
        for ref in c.docs:
            if ref.role in by_role:
                by_role[ref.role].append(ref.doc_id.split("/", 1)[1])
    return {r: list(dict.fromkeys(ids)) for r, ids in by_role.items()}


def fetch(cases: list[Case], docs: list[Doc], opts: dict, budget: Budget, online: web.Online) -> dict:
    """Everything that fetches; returns its metrics (for the funnel). ``finished`` false means
    the time budget ran out, the Wayback Machine does not answer, or Polymarket did not: run
    stage source again to continue."""
    if opts["articles"] not in ("none", "supporting", "all"):
        raise ValueError(f"source.complete.articles: {opts['articles']!r} (none | supporting | all)")
    out: dict = {}
    finished = True
    if opts["markets"]:
        wanted = [c.meta["qid"] for c in cases if c.meta.get("origin") == "polymarket"]
        if online.any:
            out["markets"] = polymarket.fetch(wanted)
            console.detail(f"Polymarket questions: {out['markets']}")
            out["prices"] = polymarket.fetch_prices(wanted)
            console.detail(f"Polymarket prices (one per outcome): {out['prices']}")
            finished &= not out["markets"].get("failed") and not out["prices"].get("failed")
        else:
            finished &= not set(wanted) - set(polymarket.markets())
    by_role = _by_role(cases)
    roles = {"none": [], "supporting": ["supporting"], "all": ["supporting", "unlabelled"]}[opts["articles"]]
    release = load_release() if roles else None
    if roles and opts["forecast_news"]:
        out["forecast_news"] = from_forecast_news([a for r in roles for a in by_role[r]], release)
    if roles and online.wayback:
        passes = out["passes"] = []
        for role in roles:
            r = one_pass(by_role[role], opts, release, retry=False, label=f"{role}, first pass", budget=budget)
            passes.append({"role": role, "pass": "first", **r})
            finished &= not r["out_of_time"]
        for role in roles:
            for n in range(1, opts["retry_passes"] + 1):
                if budget.over():
                    finished = False
                    break
                r = one_pass(by_role[role], opts, release, retry=True, label=f"{role}, retry {n}", budget=budget)
                passes.append({"role": role, "pass": f"retry {n}", **r})
                finished &= not r["out_of_time"]
                if not r["todo"] or not r["improved"]:
                    break
    elif roles:
        finished = False
    out["finished"] = finished
    return out


def apply(cases: list[Case], docs: list[Doc]) -> None:
    """What was recovered so far, into the loaded cases and documents."""
    polymarket.apply(cases)
    by_id = {d.doc_id: d for d in docs}
    texts = STORE.articles()   # an article's last row holds every span so far
    for article_id, entry in STORE.last().items():
        doc = by_id.get(f"worldreasoner/{article_id}")
        if doc is not None:
            doc.text = texts[article_id]["text"] if entry["verdict"] in RECOVERED and article_id in texts else ""
            doc.meta["recovery"] = {"verdict": entry["verdict"], "coverage_pct": entry["char_coverage_pct"]}


def _report(article_ids: list[str], last: dict[str, dict]) -> dict:
    mine = [last[a] for a in article_ids if a in last]
    cov = sorted(e["char_coverage_pct"] for e in mine if e["verdict"] in RECOVERED)
    return {"articles": len(article_ids), "tried": len(mine),
            "verdicts": dict(sorted(Counter(e["verdict"] for e in mine).items(), key=lambda kv: -kv[1])),
            "recovered": len(cov), "recovered_pct": round(100 * len(cov) / len(article_ids), 1) if article_ids else None,
            "median_coverage_pct_of_recovered": cov[len(cov) // 2] if cov else None,
            "recovered_coverage": {"100": sum(c >= 99.9 for c in cov), "90-100": sum(90 <= c < 99.9 for c in cov),
                                   "50-90": sum(50 <= c < 90 for c in cov), "<50": sum(c < 50 for c in cov)}}


def report(cases: list[Case], docs: list[Doc], opts: dict) -> dict:
    """How far the recovery is, per role: verdicts, recovered, coverage bands (for the funnel)."""
    by_role, last = _by_role(cases), STORE.last()
    everyone = list(dict.fromkeys(a for ids in by_role.values() for a in ids))   # an article can have both roles
    return {"articles": {**{r: _report(ids, last) for r, ids in by_role.items()}, "all": _report(everyone, last)},
            "polymarket_questions": sum(c.meta.get("hydrated_from") == "polymarket" for c in cases),
            "polymarket_with_prices": sum(bool((c.meta.get("market") or {}).get("prices")) for c in cases),
            "polymarket_resolved": dict(Counter(((c.meta.get("market") or {}).get("resolved") or {}).get("how")
                                                for c in cases if c.meta.get("hydrated_from") == "polymarket")),
            "polymarket_answer_from_market": sum("answer" in c.derived for c in cases),
            "polymarket_t1_from_market": sum("t1" in c.derived for c in cases)}


def summary(metrics: dict) -> str:
    a = metrics["articles"]
    return (f"{a['all']['recovered']:,}/{a['all']['articles']:,} articles with text "
            f"(supporting {a['supporting']['recovered']}/{a['supporting']['articles']}), "
            f"{metrics['polymarket_questions']} Polymarket questions worded, "
            f"{metrics.get('polymarket_with_prices', 0)} with daily prices, "
            f"{metrics.get('polymarket_answer_from_market', 0)} answers and "
            f"{metrics.get('polymarket_t1_from_market', 0)} T1s taken from the market")
