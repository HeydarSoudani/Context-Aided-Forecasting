"""WorldReasoner v2.1 (gated HF cyzus/worldreasoner-v2.1, CC BY-NC; arXiv 2606.11816), in data_raw/worldreasoner/.

274 resolved questions with hindsight event graphs. Files used:
  benchmark/questions.json          the questions (text withheld for the 88 Polymarket ones)
  benchmark/events.json             dated events
  benchmark/eligibility.json        event -> question, key-event flag, evidence articles
  benchmark/causal_hypotheses.json  causal links between events
  benchmark/forecasts.json          model forecasts; only their simulated forecast dates are used
  benchmark/articles.json           article id, URL, outlet, publication date
  rehydration/*manifest.jsonl.gz    every article of a question's pool (URL, date, text hashes)
  rehydration/wayback_pins.jsonl    whether a Wayback capture of the article was found

Stage source runs, for this dataset:
  download   the gated HF release into data_raw/worldreasoner/ (needs an HF login with access);
  complete   what the release withholds (``complete`` below; config datasets.worldreasoner.source.complete):
             the Polymarket questions' wording, then the article text (``rehydrate.py``), within
             ``max_hours``; resumable, so the next run continues where it stopped;
  load       the cases and documents, with the text recovered so far.

What the release gives us (checked 2026-12-17):
  - NO article text: only URLs, dates and hashes. ``rehydrate.py`` fetches the pages and
    keeps the spans the release's hashes verify; a document has text only once that has
    run for it (``meta.rehydration``: verdict and share of the authors' text recovered).
    ``meta.wayback`` holds the release's own capture verdict.
  - 88 Polymarket questions have no question text, context, criteria or options
    ("redistribution basis pending"); their ids carry the Polymarket market id (72) or
    event id (16, multi-outcome).
    ``rehydrate.fetch_markets`` gets the wording from Polymarket; once fetched, the
    question, the criteria (the market's description) and the options (its outcomes) are
    filled from it and the case is marked ``meta.hydrated_from = "polymarket"``.
  - no question date: ``question_start`` is the earliest simulated forecast date before the
    resolution (all simulated dates are in ``meta``).
  - documents of key events are role "supporting"; the rest of the pool is "unlabelled".
  - the release's manifest says REDUCED_DRAFT_NOT_CLEARED_FOR_PUBLICATION.
"""

import gzip
import json
from collections import defaultdict

from dataset_creation.datasets.common import day, require, yes_no
from dataset_creation.datasets.worldreasoner import rehydrate
from dataset_creation.schema import Case, Doc, DocRef
from utils.io import iter_jsonl, read_json
from utils.paths import RAW_ROOT, DatasetPaths

INFO = {"hf_repo": "cyzus/worldreasoner-v2.1", "license": "CC BY-NC", "paper": "arXiv:2606.11816"}
RAW = RAW_ROOT / "worldreasoner"
ANSWER_TYPE = {"binary": "binary", "mcq": "mcq", "quantity": "numeric", "timeframe": "timeframe"}


def download(paths: DatasetPaths, cfg: dict) -> None:
    """The release, from its gated HF repo (accept its terms on HF and log in: ``hf auth login``)."""
    if (RAW / "benchmark" / "questions.json").is_file():
        return
    from huggingface_hub import snapshot_download

    try:
        snapshot_download(INFO["hf_repo"], repo_type="dataset", local_dir=RAW)
    except Exception as e:
        raise RuntimeError(f"worldreasoner: could not download {INFO['hf_repo']} ({type(e).__name__}: {e}). It is "
                           "gated: accept its terms on huggingface.co and log in with `hf auth login`, or place "
                           "the release in data_raw/worldreasoner/") from e
    require(RAW / "benchmark" / "questions.json", f"{INFO['hf_repo']} has changed its layout")


# What ``complete`` does unless the config's datasets.worldreasoner.source.complete says otherwise.
COMPLETE = {
    "enabled": True,
    "markets": True,           # the wording of the 88 Polymarket questions (minutes)
    "articles": "all",         # rehydrate: none | supporting | all (supporting + the pools)
    "forecast_news": True,     # first look the articles up in our forecast-news download (no network)
    "workers": 4,
    "interval": 0.7,           # seconds between two Wayback requests, across workers
    "retry_passes": 3,         # per role, after every first pass; stop when a pass gains nothing
    "partial_below": 90.0,     # retries also redo articles recovered under this % of their text
    "max_attempts": 4,         # web attempts per article at most
    "live": True,              # also try the live page
    "max_hours": 24,           # time budget of the article steps; null = none
}


def complete(paths: DatasetPaths, cfg: dict, limit: int | None = None) -> dict:
    """Fill in what the release withholds; returns the step's metrics (for the funnel).

    Order: Polymarket questions; forecast-news lookup; first pass over the supporting
    articles, then the pools; retry passes over the supporting articles, then the pools.
    Every step skips what is done, so a run after a complete one takes seconds. Without
    internet (compute nodes) only the forecast-news lookup runs. When ``max_hours`` runs out,
    the step stops and stage source loads what it has; ``finished`` is then false.
    """
    import time

    from utils.progress import say

    opts = {**COMPLETE, **(((cfg.get("source") or {}).get("complete")) or {})}
    if not opts["enabled"]:
        return {"enabled": False}
    if opts["articles"] not in ("none", "supporting", "all"):
        raise ValueError(f"source.complete.articles: {opts['articles']!r} (none | supporting | all)")
    start = time.monotonic()
    deadline = start + 3600 * opts["max_hours"] if opts["max_hours"] else None
    out: dict = {"enabled": True, "network": rehydrate.online()}
    if not out["network"]:
        say("[worldreasoner complete] no internet here: only the forecast-news lookup runs (use the staging partition)")
    cases, _ = load(paths, cfg)
    cases = cases[:limit] if limit else cases

    if opts["markets"] and out["network"]:
        say("[worldreasoner complete] Polymarket questions")
        out["markets"] = rehydrate.fetch_markets([c.meta["qid"] for c in cases if c.meta.get("origin") == "polymarket"])

    by_role: dict[str, list[str]] = {"supporting": [], "unlabelled": []}
    for c in cases:
        for ref in c.docs:
            if ref.role in by_role:
                by_role[ref.role].append(ref.doc_id.split("/", 1)[1])
    by_role = {r: list(dict.fromkeys(ids)) for r, ids in by_role.items()}
    roles = [] if opts["articles"] == "none" else ["supporting"] if opts["articles"] == "supporting" else ["supporting", "unlabelled"]
    finished = True
    if roles and opts["forecast_news"]:
        out["forecast_news"] = rehydrate.from_forecast_news([a for r in roles for a in by_role[r]])
    if roles and out["network"]:
        common = dict(workers=opts["workers"], interval=opts["interval"], live=opts["live"], deadline=deadline,
                      partial_below=opts["partial_below"], max_attempts=opts["max_attempts"])
        passes = out["passes"] = []
        for role in roles:
            r = rehydrate.run(by_role[role], max_captures=4, label=f"worldreasoner {role}/first pass", **common)
            passes.append({"role": role, "pass": "first", **r})
            finished &= not r["out_of_time"]
        for role in roles:
            for n in range(1, opts["retry_passes"] + 1):
                if deadline is not None and time.monotonic() > deadline:
                    finished = False
                    break
                r = rehydrate.run(by_role[role], retry=True, max_captures=12, label=f"worldreasoner {role}/retry {n}", **common)
                passes.append({"role": role, "pass": f"retry {n}", **r})
                finished &= not r["out_of_time"]
                if not r["todo"] or not r["improved"]:
                    break
    elif roles:
        finished = False
    out["finished"] = finished
    out["hours"] = round((time.monotonic() - start) / 3600, 2)
    out["articles"] = {r: rehydrate.report(by_role[r]) for r in by_role}
    everyone = list(dict.fromkeys(a for ids in by_role.values() for a in ids))   # an article can have both roles
    out["articles"]["all"] = rehydrate.report(everyone)
    say(f"[worldreasoner complete] {'finished' if finished else 'NOT finished (run stage source again to continue)'} "
        f"in {out['hours']} h: {out['articles']['all']['recovered']}/{len(everyone)} articles have text "
        f"(supporting {out['articles']['supporting']['recovered']}/{len(by_role['supporting'])})")
    return out


def _decode(value):
    """ground_truth and options are JSON-encoded strings."""
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except ValueError:
        return value


def _documents() -> tuple[dict[str, Doc], dict[str, list[str]]]:
    """All articles, and the pool of each question."""
    outlet = {a["id"]: a for a in read_json(RAW / "benchmark" / "articles.json")}
    pins = {p["article_id"]: p["verdict"] for p in iter_jsonl(RAW / "rehydration" / "wayback_pins.jsonl")}
    docs, pool = {}, defaultdict(list)

    def add(article_id: str, url: str, source: str, published) -> str:
        doc_id = f"worldreasoner/{article_id}"
        docs.setdefault(doc_id, Doc(doc_id=doc_id, url=url or "", source=source or "", published=day(published),
                                    meta={"wayback": pins.get(article_id, "")}))
        return doc_id

    with gzip.open(RAW / "rehydration" / "copyright_safe_rehydration_manifest.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            known = outlet.get(row["article_id"]) or {}
            doc_id = add(row["article_id"], row["url"], known.get("source") or row.get("hostname"), row["published_date"])
            docs[doc_id].meta["chars"] = row.get("normalized_char_len")
            pool[row["question_id"]].append(doc_id)
    for a in outlet.values():  # articles cited by events but absent from the manifest
        add(a["id"], a.get("url"), a.get("source"), a.get("published_date"))
    texts, attempts = rehydrate.recovered_texts(), rehydrate.last_verdicts()
    for article_id, entry in attempts.items():
        doc = docs.get(f"worldreasoner/{article_id}")
        if doc is not None:
            doc.text = texts.get(article_id, "") if entry["verdict"] in rehydrate.RECOVERED else ""
            doc.meta["rehydration"] = {"verdict": entry["verdict"], "coverage_pct": entry["char_coverage_pct"]}
    return docs, pool


def load(paths: DatasetPaths, cfg: dict) -> tuple[list[Case], list[Doc]]:
    docs, pool = _documents()
    events = {e["id"]: e for e in read_json(RAW / "benchmark" / "events.json")}
    by_question = defaultdict(list)
    for row in read_json(RAW / "benchmark" / "eligibility.json"):
        by_question[row["question_id"]].append(row)
    links = read_json(RAW / "benchmark" / "causal_hypotheses.json")
    simulated = defaultdict(set)
    for f in read_json(RAW / "benchmark" / "forecasts.json"):
        simulated[f["question_id"]].add(day(f["simulated_date"]))
    withheld = defaultdict(list)
    for w in read_json(RAW / "benchmark" / "withheld_fields.json"):
        if w["table"] == "questions":
            withheld[w["id"]].append(w["field"])

    markets = rehydrate.markets()
    cases = []
    for q in read_json(RAW / "benchmark" / "questions.json"):
        qid, t1 = q["id"], day(q["resolution_date"])
        rows = by_question.get(qid, [])
        key_docs = {f"worldreasoner/{a}" for r in rows if r["is_key_event"] for a in r["evidence_article_ids"]}
        event_docs = {f"worldreasoner/{a}" for r in rows for a in r["evidence_article_ids"]}
        ordered = list(dict.fromkeys([*pool.get(qid, []), *sorted(event_docs)]))
        refs = [DocRef(d, role="supporting" if d in key_docs else "unlabelled",
                       note="key_event" if d in key_docs else ("event" if d in event_docs else ""))
                for d in ordered if d in docs]

        ids = {r["event_id"] for r in rows}
        inter = {
            "events": [{"id": r["event_id"], "title": events[r["event_id"]]["title"],
                        "description": events[r["event_id"]]["description"],
                        "type": events[r["event_id"]]["event_type"], "occurred": day(r["occurred_date"]),
                        "is_key_event": r["is_key_event"], "key_event_rank": r["key_event_rank"],
                        "key_event_score": r["key_event_score"],
                        "doc_ids": [f"worldreasoner/{a}" for a in r["evidence_article_ids"]]}
                       for r in sorted(rows, key=lambda r: r["occurred_date"] or "")],
            "causal_links": [{k: h[k] for k in ("source_event_id", "target_event_id", "relation_type", "strength", "confidence")}
                             for h in links if h["source_event_id"] in ids and h["target_event_id"] in ids],
        }
        market = markets.get(qid) or {}
        dates = sorted(d for d in simulated.get(qid, ()) if d)
        before = [d for d in dates if t1 and d <= t1]
        options = _decode(q["options"]) or _decode(market.get("outcomes")) or []
        cases.append(Case(
            case_id=f"worldreasoner/benchmark/{qid}",
            dataset="worldreasoner",
            split="benchmark",
            question=(q["question_text"] or market.get("question") or "").strip(),
            answer=yes_no(_decode(q["ground_truth"])),
            answer_type=ANSWER_TYPE[q["question_type"]],
            options=[str(o) for o in options] if isinstance(options, list) else [],
            background=(q["context"] or "").strip(),
            resolution_criteria=(q["resolution_criteria"] or market.get("description") or "").strip(),
            t1=t1,
            question_start=before[0] if before else None,
            docs=refs,
            intermediate=inter if rows else {},
            meta={"qid": qid, "domain": q["domain"], "origin": q["source"], "simulated_dates": dates,
                  "withheld_fields": withheld.get(qid, []),
                  **({"hydrated_from": "polymarket",
                      "market": {"slug": market.get("slug"), "start": day(market.get("startDate")),
                                 "end": day(market.get("endDate")), "closed": day(market.get("closedTime")),
                                 "clob_token_ids": _decode(market.get("clobTokenIds"))}} if market else {})},
        ))
    used = {r.doc_id for c in cases for r in c.docs}
    return cases, [d for d in docs.values() if d.doc_id in used]
