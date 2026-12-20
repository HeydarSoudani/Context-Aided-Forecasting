"""ReFoRM (finance forecasting with causal graphs; ICAIF 2026), release data files in data_raw/reform/data/.

300 questions about a financial quantity over a target period, in two splits:
  - test (100):   two evidence sets per question, ``evidence/e0`` (small) and ``evidence/e1``
                  (larger), each a SQLite file of dated search snippets collected before the
                  forecast cutoff. No relevance label: role "unlabelled", note e0 / e1 / e0+e1.
  - memory (200): a hindsight causal graph per question (``dags/<id>/graph.json``), and for
                  95 of them the evidence it cites (``evidence.json``: title, URL, date and a
                  short summary, no article text) with its audit.

What the release gives us (checked 2026-12-17):
  - answers are a range label against pre-registered boundaries (190) or yes/no (110);
  - the question date (``estimated_start_time``) and the resolution date are both given;
  - no consensus value: ``consensus_snapshot`` is empty for all 300, so y_hat must come
    from the reference stage;
  - the resolution document (an SEC filing or a data series page) is named with its URL but
    has no text: role "outcome".

Stage source runs, for this dataset:
  download   nothing: the release is placed by hand (no public download known);
  complete   the text of the documents named by URL only (``recover.py``; config
             datasets.reform.source.complete): the SEC filings and the memory split's evidence.
             FRED series pages stay without text (``skip_hosts``) and the test split's snippets
             stay as they are. Resumable, within ``max_hours``;
  load       the cases and documents, with the text recovered so far (``meta.recovery``:
             verdict, method, capture, title match).
"""

import json
import os
import sqlite3

from dataset_creation.datasets.common import day, require, strip_html, yes_no
from dataset_creation.datasets.reform import recover
from dataset_creation.schema import Case, Doc, DocRef
from utils.io import iter_jsonl, read_json
from utils.paths import RAW_ROOT, DatasetPaths

INFO = {"name": "ReFoRM", "license": "see data_raw/reform/LICENSE"}
RAW = RAW_ROOT / "reform" / "data"
EVIDENCE_SETS = ("e0", "e1")


def download(paths: DatasetPaths, cfg: dict) -> None:
    """The release has no public download we know of: it is placed by hand."""
    require(RAW / "questions", "the ReFoRM release has no automatic download: place its data/ folder "
                               "(questions/, dags/, evidence/, memory_bank/) and LICENSE in data_raw/reform/")


# What ``complete`` does unless the config's datasets.reform.source.complete says otherwise.
COMPLETE = {
    "enabled": True,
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


def complete(paths: DatasetPaths, cfg: dict, limit: int | None = None) -> dict:
    """Recover the text of the documents named by URL only; returns the step's metrics (for the funnel).

    Order: forecast-news lookup (no network); a first pass over every document; retry passes over
    the failed ones. Every step skips what is done, so a run after a complete one takes seconds.
    Without internet only the forecast-news lookup runs and ``finished`` is false."""
    import time

    from utils.progress import say

    opts = {**COMPLETE, **(((cfg.get("source") or {}).get("complete")) or {})}
    if not opts["enabled"]:
        return {"enabled": False}
    start = time.monotonic()
    deadline = start + 3600 * opts["max_hours"] if opts["max_hours"] else None
    cases, docs = load(paths, cfg)
    cases = cases[:limit] if limit else cases
    role = {}
    for c in cases:
        for ref in c.docs:
            role.setdefault(ref.doc_id, ref.role)
    todo, left = recover.targets([d for d in docs if d.doc_id in role], opts["skip_hosts"])
    todo += [d for d in docs if d.doc_id in recover.recovered() and d.doc_id in role]   # for the report
    todo = list({d.doc_id: d for d in todo}.values())
    out: dict = {"enabled": True, "network": recover.web.online(), "documents": len(todo), "left_out": dict(left),
                 "sec": "sec.gov" if (opts["sec_user_agent"] or os.environ.get("CAF_SEC_USER_AGENT")) else "wayback"}
    say(f"[reform complete] {len(todo)} documents to recover; left out {dict(left)}; filings from {out['sec']}")
    finished = True
    if opts["forecast_news"]:
        out["forecast_news"] = recover.from_forecast_news(todo, opts)
    if out["network"]:
        passes = out["passes"] = [{"pass": "first", **recover.run(todo, opts, label="reform first pass", deadline=deadline)}]
        finished &= not passes[-1]["out_of_time"]
        for n in range(1, opts["retry_passes"] + 1):
            if deadline is not None and time.monotonic() > deadline:
                finished = False
                break
            r = recover.run(todo, opts, retry=True, label=f"reform retry {n}", deadline=deadline)
            passes.append({"pass": f"retry {n}", **r})
            finished &= not r["out_of_time"]
            if not r["todo"] or not r["verdicts"].get(recover.ACCEPTED):
                break
    else:
        say("[reform complete] no internet here: only the forecast-news lookup ran (use the staging partition)")
        finished = False
    out["finished"] = finished
    out["hours"] = round((time.monotonic() - start) / 3600, 2)
    groups = {"outcome": [d.doc_id for d in todo if role[d.doc_id] == "outcome"],
              "evidence": [d.doc_id for d in todo if role[d.doc_id] != "outcome"]}
    out["recovered"] = {g: recover.report(ids) for g, ids in groups.items()}
    out["recovered"]["all"] = recover.report([d.doc_id for d in todo])
    say(f"[reform complete] {'finished' if finished else 'NOT finished (run stage source again to continue)'} "
        f"in {out['hours']} h: {out['recovered']['all']['recovered']}/{len(todo)} documents have text "
        f"(outcome {out['recovered']['outcome']['recovered']}/{len(groups['outcome'])})")
    return out


def _snippets(qid: str, docs: dict[str, Doc]) -> list[DocRef]:
    """The dated search snippets of a test question, from its e0 and e1 files."""
    found: dict[str, list[str]] = {}
    for name in EVIDENCE_SETS:
        path = RAW / "evidence" / name / f"{qid}.sqlite"
        if not path.is_file():
            continue
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        for row in con.execute("SELECT * FROM articles"):
            doc_id = f"reform/{row['id']}"
            found.setdefault(doc_id, []).append(name)
            meta = json.loads(row["metadata"] or "{}")
            docs.setdefault(doc_id, Doc(
                doc_id=doc_id, text=strip_html(row["content"]), title=row["title"] or "", url=row["url"] or "",
                source=row["source"] or "", published=day(row["published_date"]),
                synthetic=bool(row["is_synthetic"]),
                meta={k: meta[k] for k in ("retrieval_mode", "evidence_type", "factor") if k in meta}))
        con.close()
    return [DocRef(doc_id, note="+".join(sets)) for doc_id, sets in found.items()]


def _graph(qid: str, docs: dict[str, Doc]) -> tuple[dict, list[DocRef]]:
    """The hindsight graph of a memory question, and the evidence it cites."""
    folder = RAW / "dags" / qid
    if not (folder / "graph.json").is_file():
        return {}, []
    graph = read_json(folder / "graph.json")
    inter = {"graph": graph["graph"], "actual_outcome_node": graph.get("actual_outcome_event_id")}
    if (folder / "audit.json").is_file():
        inter["graph_audit"] = read_json(folder / "audit.json")
    refs = []
    if (folder / "evidence.json").is_file():
        for ev in read_json(folder / "evidence.json")["evidence"]:
            doc_id = f"reform/{ev['id']}"
            docs.setdefault(doc_id, Doc(doc_id=doc_id, title=ev.get("title") or "", url=ev.get("url") or "",
                                        source=ev.get("domain") or "", published=day(ev.get("published_date")),
                                        meta={"summary": ev.get("summary") or ""}))
            refs.append(DocRef(doc_id, note=",".join(ev.get("roles") or [])))
    return inter, refs


def load(paths: DatasetPaths, cfg: dict) -> tuple[list[Case], list[Doc]]:
    cases, docs = [], {}
    for split in cfg.get("splits") or ["test", "memory"]:
        for q in iter_jsonl(RAW / "questions" / f"{split}_questions.jsonl"):
            finance = (q.get("metadata") or {}).get("finance") or {}
            private = (q.get("metadata") or {}).get("benchmark_private") or {}
            inter, refs = _graph(q["id"], docs)
            refs = _snippets(q["id"], docs) + refs

            res = private.get("resolution_document") or {}
            if res.get("url"):  # the document that resolves the question; an evidence item may be the same page
                same = next((r for r in refs if docs[r.doc_id].url == res["url"]), None)
                if same:
                    same.role = "outcome"
                else:
                    doc_id = f"reform/resolution/{q['id']}"
                    docs[doc_id] = Doc(doc_id=doc_id, title=res.get("title") or "", url=res["url"],
                                       source=res.get("publisher") or "", published=day(finance.get("resolution_available_at")))
                    refs.append(DocRef(doc_id, role="outcome"))

            inter["resolution"] = {k: private[k] for k in ("target_change", "resolution_value", "source_observation_date")
                                   if k in private}
            inter["resolution"]["reasoning"] = q.get("resolution_reasoning") or ""
            inter["thresholds"] = finance.get("comparison_thresholds") or finance.get("comparison_threshold")
            cases.append(Case(
                case_id=f"reform/{split}/{q['id']}",
                dataset="reform",
                split=split,
                question=(q.get("question_text") or "").strip(),
                answer=yes_no(q.get("ground_truth")),
                answer_type="binary" if q["question_type"] == "binary" else "range",
                options=list(q.get("options") or (["Yes", "No"] if q["question_type"] == "binary" else [])),
                background=(q.get("context") or "").strip(),
                resolution_criteria=(q.get("resolution_criteria") or "").strip(),
                t1=day(q.get("resolution_date")),
                question_start=day(q.get("estimated_start_time")),
                docs=refs,
                intermediate=inter,
                meta={"qid": q["id"], "difficulty": q.get("difficulty"), "question_type_raw": q["question_type"],
                      "finance": finance},
            ))
    _merge_recovered(docs)
    return cases, list(docs.values())


def _merge_recovered(docs: dict[str, Doc]) -> None:
    """The text ``complete`` recovered, and the last verdict of every document it tried."""
    texts = recover.recovered()
    for doc_id, entry in recover.last_verdicts().items():
        doc = docs.get(doc_id)
        if doc is None:
            continue
        found = texts.get(doc_id)
        if found is not None:
            doc.text = found["text"]
        doc.meta["recovery"] = {"verdict": recover.ACCEPTED if found else entry["verdict"],
                                **({k: found.get(k) for k in ("method", "capture", "title_match", "page_title")}
                                   if found else {})}
