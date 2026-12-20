"""Stage source, step load: the WorldReasoner release as it is, in our format.

Files used, in data_raw/worldreasoner/:
  benchmark/questions.json          the questions (text withheld for the 88 Polymarket ones)
  benchmark/events.json             dated events
  benchmark/eligibility.json        event -> question, key-event flag, evidence articles
  benchmark/causal_hypotheses.json  causal links between events
  benchmark/forecasts.json          model forecasts; only their simulated forecast dates are used
  benchmark/articles.json           article id, URL, outlet, publication date
  rehydration/*manifest.jsonl.gz    every article of a question's pool (URL, date, text hashes)
  rehydration/wayback_pins.jsonl    whether a Wayback capture of the article was found

The documents have no text and the Polymarket questions no wording here: step complete adds both.
"""

import gzip
import json
from collections import defaultdict

from dataset_creation.datasets.common import day, yes_no
from dataset_creation.datasets.worldreasoner import RAW
from dataset_creation.schema import Case, Doc, DocRef
from utils.io import iter_jsonl, read_json

ANSWER_TYPE = {"binary": "binary", "mcq": "mcq", "quantity": "numeric", "timeframe": "timeframe"}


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
    return docs, pool


def load(cfg: dict) -> tuple[list[Case], list[Doc]]:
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
        dates = sorted(d for d in simulated.get(qid, ()) if d)
        before = [d for d in dates if t1 and d <= t1]
        options = _decode(q["options"]) or []
        cases.append(Case(
            case_id=f"worldreasoner/benchmark/{qid}",
            dataset="worldreasoner",
            split="benchmark",
            question=(q["question_text"] or "").strip(),
            answer=yes_no(_decode(q["ground_truth"])),
            answer_type=ANSWER_TYPE[q["question_type"]],
            options=[str(o) for o in options] if isinstance(options, list) else [],
            background=(q["context"] or "").strip(),
            resolution_criteria=(q["resolution_criteria"] or "").strip(),
            t1=t1,
            question_start=before[0] if before else None,
            docs=refs,
            intermediate=inter if rows else {},
            meta={"qid": qid, "domain": q["domain"], "origin": q["source"], "simulated_dates": dates,
                  "withheld_fields": withheld.get(qid, [])},
        ))
    used = {r.doc_id for c in cases for r in c.docs}
    return cases, [d for d in docs.values() if d.doc_id in used]
