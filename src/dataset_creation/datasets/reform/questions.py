"""Stage questions for ReFoRM: ``download`` (no public download we know of: it is placed by hand), and the
release as it is, in our format (``load``).

The documents named by URL only (the resolution documents and the memory split's evidence) have
no text here: stage articles adds it, for the cases with a T0 (texts.py).
"""

import json
import sqlite3

from dataset_creation.datasets.common import require, strip_html, yes_no
from dataset_creation.datasets.reform import RAW
from dataset_creation.schema import Case, Doc, DocRef
from utils.io import iter_jsonl, read_json
from utils.normalize import day

def download(cfg: dict) -> str:
    require(RAW / "questions", "the ReFoRM release has no automatic download: place its data/ folder "
                               "(questions/, dags/, evidence/, memory_bank/) and LICENSE in data_raw/reform/")
    return "release present (placed by hand)"


EVIDENCE_SETS = ("e0", "e1")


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
    inter["explanation"] = (graph.get("question") or {}).get("causal_explanation") or ""
    cited = graph.get("evidence")
    inter["articles"] = [{"id": a["id"], "title": a.get("title") or "", "url": a.get("url") or "", "published": day(a.get("published_date"))}
                         for a in (cited.get("articles") if isinstance(cited, dict) else None) or []]   # what the graph rests on: no text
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


def load(cfg: dict) -> tuple[list[Case], list[Doc]]:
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
    return cases, list(docs.values())
