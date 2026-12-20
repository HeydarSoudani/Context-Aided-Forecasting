"""Stage source, step load: the Dr-CiK release in our format."""

import csv
import json

from dataset_creation.datasets.common import day
from dataset_creation.datasets.drcik import RAW
from dataset_creation.schema import Case, Doc, DocRef
from utils.io import read_json

QUESTION = "What will the {variable} of {entity} be from {start} to {end} ({steps} values, one every {frequency})?"


def load(cfg: dict) -> tuple[list[Case], list[Doc]]:
    with open(RAW / "task_source_map.csv", encoding="utf-8") as f:
        split_of = {row["benchmark_id"]: row["split"] for row in csv.DictReader(f)}
    cases, docs = [], {}
    tasks = sorted((RAW / "Dr-CiK_public" / "tasks").glob("task_*.json"), key=lambda p: int(p.stem.split("_")[1]))
    for path in tasks:
        t = read_json(path)
        tid, series, show, tm = t["benchmark_id"], t["series"], t.get("showcase") or {}, t.get("task_metadata") or {}
        future = series.get("future_timestamps") or []
        refs = []
        for d in t.get("documents") or []:
            doc_id = f"drcik/{d['document_id']}"
            docs[doc_id] = Doc(doc_id=doc_id, text=(d.get("content") or "").strip(), synthetic=True,
                               available_by_design=True)
            refs.append(DocRef(doc_id, role=d["role"], note=d.get("subtype") or ""))
        split = split_of.get(tid, t.get("split") or "")
        cases.append(Case(
            case_id=f"drcik/{split}/{tid}",
            dataset="drcik",
            split=split,
            question=QUESTION.format(
                variable=(show.get("time_series_variable") or {}).get("name") or "value",
                entity=(show.get("entity") or {}).get("name") or "the series",
                start=future[0] if future else "?", end=future[-1] if future else "?",
                steps=tm.get("prediction_length") or len(future), frequency=tm.get("frequency") or "step"),
            answer=json.dumps(series["future_values"]) if series.get("future_values") else "",
            answer_type="time_series",
            background=(tm.get("target_description") or "").strip(),
            t1=day(future[-1]) if future else None,
            question_start=day((series.get("history_timestamps") or [None])[-1]),
            docs=refs,
            intermediate={"gt_evidence": (t.get("annotations") or {}).get("gt_evidence") or [],
                          "reasoning_hops": t.get("reasoning_hops")},
            derived=["question"],
            meta={"task_id": tid, "origin": t.get("origin"), "labels_public": t.get("labels_public"),
                  "entity": show.get("entity"), "task_metadata": tm,
                  "series": {"history_timestamps": series.get("history_timestamps"),
                             "history_values": series.get("history_values"),
                             "future_timestamps": future}},
        ))
    return cases, list(docs.values())
