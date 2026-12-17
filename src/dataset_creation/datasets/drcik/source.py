"""Dr-CiK (github.com/ServiceNow/Dr-CiK; arXiv 2605.27904), in data_raw/dr-cik/.

279 time-series forecasting tasks, each with its own documents: supporting ones that
carry the context a forecaster needs, and distractors of five subtypes.

What the release gives us (checked 2026-12-17):
  - no question in words: a history, a horizon and a description of the series. The
    question is written here from a fixed template (``derived = ["question"]``);
  - the answer is the future series (a JSON list). It is public for the 199 synthetic
    tasks (split dev) and withheld for the 80 human tasks (split test): empty answer;
  - the documents are synthetic and undated. The benchmark gives them to the forecaster
    at forecast time, so they are ``available_by_design``; the forecast time
    (``question_start``) is the last timestamp of the history;
  - ``gt_evidence`` lists the statements a forecaster has to find (public tasks only).
"""

import csv
import json

from dataset_creation.datasets.common import day, require
from dataset_creation.schema import Case, Doc, DocRef
from utils.io import read_json
from utils.paths import RAW_ROOT, DatasetPaths

INFO = {"repo": "github.com/ServiceNow/Dr-CiK", "license": "see data_raw/dr-cik/LICENSE", "paper": "arXiv:2605.27904"}
RAW = RAW_ROOT / "dr-cik"
QUESTION = "What will the {variable} of {entity} be from {start} to {end} ({steps} values, one every {frequency})?"


def download(paths: DatasetPaths, cfg: dict) -> None:
    require(RAW / "Dr-CiK_public" / "tasks", "place the Dr-CiK public release in data_raw/dr-cik/")


def load(paths: DatasetPaths, cfg: dict) -> tuple[list[Case], list[Doc]]:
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
