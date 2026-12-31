"""Stage questions for Dr-CiK: the release from HF (``download``), and in our format (``load``)."""

import csv
import json
import tarfile
from datetime import datetime
from pathlib import Path

from dataset_creation.datasets.common import require
from dataset_creation.datasets.drcik import HF_REPO, RAW
from dataset_creation.schema import Case, Doc, DocRef
from utils.io import read_json
from utils.normalize import day

def download(cfg: dict) -> str:
    """The two small files, then the archive, unpacked."""
    if (RAW / "Dr-CiK_public" / "tasks").is_dir() and all((RAW / n).is_file() for n in ("LICENSE", "task_source_map.csv")):
        return "release present"
    from huggingface_hub import hf_hub_download

    for name in ("LICENSE", "task_source_map.csv"):
        if not (RAW / name).is_file():
            hf_hub_download(HF_REPO, name, repo_type="dataset", local_dir=RAW)
    if not (RAW / "Dr-CiK_public" / "tasks").is_dir():
        archive = hf_hub_download(HF_REPO, "Dr-CiK_public.tar.gz", repo_type="dataset", local_dir=RAW)
        with tarfile.open(archive) as t:
            t.extractall(RAW, filter="data")
        Path(archive).unlink()
    require(RAW / "Dr-CiK_public" / "tasks", f"{HF_REPO} has changed its layout")
    return f"downloaded {HF_REPO}"


QUESTION = "What will the {variable} of {entity} be from {start} to {end} ({steps} values, one every {frequency})?"


def dated(series: dict) -> dict:
    """The history of a series and its days. Most have one step throughout: the first time and the step (in seconds) give the
    others, and the question names the window. One whose step varies (months, trading days) keeps every time."""
    history, future = ([datetime.fromisoformat(t) for t in series.get(k) or []] for k in ("history_timestamps", "future_timestamps"))
    steps = {(b - a).total_seconds() for times in (history, future) for a, b in zip(times, times[1:])}
    values = {"history_values": series.get("history_values")}
    if len(steps) == 1:
        return {"history_start": series["history_timestamps"][0], "step_seconds": int(steps.pop())} | values
    return {k: series.get(k) for k in ("history_timestamps", "future_timestamps")} | values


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
                  "series": dated(series)},
        ))
    return cases, list(docs.values())
