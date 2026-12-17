"""OpenForesight (HF nikhilchandak/OpenForesight, MIT; arXiv 2512.25070), the question set of FutureSim.

Questions generated from news articles; one parquet file per split. Fields used:
qid, question_title, background, resolution_criteria, answer, answer_type,
question_start_date, resolution_date, and the source article (url, article_title,
article_maintext, article_publish_date, article_download_date, news_source).

What the release gives us (checked 2026-12-16 on aljazeera2026Q1, futureSim2026Q2, test):
  - answers are entity strings (names, places, teams), so the deviation is categorical;
  - no reference prediction: y_hat must come from the reference stage;
  - the source article is published at or after resolution and states the outcome: its
    role is "outcome" (input of the causes stage, never part of a pre-T0 pool);
  - only the ``test`` split carries retrieved articles inside ``prompt``; the 2026 splits
    have none (prompt == prompt_without_retrieval), so pre-T0 documents come from forecast-news.
"""

from pathlib import Path

import pandas as pd

from dataset_creation.datasets.common import day, short_hash
from dataset_creation.schema import Case, Doc, DocRef
from utils.paths import RAW_ROOT, DatasetPaths

HF_REPO = "nikhilchandak/OpenForesight"
INFO = {"hf_repo": HF_REPO, "license": "MIT", "paper": "arXiv:2512.25070"}
RAW = RAW_ROOT / "openforesight"


def _split_file(split: str) -> Path:
    return RAW / "data" / f"{split}-00000-of-00001.parquet"


def _splits(cfg: dict) -> list[str]:
    splits = cfg.get("splits") or []
    if not splits:
        raise ValueError("openforesight: set datasets.openforesight.splits in the config")
    if "train" in splits:
        raise ValueError("openforesight: the train split is sharded (3 files); not supported yet")
    return splits


def download(paths: DatasetPaths, cfg: dict) -> None:
    from huggingface_hub import hf_hub_download

    for split in _splits(cfg):
        if not _split_file(split).is_file():
            hf_hub_download(HF_REPO, f"data/{split}-00000-of-00001.parquet", repo_type="dataset", local_dir=RAW)


def _s(v) -> str:
    return "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v).strip()


def _answer_type(raw: str) -> str:
    """The release's types are "string (location)", "string (name)", ...: entity strings."""
    raw = raw.lower()
    if raw.startswith("string"):
        return "entity"
    if any(k in raw for k in ("number", "numeric", "integer", "float", "percent")):
        return "numeric"
    if "date" in raw:
        return "timeframe"
    return "text"


def load(paths: DatasetPaths, cfg: dict) -> tuple[list[Case], list[Doc]]:
    cases, docs = [], {}
    for split in _splits(cfg):
        df = pd.read_parquet(_split_file(split))
        for row in df.to_dict(orient="records"):
            refs = []
            url, text = _s(row.get("url")), _s(row.get("article_maintext"))
            if text:  # one article can be the source of several questions: one document
                doc_id = f"openforesight/{short_hash(url or text)}"
                docs.setdefault(doc_id, Doc(
                    doc_id=doc_id, text=text, title=_s(row.get("article_title")), url=url,
                    source=_s(row.get("news_source")), published=day(row.get("article_publish_date")),
                    crawled=day(row.get("article_download_date"))))
                refs.append(DocRef(doc_id, role="outcome"))
            cases.append(Case(
                case_id=f"openforesight/{split}/{row['qid']}",
                dataset="openforesight",
                split=split,
                question=_s(row.get("question_title")),
                answer=_s(row.get("answer")),
                answer_type=_answer_type(_s(row.get("answer_type"))),
                background=_s(row.get("background")),
                resolution_criteria=_s(row.get("resolution_criteria")),
                t1=day(row.get("resolution_date")),
                question_start=day(row.get("question_start_date")),
                docs=refs,
                meta={
                    "qid": _s(row.get("qid")),
                    "answer_type_raw": _s(row.get("answer_type")),
                    "data_source": _s(row.get("data_source")),
                    "has_retrieved_context": _s(row.get("prompt")) != _s(row.get("prompt_without_retrieval")),
                },
            ))
    return cases, list(docs.values())
