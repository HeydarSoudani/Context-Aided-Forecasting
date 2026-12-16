"""OpenForesight (HF nikhilchandak/OpenForesight, MIT; arXiv 2512.25070), the question set of FutureSim.

Questions generated from news articles; one parquet file per split. Fields used:
qid, question_title, background, resolution_criteria, answer, answer_type,
question_start_date, resolution_date, and the source article (url, article_title,
article_maintext, article_publish_date, article_download_date, news_source).

What the release gives us (checked 2026-12-16 on aljazeera2026Q1, futureSim2026Q2, test):
  - answers are entity strings (names, places, teams), so the deviation is categorical;
  - no reference prediction: y_hat must come from the reference stage;
  - the source article is published at or after resolution and states the outcome: it is
    a post-T0 document (input of the causes stage), never part of D_c;
  - only the ``test`` split carries retrieved articles inside ``prompt``; the 2026 splits
    have none (prompt == prompt_without_retrieval), so D_c comes from forecast-news.
"""

from pathlib import Path

import pandas as pd

from dataset_creation.schema import Case, Doc
from utils.paths import DatasetPaths

HF_REPO = "nikhilchandak/OpenForesight"
INFO = {"hf_repo": HF_REPO, "license": "MIT", "paper": "arXiv:2512.25070"}


def _split_file(paths: DatasetPaths, split: str) -> Path:
    return paths.download / "data" / f"{split}-00000-of-00001.parquet"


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
        if not _split_file(paths, split).is_file():
            hf_hub_download(HF_REPO, f"data/{split}-00000-of-00001.parquet",
                            repo_type="dataset", local_dir=paths.download)


def _s(v) -> str:
    return "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v).strip()


def _date(v) -> str | None:
    s = _s(v)
    return s[:10] if s else None


def load(paths: DatasetPaths, cfg: dict) -> list[Case]:
    cases = []
    for split in _splits(cfg):
        df = pd.read_parquet(_split_file(paths, split))
        for row in df.to_dict(orient="records"):
            case_id = f"openforesight/{split}/{row['qid']}"
            article = Doc(
                doc_id=f"{case_id}#source_article",
                text=_s(row.get("article_maintext")),
                title=_s(row.get("article_title")),
                url=_s(row.get("url")),
                published=_date(row.get("article_publish_date")),
                crawled=_date(row.get("article_download_date")),
                source=_s(row.get("news_source")),
                role="post_t0",
            )
            cases.append(Case(
                case_id=case_id,
                dataset="openforesight",
                split=split,
                question=_s(row.get("question_title")),
                answer=_s(row.get("answer")),
                answer_type=_s(row.get("answer_type")).lower(),
                background=_s(row.get("background")),
                resolution_criteria=_s(row.get("resolution_criteria")),
                t1=_date(row.get("resolution_date")),
                question_start=_date(row.get("question_start_date")),
                post_t0_docs=[article] if article.text else [],
                meta={
                    "qid": _s(row.get("qid")),
                    "data_source": _s(row.get("data_source")),
                    "has_retrieved_context": _s(row.get("prompt")) != _s(row.get("prompt_without_retrieval")),
                },
            ))
    return cases
