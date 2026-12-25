"""Stage source for OpenForesight: the parquet file of each split in the config (``download``), and the
release in our format (``load``).

Fields used: qid, question_title, background, resolution_criteria, answer, answer_type,
question_start_date, resolution_date, and the source article (url, article_title,
article_maintext, article_publish_date, article_download_date, news_source).
"""

from pathlib import Path

import pandas as pd

from dataset_creation.datasets.common import short_hash
from dataset_creation.datasets.openforesight import HF_REPO, RAW
from dataset_creation.schema import Case, Doc, DocRef
from utils.normalize import day

def split_file(split: str) -> Path:
    return RAW / "data" / f"{split}-00000-of-00001.parquet"


def splits(cfg: dict) -> list[str]:
    """The splits of the config; without any, the ones already downloaded."""
    names = cfg.get("splits")
    if names:
        return list(names)
    return sorted(p.name.split("-")[0] for p in (RAW / "data").glob("*-00000-of-00001.parquet"))


def download(cfg: dict) -> str:
    from huggingface_hub import hf_hub_download

    todo = [s for s in splits(cfg) if not split_file(s).is_file()]
    for split in todo:
        hf_hub_download(HF_REPO, f"data/{split}-00000-of-00001.parquet", repo_type="dataset", local_dir=RAW)
    return f"downloaded {len(todo)} splits from {HF_REPO}" if todo else f"release present ({len(splits(cfg))} splits)"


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


def load(cfg: dict) -> tuple[list[Case], list[Doc]]:
    cases, docs = [], {}
    for split in splits(cfg):
        df = pd.read_parquet(split_file(split))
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
