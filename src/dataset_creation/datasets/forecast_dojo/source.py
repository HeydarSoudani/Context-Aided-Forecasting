"""Stage source for Forecast-Dojo: the file of each split in the config (``download``), and the release in our
format (``load``).

Fields used: event_id, slug, belief_kind, label, and of ``metadata``: question (title, body, close_date), forecast_dates,
crowd_distributions, domain, domains, tags. Not used: ``prompt`` (the question again) and ``crowd_probs`` (the prices of the
outcome that came true: they are in crowd_distributions).
"""

import re
from collections import Counter
from pathlib import Path

from dataset_creation.datasets.common import download_splits
from dataset_creation.datasets.forecast_dojo import HF_REPO, RAW
from dataset_creation.schema import Case, Doc
from dataset_creation.stages.reference import markets
from utils.io import iter_jsonl
from utils.normalize import day

SPLITS = ("train", "eval")
YES_NO = {"YES": "Yes", "NO": "No"}
MONTHS = "january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec"


def split_name(split: str) -> str:
    return f"data/{split}.jsonl"


def split_file(split: str) -> Path:
    return RAW / split_name(split)


def splits(cfg: dict) -> list[str]:
    return list(cfg.get("splits") or SPLITS)


def download(cfg: dict) -> str:
    return download_splits(HF_REPO, RAW, [split_name(s) for s in splits(cfg)])


def series_key(title: str) -> str:
    """The title without its dates and numbers: the same for a question asked again for another week or threshold."""
    text = re.sub(rf"\b(?:{MONTHS})\b", " ", title.lower())
    return " ".join(re.sub(r"[^a-z]+", " ", re.sub(r"\S*\d\S*", " ", text)).split())


def prices(row: dict) -> dict[str, list]:
    """{outcome: [[day, price], ...]}, as the rules of stage reference read a market; a date without prices is left out."""
    out: dict[str, list] = {}
    dates, given = row["metadata"]["forecast_dates"], row["metadata"]["crowd_distributions"]
    if len(dates) != len(given or []):
        raise ValueError(f"event {row['event_id']}: {len(dates)} forecast dates, {len(given or [])} price vectors")
    for d, listed in zip(dates, given):
        for outcome, price in (listed or {}).items():
            out.setdefault(outcome, []).append([day(d), float(price)])
    return out


def never_wrong(market: dict[str, list], answer: str) -> bool:
    """Was the outcome the favourite (or tied for it) on every forecast date? As the rules of stage reference see it."""
    return all(favourite in (None, answer) for _, favourite, _, _ in markets.timeline(market, "9999-12-31"))


def load(cfg: dict) -> tuple[list[Case], list[Doc]]:
    rows = [(split, row) for split in splits(cfg) for row in iter_jsonl(split_file(split))]
    asked = Counter(series_key(row["metadata"]["question"]["title"]) for _, row in rows)
    shared = {str(e) for e in cfg.get("also_in_worldreasoner") or []}
    cases = []
    for split, row in rows:
        meta, question = row["metadata"], row["metadata"]["question"]
        market, answer = prices(row), row["label"]
        binary = row["belief_kind"] == "binary"
        if binary:
            market, answer = {YES_NO[o]: p for o, p in market.items()}, YES_NO[answer]
        key = series_key(question["title"])
        cases.append(Case(
            case_id=f"forecast_dojo/{split}/{row['event_id']}",
            dataset="forecast_dojo",
            split=split,
            question=question["title"].strip(),
            answer=answer,
            answer_type="binary" if binary else "mcq",
            options=["Yes", "No"] if binary else list(market),
            resolution_criteria=question["body"].strip(),
            t1=day(question["close_date"]),
            question_start=min(map(day, meta["forecast_dates"])),
            meta={
                "qid": row["event_id"],
                "category": meta["domain"],
                "categories": meta["domains"],
                "tags": meta["tags"],
                "series": key if asked[key] > 1 else None,
                "also_in": "worldreasoner" if row["event_id"] in shared else None,
                "never_wrong": never_wrong(market, answer),   # read by stage pool (pool.skip_never_wrong)
                "market": {"slug": row["slug"], "prices": market},
            },
        ))
    return cases, []
