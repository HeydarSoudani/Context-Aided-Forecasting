"""Stage questions for Forecast-Dojo: the file of each split in the config (``download``), and the release in our
format (``load``).

Fields used: event_id, slug, belief_kind, label, and of ``metadata``: question (title, body, close_date), forecast_dates,
crowd_distributions, domain, domains, tags. Not used: ``prompt`` (the question again) and ``crowd_probs`` (the prices of the
outcome that came true: they are in crowd_distributions).
"""

from collections import Counter
from pathlib import Path

from dataset_creation.datasets.common import download_splits, series_key
from dataset_creation.datasets.forecast_dojo import HF_REPO, RAW
from dataset_creation.schema import Case, Doc
from dataset_creation.stages.reference import markets
from utils.io import iter_jsonl
from utils.normalize import day

SPLITS = ("train", "eval")
YES_NO = {"YES": "Yes", "NO": "No"}


def split_name(split: str) -> str:
    return f"data/{split}.jsonl"


def split_file(split: str) -> Path:
    return RAW / split_name(split)


def splits(cfg: dict) -> list[str]:
    return list(cfg.get("splits") or SPLITS)


def download(cfg: dict) -> str:
    return download_splits(HF_REPO, RAW, [split_name(s) for s in splits(cfg)])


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


def unusable(case: Case, cfg: dict) -> str | None:
    """Of a case with daily prices (complete.py): was the market never clearly wrong? As stage reference will see it."""
    market = case.meta["market"]
    if not market.get("daily"):
        return None
    why = markets.missed(market["prices"], case.answer, case.t1, cfg["reference"], strict=not market["one_market"])[2]
    return "never_clearly_wrong" if why in ("expectation_right_throughout", "no_prevailing_view") else None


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
                "market": {"slug": row["slug"], "prices": market},
            },
        ))
    return cases, []


def market_id(case: Case) -> str:
    """The Polymarket event a case is about: stage questions does not draw it again."""
    return case.meta["qid"]
