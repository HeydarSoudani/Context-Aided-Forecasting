"""Stage articles, step build: what the stages causes and relevance read is stored, and what that is, is written down.

The usable articles are stored a day at a time, for every stage and dataset (external/news.py, shared/pool/store.py). A case is not
listed with its articles: its days say which they are (windows.py, shared/pool/documents.py). So this step

  stores     the days of the cases with a T0 that are not stored yet: those of the corpus, and those after the outcome was known
  writes     data_build/2_articles/excluded.jsonl   per case that left Task 2 here: {case_id, reason} (``mark_outside``)
             data_build/2_articles/manifest.json    the days (windows.py), the counts, the ``version`` of all, and per dataset
                                                    (``datasets``) the ``version`` of its part and the ``cases`` it was made for
                                                    (pipeline/funnel.py ``cases_signature``)

Version. A dataset's version is one of what its cases read: its own documents, and its cases' days with the articles they have.
The stages after articles, except human, record the version of their dataset in their funnel (``pipeline/funnel.py``). A run that
changes it makes them stale: ``to_run_again`` names them. What another dataset adds does not change it.
"""

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone

from dataset_creation.external import forecast_news, news
from dataset_creation.pipeline.funnel import cases_signature, uses_pool
from dataset_creation.pipeline.paths import STAGES, DatasetPaths, outside_news_file, stage_root
from dataset_creation.schema import Case, Doc
from dataset_creation.shared.pool import store
from dataset_creation.windows import Days, before_t0
from utils.io import iter_jsonl, read_json, write_json, write_jsonl

OUTSIDE = "articles/outside_news"   # ``task2_excluded`` of a case forecast-news cannot serve


@dataclass
class Plan:
    """What is to be stored."""

    cases: dict[str, list[Case]]              # dataset -> every case read
    news: dict[str, bool]                     # dataset -> has it news?
    days: Days
    buffer: int
    opts: dict                                # of ``news``: which articles are usable
    workers: int

    def eligible(self, dataset: str) -> list[Case]:
        return [c for c in self.cases[dataset] if c.task2_excluded is None]

    def spans(self, case: Case) -> tuple[tuple[str, str], tuple[str, str]]:
        """The first and the last day of its corpus (stage relevance), and of what stage causes reads."""
        return before_t0(case.t0, self.days.before, self.buffer), self.days.after_outcome(case.meta["reference"]["known"])

    def news_days(self, dataset: str) -> set[str]:
        """The forecast-news days of its cases. None for a dataset without news."""
        cases = self.eligible(dataset) if self.news[dataset] else []
        return set(forecast_news.days_needed(span for c in cases for span in self.spans(c)))

    def mark_outside(self) -> dict[str, int]:
        """Marks the cases forecast-news cannot serve: the repository has no day at all of those of the corpus, or none of those
        after the outcome was known. A day that was not downloaded yet does not count. Returns dataset -> how many."""
        absent, out = forecast_news.absent_days(), Counter()
        for dataset in self.cases:
            for c in self.eligible(dataset) if self.news[dataset] else ():
                if any(all(d in absent for d in forecast_news.days_between(*span)) for span in self.spans(c)):
                    c.task2_excluded = OUTSIDE
            out[dataset] = len(self.outside(dataset))
        return dict(out)

    def outside(self, dataset: str) -> list[str]:
        return [c.case_id for c in self.cases[dataset] if c.task2_excluded == OUTSIDE]


def plan(contexts: dict) -> Plan:
    """``contexts``: dataset -> its ``StageContext``. The days and the options of ``news`` are the same for all."""
    cfg = next(iter(contexts.values())).cfg
    days, buffer = Days.of(cfg["articles"]), int(cfg["relevance"]["buffer_days"])
    if days.before < buffer:
        raise ValueError(f"--days-before {days.before}: must be at least relevance.buffer_days ({buffer})")
    p = Plan({d: ctx.read_input() for d, ctx in contexts.items()}, {d: bool(ctx.cfg["news"].get("use", True)) for d, ctx in contexts.items()},
             days, buffer, news.options(cfg), int(cfg["news"].get("workers", news.WORKERS)))
    p.mark_outside()   # by the days known to be absent; again after the download
    return p


def to_run_again(datasets: dict[str, dict]) -> str:
    """The stages, with their datasets, that worked on another version of the dataset's part than that of ``datasets`` (the
    manifest's); "" when none did. (A --limit run counts too.)"""
    out = []
    for stage in filter(uses_pool, STAGES):
        old = [f.parent.name for f in sorted(stage_root(stage).glob("*/funnel.json"))
               if (v := read_json(f)["run"].get("pool_version")) and v != (datasets.get(f.parent.name) or {}).get("version")]
        if old:
            out.append(f"{stage} ({', '.join(old)})")
    return "; ".join(out)


def own_documents(dataset: str, cases: list[Case]) -> list[Doc]:
    """The own documents of ``cases``, with the text step texts recovered."""
    wanted, recovered = {i for c in cases for i in c.doc_ids()}, DatasetPaths(dataset).docs_file("articles")
    texts = {r["doc_id"]: r for r in iter_jsonl(recovered)} if recovered.is_file() else {}
    return [Doc(**texts.get(raw["doc_id"], raw)) for raw in iter_jsonl(DatasetPaths(dataset).docs_file("questions")) if raw["doc_id"] in wanted]


def build(p: Plan) -> tuple[dict, dict]:
    """Stores the days and writes the files; returns (the manifest, how many days there are and were read now)."""
    days = {d: p.news_days(d) for d in p.cases}
    all_days = set().union(*days.values())
    filled = news.fill(all_days, p.opts, p.workers, store.stored, store.write_day)
    heads = {d: head for d in sorted(all_days) if (head := store.head_of(d))}

    datasets, parts = {}, {}
    for dataset in p.cases:
        docs = own_documents(dataset, p.eligible(dataset))
        with_text = [d for d in docs if d.text.strip()]
        h = hashlib.sha1()
        for row in sorted(json.dumps([d.doc_id, d.available, d.url, d.title, d.text]) for d in docs):
            h.update(row.encode())
        for c in p.eligible(dataset):   # its days, also when they have no article
            h.update(json.dumps([c.case_id, p.spans(c)]).encode())
        for day in sorted(days[dataset] & set(heads)):
            h.update(f"{day}{heads[day]['hash']}".encode())
        datasets[dataset] = {"version": h.hexdigest()[:12], "cases": cases_signature(DatasetPaths(dataset))}
        parts[dataset] = {"own_documents": len(with_text), "without_text": len(docs) - len(with_text), "days": len(days[dataset])}
    manifest = {"version": hashlib.sha1("".join(datasets[d]["version"] for d in sorted(datasets)).encode()).hexdigest()[:12],
                "built": datetime.now(timezone.utc).isoformat(timespec="seconds"), "days": p.days.as_dict(), "buffer_days": p.buffer,
                "datasets": datasets, "parts": parts, "articles": sum(head["counts"]["usable"] for head in heads.values()),
                "news_days": {"wanted": len(all_days), "stored": len(heads)}, "settings": news.settings(p.opts)}
    write_jsonl(outside_news_file(), ({"case_id": i, "reason": OUTSIDE} for d in p.cases for i in p.outside(d)))
    write_json(store.MANIFEST_FILE, manifest)
    return manifest, filled
