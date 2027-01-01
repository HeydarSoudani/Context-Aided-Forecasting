"""Stage corpus, steps days and store, and the manifest: which days the cases can read, and the articles of these days stored.

Days (``plan``). The day the outcome of a case became known, ``known``, is found as stage reference finds it, with the two parts of its
contract that say it, and no LLM. Around it are the days of the case (``Days.group`` of windows.py).

The usable articles are stored a day at a time, for every stage and dataset (external/news.py, shared/pool/store.py). A case is not
listed with its articles: its days say which they are (windows.py, shared/pool/documents.py). So

  fill       stores the days of the cases that are not stored yet
  describe   (first of step coverage, when the texts of the own documents are here) what goes into the manifest, and the counts
  save       (last of step coverage, when the rows of the datasets are written)
             data_build/1_corpus/manifest.json    the days (windows.py), the options of ``news``, the ``version`` of all, and per
                                                    dataset (``datasets``) the ``version`` of its part and the ``cases`` it was made
                                                    for (pipeline/funnel.py ``cases_signature``). A dataset that failed is not in it,
                                                    so the stages after corpus stop for it. The counts are in its funnel.json

Version. A dataset's version is one of what its cases read: its own documents, and its cases' days with the articles they have.
The stages after corpus, except human, record the version of their dataset in their funnel (``pipeline/funnel.py``). A run that
changes it makes them stale: ``to_run_again`` names them. What another dataset adds does not change it.
"""

import hashlib
import json
from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass
from datetime import datetime, timezone

from dataset_creation.external import forecast_news, news
from dataset_creation.pipeline.funnel import cases_signature, uses_pool
from dataset_creation.pipeline.paths import STAGES, DatasetPaths, stage_root
from dataset_creation.schema import Case, Doc
from dataset_creation.shared.pool import store
from dataset_creation.stages.reference.contract import Hooks
from dataset_creation.windows import Days
from utils.io import iter_jsonl, read_json, write_json
from utils.normalize import shift

OUTSIDE = "outside_news"   # the reason of a case forecast-news cannot serve


@dataclass
class Plan:
    """What is to be stored."""

    cases: dict[str, list[Case]]              # dataset -> every case read
    news: dict[str, bool]                     # dataset -> has it news?
    days: Days
    buffer: int
    opts: dict                                # of ``news``: which articles are usable
    workers: int
    known: dict[str, str]                     # case_id -> the day its outcome became known; a case without one is not in it

    def eligible(self, dataset: str) -> list[Case]:
        return [c for c in self.cases[dataset] if c.kept]

    def spans(self, case: Case) -> tuple[tuple[str, str], tuple[str, str]]:
        """The first and the last day of what can be read before its outcome (stages reference and relevance), and of what stage causes reads."""
        known = self.known[case.case_id]
        return (self.days.group(known)[0], shift(known, -self.buffer)), self.days.after_outcome(known)

    def dated(self, dataset: str) -> list[Case]:
        """Its cases that have days: stage reference takes one without ``known`` out of Task 2."""
        return [c for c in self.eligible(dataset) if c.case_id in self.known]

    def news_days(self, dataset: str) -> set[str]:
        """The forecast-news days of its cases. None for a dataset without news."""
        cases = self.dated(dataset) if self.news[dataset] else []
        return set(forecast_news.days_needed(self.days.group(self.known[c.case_id]) for c in cases))

    def mark_outside(self) -> dict[str, int]:
        """Marks the cases forecast-news cannot serve: the repository has no day at all of those before the outcome was known, or none of
        those after it. A day that was not downloaded yet does not count. Returns dataset -> how many."""
        absent, out = forecast_news.absent_days(), Counter()
        for dataset in self.cases:
            for c in self.dated(dataset) if self.news[dataset] else ():
                if any(all(d in absent for d in forecast_news.days_between(*span)) for span in self.spans(c)):
                    c.leave("corpus", OUTSIDE)
            out[dataset] = len(self.outside(dataset))
        return dict(out)

    def outside(self, dataset: str) -> list[str]:
        return [c.case_id for c in self.cases[dataset] if c.reason == f"corpus/{OUTSIDE}"]


def known_days(ctx, cases: list[Case]) -> dict[str, str]:
    """case_id -> the day its outcome became known, as in the steps prepare and rules of stage reference."""
    hooks, docs, cfg, out = Hooks.of(ctx.dataset), ctx.read_documents(), ctx.cfg["reference"], {}
    for case in cases:
        if known := hooks.known(case):
            out[case.case_id] = min(known, hooks.rules(case, cfg, docs).known or known)
    return out


def plan(contexts: dict) -> Plan:
    """``contexts``: dataset -> its ``StageContext``. The days and the options of ``news`` are the same for all."""
    cfg = next(iter(contexts.values())).cfg
    days, buffer = Days.of(cfg["corpus"]), int(cfg["relevance"]["buffer_days"])
    if days.before < buffer:
        raise ValueError(f"--days-before {days.before}: must be at least relevance.buffer_days ({buffer})")
    cases = {d: ctx.read_input() for d, ctx in contexts.items()}
    known = {case_id: day for d, ctx in contexts.items() for case_id, day in known_days(ctx, ctx.eligible(cases[d])).items()}
    p = Plan(cases, {d: bool(ctx.cfg["news"].get("use", True)) for d, ctx in contexts.items()},
             days, buffer, news.options(cfg), int(cfg["news"].get("workers", news.WORKERS)), known)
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
    wanted, recovered = {i for c in cases for i in c.doc_ids()}, DatasetPaths(dataset).docs_file("corpus")
    texts = {r["doc_id"]: r for r in iter_jsonl(recovered)} if recovered.is_file() else {}
    return [Doc(**texts.get(raw["doc_id"], raw)) for raw in iter_jsonl(DatasetPaths(dataset).docs_file("questions")) if raw["doc_id"] in wanted]


def fill(p: Plan) -> dict:
    """Stores the days; returns how many there are and were read now."""
    return news.fill(set().union(*(p.news_days(d) for d in p.cases)), p.opts, p.workers, store.stored, store.write_day)


def describe(p: Plan) -> tuple[dict, dict]:
    """(the manifest without its ``version``, which ``save`` adds; the counts: of each dataset, in ``datasets``, and of all)."""
    days = {d: p.news_days(d) for d in p.cases}
    all_days = set().union(*days.values())
    heads = {d: head for d in sorted(all_days) if (head := store.head_of(d))}

    datasets, counts = {}, {}
    for dataset in p.cases:
        docs = own_documents(dataset, p.eligible(dataset))
        with_text = [d for d in docs if d.text.strip()]
        h = hashlib.sha1()
        for row in sorted(json.dumps([d.doc_id, d.available, d.url, d.title, d.text]) for d in docs):
            h.update(row.encode())
        for c in p.dated(dataset):   # its days, also when they have no article
            h.update(json.dumps([c.case_id, p.spans(c)]).encode())
        for day in sorted(days[dataset] & set(heads)):
            h.update(f"{day}{heads[day]['hash']}".encode())
        datasets[dataset] = {"version": h.hexdigest()[:12], "cases": cases_signature(DatasetPaths(dataset))}
        stored = days[dataset] & set(heads)
        counts[dataset] = {"own_documents": len(with_text), "without_text": len(docs) - len(with_text),
                           "news_days": {"wanted": len(days[dataset]), "stored": len(stored)}, "articles": sum(heads[d]["counts"]["usable"] for d in stored)}
    return ({"days": p.days.as_dict(), "buffer_days": p.buffer, "settings": news.settings(p.opts), "datasets": datasets},
            {"datasets": counts, "articles": sum(head["counts"]["usable"] for head in heads.values()), "news_days": len(heads)})


def save(manifest: dict, done: Collection[str]) -> dict:
    """Writes the manifest, with the datasets that are ``done`` only; returns it."""
    datasets = {d: part for d, part in manifest["datasets"].items() if d in done}
    manifest = {"version": hashlib.sha1("".join(datasets[d]["version"] for d in sorted(datasets)).encode()).hexdigest()[:12],
                "built": datetime.now(timezone.utc).isoformat(timespec="seconds"), **manifest, "datasets": datasets}
    write_json(store.MANIFEST_FILE, manifest)
    return manifest
