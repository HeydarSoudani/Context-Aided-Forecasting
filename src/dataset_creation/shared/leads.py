"""Leads: what a dataset's own annotations say about a case, in one form for every stage.

A lead is a pointer, never a proof: a y_hat or a cause still needs its quote, a development its gold document. What comes
of a lead carries a mark (``annotated``), so that results can be told with and without the annotations.

  kind          what it is                                      used by
  expectation   a sentence on what was expected, and its        stage reference: these documents are read first
                articles                                        (candidates.py). The judge is not told
  cause         the dataset's own statement of why              stage causes, step select: a cause quoted from it is
                                                                marked ``annotated`` and put before the others
  event         a dated event the dataset ties to the outcome   stage causes, step link: a development of the cause it
                                                                led to (``annotated``)

Which documents are judged in stage relevance does not depend on leads, nor is its judge told of them: that would bias
the labels. The annotations were made knowing the outcome; so code uses the date of an event, and no lead is ever shown
to a judge of documents.

A dataset gives its leads in ``datasets/<name>/leads.py``: ``leads(case) -> list[Lead]``, of every kind it has (default:
none). It reads ``case.intermediate``, which stage source fills.

    python -m dataset_creation.shared.leads [--days-before 120]     # how many there are, per dataset; no LLM
"""

import re
from collections import Counter
from dataclasses import dataclass

from dataset_creation import registry
from dataset_creation.shared.text import title_key
from dataset_creation.schema import Case
from utils.normalize import shift

EXPECTATION, CAUSE, EVENT = KINDS = ("expectation", "cause", "event")
MIN_TITLE_WORDS = 4   # a shorter title ("Weekly column") does not tell an article from another


def _titles(title: str) -> set[str]:
    """A title as it is compared, also without the name of the paper at its end (" - CNBC")."""
    return {k for t in (title, re.split(r"\s+[-|–—]\s+(?=[^-|–—]*$)", title)[0])
            if len((k := title_key(t, "")).split()) >= MIN_TITLE_WORDS}


@dataclass(frozen=True)
class Lead:
    lead_id: str                   # unique in its case
    kind: str                      # one of KINDS
    text: str                      # one statement
    date: str | None = None        # the day it happened (an event)
    detail: str = ""               # more about it, for step link
    doc_ids: tuple[str, ...] = ()  # the documents it rests on, as the dataset says
    titles: tuple[str, ...] = ()   # the titles of those that are no document of the case: looked for among its articles
    key: bool = False              # the dataset calls it a key event

    def rests_on(self, doc_id: str, title: str = "") -> bool:
        return doc_id in self.doc_ids or any(_titles(title) & _titles(t) for t in self.titles)


class Hooks(registry.DatasetHooks):
    MODULE = "leads"

    @staticmethod
    def leads(case: Case) -> list[Lead]:
        return []


def leads_of(case: Case, kind: str) -> list[Lead]:
    """The leads of one kind of a case: the only way a stage gets them. Needs the whole case (``intermediate``)."""
    if kind not in KINDS:
        raise ValueError(f"unknown kind of lead {kind!r}; expected one of {KINDS}")
    return [x for x in Hooks.of(case.dataset).leads(case) if x.kind == kind and x.text.strip()]


def events_before(case: Case, days_before: int) -> list[Lead]:
    """The events from T0 - ``days_before`` to T0 (that day counts), by date. One without a date is left out."""
    first = shift(case.t0, -days_before)
    return sorted((x for x in leads_of(case, EVENT) if x.date and first <= x.date <= case.t0), key=lambda x: (x.date, x.lead_id))


def count(cases: list[Case], days_before: int) -> dict:
    """What the cases have: per kind the leads and the cases with one; of those with a T0, the events in the window."""
    out = {"cases": len(cases)}
    for kind in KINDS:
        n = [len(leads_of(c, kind)) for c in cases]
        out[kind] = {"leads": sum(n), "cases": sum(map(bool, n))}
    events = [events_before(c, days_before) for c in cases if c.t0 and c.task2_excluded is None]
    out["cases_with_t0"] = len(events)
    out["events_before_t0"] = {"leads": sum(map(len, events)), "key": sum(x.key for e in events for x in e), "cases": sum(map(bool, events))}
    out["events_per_case"] = dict(sorted(Counter(map(len, events)).items()))
    return out


def main() -> None:
    import argparse
    import json

    from dataset_creation import windows
    from dataset_creation.pipeline.paths import DatasetPaths
    from utils.io import iter_jsonl

    ap = argparse.ArgumentParser(description="Count the leads of every dataset (cases of stage source; T0 of stage reference).")
    ap.add_argument("--days-before", type=int, default=windows.BEFORE)
    args = ap.parse_args()
    for name in registry.DATASETS:
        paths = DatasetPaths(name)
        if not paths.stage_file("source").is_file():
            print(f"{name}: stage source has not run")
            continue
        cases = [Case.from_dict(r) for r in iter_jsonl(paths.stage_file("source"))]
        rows = {r["case_id"]: r for r in iter_jsonl(paths.stage_file("reference"))} if paths.stage_file("reference").is_file() else {}
        for c in cases:
            if c.case_id in rows and c.task2_excluded is None:
                registry.stage("reference").apply(c, rows[c.case_id])
        print(f"{name}: {json.dumps(count(cases, args.days_before))}")


if __name__ == "__main__":
    main()
