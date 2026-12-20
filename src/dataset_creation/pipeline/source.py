"""Stage source: the release, completed, in one format for every dataset, and the validity checks.

One command does it all, per dataset or for ``--dataset all``; each step skips what is done:
  0. Download (``download``): the release into data_raw/<dataset>/, from its hub when it has
     one (openforesight, worldreasoner, drcik); else it says what to place where (reform).
  0b. Complete (``complete``, if the dataset has one): fill in what the release withholds, e.g.
     WorldReasoner's article text and Polymarket wording (``datasets.<name>.source.complete`` in
     the config; resumable, time-budgeted). Its metrics go to the funnel under ``complete``;
     ``complete.finished`` false means: run stage source again to continue.
  1. Load: the loader of the dataset (``datasets/<name>/source.py``) maps the release's
     own keys to ours. It records and does not interpret: no T0, no pre- or post-T0
     label. A field the dataset lacks stays empty; the only fields built here are
     template-based and listed in ``case.derived``.
  2. Check (``checks.py``): a case without a question or a resolution date, with an
     answer that does not fit its type, or a duplicate, is valid for neither task and
     is removed. A case whose answer the release withholds is kept and taken out of
     Task 2 (``task2_excluded = "source/no_answer"``).

Writes, in ``source/``:
    cases.jsonl      the valid cases
    removed.jsonl    the removed cases, each with its reason
    documents.jsonl  the documents of all loaded cases, each once (those of removed
                     cases too: they are still corpus material)

This is the only stage that removes cases.

Metrics, on everything loaded (so they show what the release gives): cases per split;
cases with each field; answer types; range of T1; derived fields; documents (with
text, dated, synthetic, available by design); document references per role;
documents per case. On the removals: cases removed per split.
"""

from collections import Counter
from statistics import median

from dataset_creation.pipeline import checks
from dataset_creation.pipeline.funnel import StageResult
from dataset_creation.schema import ANSWER_TYPES, ROLES, Case, Doc

FIELDS = ("question", "answer", "options", "background", "resolution_criteria", "question_start", "t1",
          "docs", "intermediate")


def check(cases: list[Case], docs: list[Doc]) -> None:
    """The loader's output must be consistent before anything is written."""
    case_ids, doc_ids = Counter(c.case_id for c in cases), Counter(d.doc_id for d in docs)
    for name, ids in (("case", case_ids), ("document", doc_ids)):
        dup = [i for i, n in ids.items() if n > 1]
        if dup:
            raise ValueError(f"duplicate {name} ids, e.g. {dup[:3]}")
    for c in cases:
        if c.answer_type not in ANSWER_TYPES:
            raise ValueError(f"{c.case_id}: answer_type {c.answer_type!r} not in {ANSWER_TYPES}")
        for ref in c.docs:
            if ref.role not in ROLES:
                raise ValueError(f"{c.case_id}: role {ref.role!r} not in {ROLES}")
            if ref.doc_id not in doc_ids:
                raise ValueError(f"{c.case_id}: document {ref.doc_id!r} is not in the documents")


def metrics(cases: list[Case], docs: list[Doc], info: dict) -> dict:
    per_case = sorted(len(c.docs) for c in cases)
    t1 = sorted(c.t1 for c in cases if c.t1)
    return {
        "source": info,
        "splits": dict(Counter(c.split for c in cases)),
        "has_field": {f: sum(bool(getattr(c, f)) for c in cases) for f in FIELDS},
        "answer_types": dict(Counter(c.answer_type for c in cases).most_common()),
        "t1_range": [t1[0], t1[-1]] if t1 else None,
        "derived": dict(Counter(f for c in cases for f in c.derived)),
        "documents": {
            "n": len(docs),
            "with_text": sum(bool(d.text) for d in docs),
            "dated": sum(d.available is not None for d in docs),
            "synthetic": sum(d.synthetic for d in docs),
            "available_by_design": sum(d.available_by_design for d in docs),
        },
        "doc_refs_by_role": dict(Counter(r.role for c in cases for r in c.docs).most_common()),
        "docs_per_case": {"min": per_case[0], "median": median(per_case), "max": per_case[-1]} if per_case else None,
    }


def run(ctx) -> StageResult:
    ctx.source.download(ctx.paths, ctx.cfg)
    complete = getattr(ctx.source, "complete", None)
    completed = complete(ctx.paths, ctx.cfg, limit=ctx.limit) if complete else None
    cases, docs = ctx.source.load(ctx.paths, ctx.cfg)
    docs = list(docs)
    if ctx.limit is not None:
        cases = cases[:ctx.limit]
        used = {r.doc_id for c in cases for r in c.docs}
        docs = [d for d in docs if d.doc_id in used]
    check(cases, docs)
    kept, removed = checks.split_valid(cases, ctx.cfg, getattr(ctx.source, "CHECKS", None))
    for case in kept:
        if not case.answer.strip():
            ctx.exclude(case, "no_answer")
    ctx.write_output(kept)
    ctx.write_removed(removed)
    ctx.write_documents(docs)
    m = metrics(cases, docs, ctx.source.INFO)
    m["removed_by_split"] = dict(Counter(c.split for c, _ in removed))
    if completed is not None:
        m["complete"] = completed
    return ctx.result(cases, kept, removed=Counter(reason for _, reason in removed), metrics=m)
