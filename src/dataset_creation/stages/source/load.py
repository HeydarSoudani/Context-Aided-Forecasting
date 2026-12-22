"""Stage source, step 2, load: each release as it is, in our format (``schema.py``).

The dataset's loader (``datasets/<name>/source/load.py``) maps the release's own keys to ours. It records
and does not interpret: no T0, no pre- or post-T0 label. A field the dataset lacks stays empty;
the only fields built here are template-based and listed in ``case.derived``. What a release
withholds (text, wording) is still missing after this step: step complete adds it.
"""

from collections import Counter

from dataset_creation.pipeline.context import StageContext
from dataset_creation.schema import ANSWER_TYPES, ROLES, Case, Doc
from dataset_creation.stages.source import contract


def consistent(cases: list[Case], docs: list[Doc]) -> None:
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


def run(ctx: StageContext) -> tuple[list[Case], list[Doc]]:
    cases, docs = contract.load(ctx.dataset)(ctx.cfg)
    docs = list(docs)
    if ctx.limit is not None:
        cases = cases[:ctx.limit]
        used = {r.doc_id for c in cases for r in c.docs}
        docs = [d for d in docs if d.doc_id in used]
    consistent(cases, docs)
    return cases, docs
