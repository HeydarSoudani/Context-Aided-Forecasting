"""Stage questions, steps 1 and 2: each release into data_raw/<dataset>/, then as it is, in our format.

Step 1, download (``download``): from its hub when it has one (openforesight, worldreasoner, drcik); else the
dataset's module says what to place where (reform). A release already there is not fetched again.

Step 2, load (``run``): into the records of ``schema.py``.

The dataset's loader (``datasets/<name>/questions.py``) maps the release's own keys to ours. It records
and does not interpret: no T0, no pre- or post-T0 label. A field the dataset lacks stays empty;
the only fields built here are template-based and listed in ``case.derived``. What a release
withholds is still missing after this step: step complete adds the wording and the prices, stage articles the text of documents.
"""

from collections import Counter

from dataset_creation.pipeline.context import StageContext
from dataset_creation.schema import ANSWER_TYPES, ROLES, Case, Doc
from dataset_creation.stages.questions import contract


def download(ctx: StageContext) -> str:
    return contract.download(ctx.dataset)(ctx.cfg)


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
    consistent(cases, docs)
    return cases, docs
