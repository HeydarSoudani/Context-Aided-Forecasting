"""Stage corpus, step texts: the text of the own documents a release names by URL only (datasets/<name>/texts.py), for the cases
on the way to Task 2, and of their documents only for those a stage can read (``to_fetch``). Looked up by URL in the forecast-news days that are here, then fetched from the web.

What was recovered is in data_raw/<name>/recovered/. The documents of these cases that were tried are written, whole, to
data_build/1_corpus/<dataset>/documents.jsonl, and the stages from here on read them over those of stage questions
(``StageContext.read_documents``). The file is written only when it changes: it is part of the dataset's version (build.py).

One time budget for all datasets: ``corpus.max_hours`` and ``corpus.reserve_minutes`` of the config (external/recovery/step.py);
what does not fit is left for the next run. Metrics, in the funnel under ``texts``: as step complete of stage questions, and
``dates_to_check``: the documents whose recovered text names a later date than their own (shared/dates.py).
"""

from dataclasses import replace

from dataset_creation.external.recovery import step
from dataset_creation.external.recovery.passes import Budget
from dataset_creation.pipeline.context import StageContext
from dataset_creation.schema import Case, Doc
from dataset_creation.shared.dates import dates_to_check
from dataset_creation.stages.corpus import contract
from dataset_creation.stages.corpus.build import Plan
from utils.io import iter_jsonl
from utils.web import Online


def options(ctx: StageContext, module) -> dict:
    return step.options(module, ctx.cfg["corpus"].get("texts"))


def to_fetch(plan: Plan, dataset: str, docs: dict[str, Doc]) -> list[Case]:
    """The cases with only the documents whose text is of use: those of the days of the case, and what reports its outcome, whose copies are
    left out by their text. The others, and the undated ones, are never read."""
    def wanted(ref, first: str, last: str) -> bool:
        doc = docs.get(ref.doc_id)
        return doc is not None and (ref.role == "outcome" or doc.available_by_design or (doc.available is not None and first <= doc.available <= last))
    return [replace(c, docs=[r for r in c.docs if wanted(r, *plan.days.group(plan.known[c.case_id]))]) for c in plan.dated(dataset)]


def run(ctx: StageContext, plan: Plan, online: Online, budget: Budget) -> tuple[dict | None, str]:
    """Returns (the step's metrics, the line to print)."""
    module = contract.texts(ctx.dataset)
    if module is None:
        return None, "every document that has a text came with it"
    docs = ctx.read_documents()
    cases = to_fetch(plan, ctx.dataset, docs)
    if not cases:
        return None, "no case on the way to Task 2"
    metrics, text = step.run(ctx.dataset, "corpus", module, options(ctx, module), cases, list(docs.values()), online, budget)
    wanted = {i for c in plan.eligible(ctx.dataset) for i in c.doc_ids()}   # also what was recovered before, of other days
    tried = [docs[i] for i in sorted(wanted) if i in docs and "recovery" in docs[i].meta]
    metrics["dates_to_check"] = dates_to_check(cases, tried)
    path = ctx.paths.docs_file(ctx.stage)
    if [d.to_dict() for d in tried] != (list(iter_jsonl(path)) if path.is_file() else []):
        ctx.write_documents(tried)
    return metrics, text
