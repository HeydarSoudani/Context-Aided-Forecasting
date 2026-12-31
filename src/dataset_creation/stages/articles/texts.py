"""Stage articles, step texts: the text of the own documents a release names by URL only (datasets/<name>/texts.py), for the cases
with a T0. Looked up by URL in the forecast-news days that are here, then fetched from the web.

What was recovered is in data_raw/<name>/recovered/. The documents of these cases that were tried are written, whole, to
data_build/2_articles/<dataset>/documents.jsonl, and the stages from here on read them over those of stage questions
(``StageContext.read_documents``). The file is written only when it changes: it is part of the dataset's version (build.py).

One time budget for all datasets: ``articles.max_hours`` and ``articles.reserve_minutes`` of the config (external/recovery/step.py);
what does not fit is left for the next run. Metrics, in the funnel under ``texts``: as step complete of stage questions, and
``dates_to_check``: the documents whose recovered text names a later date than their own (shared/dates.py).
"""

from dataset_creation.external.recovery import step
from dataset_creation.external.recovery.passes import Budget
from dataset_creation.pipeline.context import StageContext
from dataset_creation.schema import Case
from dataset_creation.shared.dates import dates_to_check
from dataset_creation.stages.articles import contract
from utils.io import iter_jsonl
from utils.web import Online


def options(ctx: StageContext, module) -> dict:
    return step.options(module, ctx.cfg["articles"].get("texts"))


def run(ctx: StageContext, cases: list[Case], online: Online, budget: Budget) -> tuple[dict | None, str]:
    """``cases``: those with a T0. Returns (the step's metrics, the line to print)."""
    module = contract.texts(ctx.dataset)
    if module is None:
        return None, "every document that has a text came with it"
    if not cases:
        return None, "no case with a T0"
    docs = ctx.read_documents()
    metrics, text = step.run(ctx.dataset, "articles", module, options(ctx, module), cases, list(docs.values()), online, budget)
    wanted = {i for c in cases for i in c.doc_ids()}
    tried = [docs[i] for i in sorted(wanted) if i in docs and "recovery" in docs[i].meta]
    metrics["dates_to_check"] = dates_to_check(cases, tried)
    path = ctx.paths.docs_file(ctx.stage)
    if [d.to_dict() for d in tried] != (list(iter_jsonl(path)) if path.is_file() else []):
        ctx.write_documents(tried)
    return metrics, text
