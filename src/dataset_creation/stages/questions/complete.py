"""Stage questions, step complete: what a release withholds of its questions, fetched again, for a dataset with a ``complete.py``
(contract.py): worldreasoner: the wording and the daily prices of its Polymarket questions; forecast_dojo: the daily prices of its
markets; drcik: a date for every document, nothing fetched. The text of documents is not fetched here but by stage articles (step
texts), for the cases that have a T0.

What was recovered so far goes into the loaded cases whether or not anything could be fetched. How the step runs, and its time
budget (``questions.max_hours`` and ``questions.reserve_minutes`` of the config): external/recovery/step.py. Options:
``datasets.<name>.questions.complete`` in the config over the module's ``DEFAULTS``. Metrics, in the funnel under ``complete``: what
was done, how far the recovery is, and ``finished``; false means: run stage questions again to continue.
"""

from dataset_creation.external.recovery import step
from dataset_creation.external.recovery.passes import Budget
from dataset_creation.pipeline.context import StageContext
from dataset_creation.schema import Case, Doc
from dataset_creation.stages.questions import contract
from utils.web import Online


def options(ctx: StageContext, module) -> dict:
    return step.options(module, (ctx.cfg.get("questions") or {}).get("complete"))


def run(ctx: StageContext, cases: list[Case], docs: list[Doc], online: Online, budget: Budget) -> tuple[dict | None, dict | None, str]:
    """(the step's metrics, the options used, the line to print); the first two are None when the
    dataset has nothing to complete."""
    module = contract.complete(ctx.dataset)
    if module is None:
        return None, None, "nothing to complete"
    opts = options(ctx, module)
    metrics, text = step.run(ctx.dataset, "questions", module, opts, cases, docs, online, budget)
    return metrics, opts, text
