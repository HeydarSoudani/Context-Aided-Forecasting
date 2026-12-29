"""Stage questions, step complete: what a release withholds, fetched again and verified.

For a dataset with a ``complete.py`` (contract.py) (worldreasoner: article text, Polymarket wording and prices;
reform: the documents named by URL only; forecast_dojo: the daily prices of its markets; drcik: a date for every document, nothing fetched):

  fetch    everything that needs our forecast-news download or the network, within the time
           budget. Resumable: every result is saved as it comes, and a run skips what is done, so
           a run after a complete one takes seconds. Without the Wayback Machine only the
           forecast-news lookup runs.
  apply    what was recovered so far goes into the loaded cases and documents, whether or not
           ``fetch`` ran (``enabled: false``, no internet, time over).

The time budget is one for the step, shared by the datasets in their order (``budget``):
``questions.max_hours`` of the config, and inside a Slurm job never more than the job's time left
minus ``questions.reserve_minutes``, so that steps check and write always run and the stage's files
are written. What does not fit is left for the next run.

Options: ``datasets.<name>.questions.complete`` in the config over the module's ``DEFAULTS``.
Metrics, in the funnel under ``complete``: what each pass did, how far the recovery is, and
``finished``; false means: run stage questions again to continue.
"""

import time

from dataset_creation.pipeline.context import StageContext
from dataset_creation.schema import Case, Doc
from dataset_creation.stages.questions import contract
from dataset_creation.external.recovery.passes import Budget, job_hours_left
from utils import console
from utils.web import Online


def options(ctx: StageContext, module) -> dict:
    return {**module.DEFAULTS, **(((ctx.cfg.get("questions") or {}).get("complete")) or {})}


def budget(cfg: dict) -> Budget:
    """The step's time budget, from ``questions`` of the config and the job's time left."""
    budget = cfg.get("questions") or {}
    hours, left = budget.get("max_hours"), job_hours_left()
    if left is not None:
        usable = max(0.0, left - budget.get("reserve_minutes", 30) / 60)
        hours = usable if hours is None else min(hours, usable)
    return Budget(None if hours is None else round(hours, 2))


def run(ctx: StageContext, cases: list[Case], docs: list[Doc], online: Online, budget: Budget) -> tuple[dict | None, dict | None, str]:
    """(the step's metrics, the options used, the line to print); the first two are None when the
    dataset has nothing to complete."""
    module = contract.complete(ctx.dataset)
    if module is None:
        return None, None, "nothing to complete"
    opts = options(ctx, module)
    metrics: dict = {"enabled": bool(opts["enabled"])}
    note = ""
    if not getattr(module, "FETCHES", True):   # nothing to fetch (drcik): only apply
        metrics["finished"] = True
    elif opts["enabled"]:
        left = budget.left()
        console.line(ctx.dataset, "fetching what the release withholds"
                     + (f" (at most {left:g} h, the step's time left)" if left is not None else "") + " ...")
        metrics["network"] = {"hub": online.hub, "wayback": online.wayback}
        wayback = online.wayback or not getattr(module, "WAYBACK", True)
        if not wayback:
            console.detail("the Wayback Machine is not reachable from here: only the forecast-news lookup runs")
        start = time.monotonic()
        metrics.update(module.fetch(cases, docs, opts, budget, online))
        metrics["hours"] = round((time.monotonic() - start) / 3600, 2)
        if not metrics["finished"]:
            why = "no Wayback Machine" if not wayback else "time budget" if budget.over() else "a service did not answer"
            note = f"; NOT finished ({why}): run stage questions again"
    else:
        note = "; fetching disabled in the config"
    module.apply(cases, docs)
    metrics.update(module.report(cases, docs, opts))
    return metrics, opts, module.summary(metrics) + note
