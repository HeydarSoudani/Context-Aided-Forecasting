"""Stage source, step 4, complete: what a release withholds, fetched again and verified.

For a dataset with a ``complete.py`` (worldreasoner: article text and Polymarket wording; reform:
the documents named by URL only):

  fetch    everything that needs our forecast-news download or the network, within ``max_hours``.
           Resumable: every result is saved as it comes, and a run skips what is done, so a run
           after a complete one takes seconds. Without internet only the forecast-news lookup runs.
  apply    what was recovered so far goes into the loaded cases and documents, whether or not
           ``fetch`` ran (``enabled: false``, no internet, time over).

Options: ``datasets.<name>.source.complete`` in the config over the module's ``DEFAULTS``.
Metrics, in the funnel under ``complete``: what each pass did, how far the recovery is, and
``finished``; false means: run stage source again to continue.
"""

from dataset_creation import registry
from dataset_creation.pipeline import console
from dataset_creation.pipeline.context import StageContext
from dataset_creation.recovery.passes import Budget
from dataset_creation.schema import Case, Doc


def options(ctx: StageContext, module) -> dict:
    return {**module.DEFAULTS, **(((ctx.cfg.get("source") or {}).get("complete")) or {})}


def run(ctx: StageContext, cases: list[Case], docs: list[Doc], online: bool) -> tuple[dict | None, str]:
    """(the step's metrics or None when the dataset has nothing to complete, the line to print)."""
    module = registry.step(ctx.dataset, "complete")
    if module is None:
        return None, "nothing to complete"
    opts = options(ctx, module)
    metrics: dict = {"enabled": bool(opts["enabled"])}
    note = ""
    if opts["enabled"]:
        console.line(ctx.dataset, f"fetching what the release withholds (at most {opts['max_hours']} h) ...")
        budget = Budget(opts["max_hours"])
        metrics["network"] = online
        if not online:
            console.detail("no internet here: only the forecast-news lookup runs")
        metrics.update(module.fetch(cases, docs, opts, budget, online))
        metrics["hours"] = budget.hours()
        if not metrics["finished"]:
            note = "; NOT finished (" + ("no internet" if not online else "time budget") + "): run stage source again"
    else:
        note = "; fetching disabled in the config"
    module.apply(cases, docs)
    metrics.update(module.report(cases, docs, opts))
    return metrics, module.summary(metrics) + note
