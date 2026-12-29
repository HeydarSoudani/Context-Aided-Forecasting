"""One step that fetches what a release withholds, for a dataset that has a module for it: step complete of stage questions
(datasets/<name>/complete.py: wording, prices, dates) and step texts of stage articles (texts.py: the text of documents named by
URL only). Such a module has the parts ``PARTS``:

    DEFAULTS                                     its options (the config goes over them); ``enabled`` is one
    FETCHES = False                              optional: nothing is fetched, only ``apply`` runs
    WAYBACK = False                              optional: it fetches, but not from the Wayback Machine
    fetch(cases, docs, opts, budget, online) -> dict   everything that needs the network; resumable (every result is saved as it
                                                 comes); its metrics, with ``finished``: false means run the stage again
    apply(cases, docs)                           what was recovered so far, into the loaded cases and documents
    report(cases, docs, opts) -> dict            how far the recovery is
    summary(metrics) -> str                      the line to print
"""

import time
from types import ModuleType

from dataset_creation import registry
from dataset_creation.external.recovery.passes import Budget, job_hours_left
from utils import console
from utils.web import Online

PARTS = ("DEFAULTS", "fetch", "apply", "report", "summary")


def module_of(dataset: str, name: str) -> ModuleType | None:
    """The dataset's module ``name``; None when it has none: nothing is withheld."""
    module = registry.module(dataset, name)
    missing = [n for n in PARTS if module is not None and not hasattr(module, n)]
    if missing:
        raise ImportError(f"datasets/{dataset}/{name}.py lacks {', '.join(missing)}")
    return module


def budget(section: dict) -> Budget:
    """The step's time, one for all datasets: ``max_hours`` of the stage's section of the config and, inside a Slurm job, never
    more than the job's time left minus ``reserve_minutes``, so that the steps after it always run."""
    hours, left = section.get("max_hours"), job_hours_left()
    if left is not None:
        usable = max(0.0, left - section.get("reserve_minutes", 30) / 60)
        hours = usable if hours is None else min(hours, usable)
    return Budget(None if hours is None else round(hours, 2))


def note(online: Online, budget: Budget) -> str:
    """What the step starts with, for its line."""
    return " ".join(filter(None, [str(online), f"time budget {budget.hours:g} h" if budget.hours is not None else ""]))


def options(module: ModuleType, given: dict | None) -> dict:
    return {**module.DEFAULTS, **(given or {})}


def run(dataset: str, stage: str, module: ModuleType, opts: dict, cases: list, docs: list, online: Online, budget: Budget) -> tuple[dict, str]:
    """``fetch``, then ``apply`` (also when nothing could be fetched); returns (the step's metrics, the line to print)."""
    metrics: dict = {"enabled": bool(opts["enabled"])}
    text = ""
    if not getattr(module, "FETCHES", True):   # nothing to fetch (drcik): only apply
        metrics["finished"] = True
    elif opts["enabled"]:
        left = budget.left()
        console.line(dataset, "fetching what the release withholds"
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
            text = f"; NOT finished ({why}): run stage {stage} again"
    else:
        text = "; fetching disabled in the config"
    module.apply(cases, docs)
    metrics.update(module.report(cases, docs, opts))
    return metrics, module.summary(metrics) + text
