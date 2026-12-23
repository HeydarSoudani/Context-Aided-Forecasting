"""Stage source: its closing table, and its part of ``--status``."""

from dataset_creation import registry
from dataset_creation.corpora import forecast_news as corpus_fn
from dataset_creation.schema import Case, Doc
from dataset_creation.stages.source import complete, contract, forecast_news
from utils import console
from utils.io import iter_jsonl


def table(run) -> None:
    rows = []
    for dataset in run.contexts:
        if dataset in run.failed:
            rows.append([dataset, "FAILED", "", "", "", "", run.failed[dataset].split(":")[0]])
            continue
        s, m = run.summaries[dataset], run.summaries[dataset]["metrics"]
        done = m.get("complete")
        rows.append([dataset, s["cases"]["in"], s["cases"]["out"], s["task2"]["out"], m["documents"]["n"], m["documents"]["with_text"],
                     "-" if done is None else "off" if not done["enabled"] else "finished" if done["finished"]
                     else "NOT finished"])
    console.table(["dataset", "cases", "kept", "task 2", "documents", "with text", "complete"], rows)


def status(config) -> None:
    """Steps 3 and 4 from the files on disk (readable while the stage runs elsewhere)."""
    from dataset_creation.pipeline import runner   # the runner imports the stages

    have, absent, days = set(corpus_fn.local_days()), corpus_fn.absent_days(), set()
    lines = []
    for dataset in registry.DATASETS:
        ctx = runner.context(dataset, "source", config)
        if not ctx.paths.stage_file("source").is_file():
            continue
        cases = [Case.from_dict(r) for r in iter_jsonl(ctx.paths.stage_file("source"))]
        days.update(forecast_news.days_of(cases, ctx.cfg))
        module = contract.complete(dataset)
        if module is not None:
            docs = [Doc(**r) for r in iter_jsonl(ctx.paths.docs_file("source"))]
            lines.append(f"      {dataset:<14} " + module.summary(module.report(cases, docs, complete.options(ctx, module))))
    missing = len(days - have - absent)
    print(f"  3 forecast-news  {len(days & have):,}/{len(days):,} days present; {len(days & absent)} not in the "
          f"repository" + (f"; {missing} MISSING" if missing else ""))
    print("  4 complete       what was recovered so far:")
    print("\n".join(lines) or "      (stage source has not run)")
    print("  7 write          per dataset:")
