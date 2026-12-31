"""Stage questions: its closing table (``table``), its part of ``--status`` (``status``), and the step write
(``write``): the stage's files, in data_build/0_questions/<dataset>/.

    cases.jsonl      every case; one that cannot be used for Task 2 has the reason (``status``, ``reason``)
    documents.jsonl  their documents, each once
    funnel.json      counts, exclusions, metrics, and the config the stage ran with

Metrics, on everything loaded (so they show what the release gives, once completed): cases per
split; cases with each field; answer types; range of T1; derived fields; documents (with text,
dated, synthetic, available by design; how many have ``dates_to_check``: shared/dates.py names them); document references per role; documents per case.
Cases left for Task 2 per split. From the other steps: ``complete``,
``reasons`` (check.py: why cases cannot be used, the exact reasons), ``events``, ``draw`` (Polymarket).
``release``: where the release comes from and its licence.

Config recorded: the dataset's splits, the resolved options
of step complete (the config over the module's defaults) and the step's time budget.
"""

from collections import Counter
from statistics import median

from dataset_creation import registry
from dataset_creation.pipeline import runner
from dataset_creation.pipeline.context import StageContext
from dataset_creation.pipeline.funnel import StageResult
from dataset_creation.pipeline.paths import with_cases
from dataset_creation.schema import Case, Doc
from dataset_creation.shared.dates import dates_to_check
from dataset_creation.stages.questions import complete, contract
from utils import console
from utils.io import iter_jsonl

FIELDS = ("question", "answer", "options", "background", "resolution_criteria", "question_start", "t1",
          "docs", "intermediate")


def metrics(cases: list[Case], docs: list[Doc], info: dict) -> dict:
    per_case = sorted(len(c.docs) for c in cases)
    t1 = sorted(c.t1 for c in cases if c.t1)
    return {
        "release": info,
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
            "dates_to_check": {k: v for k, v in dates_to_check(cases, docs).items() if k != "first"},
        },
        "doc_refs_by_role": dict(Counter(r.role for c in cases for r in c.docs).most_common()),
        "docs_per_case": {"min": per_case[0], "median": median(per_case), "max": per_case[-1]} if per_case else None,
    }


def write(ctx: StageContext, cases: list[Case], docs: list[Doc], extra: dict, used: dict) -> StageResult:
    """``extra``: the metrics of the other steps; ``used``: the config they ran with."""
    ctx.write_output(cases)
    ctx.write_documents(docs)
    m = metrics(cases, docs, registry.dataset(ctx.dataset).INFO)
    m["task2_by_split"] = dict(Counter(c.split for c in ctx.eligible(cases)))
    m.update({k: v for k, v in extra.items() if v is not None})
    result = ctx.result(cases, cases, metrics=m)
    result.config = {"splits": ctx.cfg.get("splits"), **used}
    return result


def table(run) -> None:
    rows = []
    for dataset in run.contexts:
        if dataset in run.failed:
            rows.append([dataset, "FAILED", "", "", "", "", "", run.failed[dataset].split(":")[0]])
            continue
        s, m = run.summaries[dataset], run.summaries[dataset]["metrics"]
        done = m.get("complete")
        rows.append([dataset, s["cases"]["out"], s["task2"]["out"], sum(s["task2"]["pending"].values()), sum(s["task2"]["excluded"].values()), m["documents"]["n"], m["documents"]["with_text"],
                     "-" if done is None else "off" if not done["enabled"] else "finished" if done["finished"]
                     else "NOT finished"])
    console.table(["dataset", "cases", "task 2", "pending", "excluded", "documents", "with text", "complete"], rows)


def status(config, overrides: dict) -> None:
    """Step complete from the files on disk (readable while the stage runs elsewhere)."""
    lines = []
    for dataset in with_cases():
        ctx = runner.context(dataset, "questions", config, overrides=overrides)
        if not ctx.paths.stage_file("questions").is_file():
            continue
        cases = [Case.from_dict(r) for r in iter_jsonl(ctx.paths.stage_file("questions"))]
        module = contract.complete(dataset)
        if module is not None:
            docs = list(ctx.read_documents().values())
            lines.append(f"      {dataset:<14} " + module.summary(module.report(cases, docs, complete.options(ctx, module))))
    if lines:
        print("  complete  what was recovered so far:")
        print("\n".join(lines))
    print("  write     per dataset:")
