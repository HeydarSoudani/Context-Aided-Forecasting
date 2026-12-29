"""Stage questions: its closing table (``table``), its part of ``--status`` (``status``), and step 7, write
(``write``): the stage's files, in data_build/0_questions/<dataset>/.

    cases.jsonl      the valid cases
    removed.jsonl    the removed cases, each with its reason
    documents.jsonl  the documents of all loaded cases, each once (those of removed
                     cases too: they are still material of the pool)
    sample.jsonl     cases to read by hand
    funnel.json      counts, removals, metrics, and the config the stage ran with

Metrics, on everything loaded (so they show what the release gives, once completed): cases per
split; cases with each field; answer types; range of T1; derived fields; documents (with text,
dated, synthetic, available by design; ``dates_to_check``); document references per role; documents per case. On
the removals: cases removed per split. From the other steps: ``forecast_news``, ``complete``.
``events``, ``draw`` (Polymarket).
``release``: where the release comes from and its licence.

Config recorded: the dataset's splits, what decided its forecast-news days, the resolved options
of step complete (the config over the module's defaults) and the step's time budget.
"""

import re
from collections import Counter
from datetime import date
from statistics import median

from dataset_creation import registry
from dataset_creation.external import forecast_news
from dataset_creation.pipeline import runner
from dataset_creation.pipeline.context import StageContext
from dataset_creation.pipeline.funnel import StageResult
from dataset_creation.pipeline.paths import with_cases
from dataset_creation.schema import Case, Doc
from dataset_creation.stages.questions import complete, contract, external
from utils import console
from utils.io import iter_jsonl

FIELDS = ("question", "answer", "options", "background", "resolution_criteria", "question_start", "t1",
          "docs", "intermediate")


MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
FULL_DATE = re.compile(r"\b(" + "|".join(MONTHS) + r")[a-z]*\.? (\d{1,2})(?: to \d{1,2})?,? (20\d\d)\b", re.I)
LATER_DAYS, MOST_LISTED = 7, 100


def names_later_date(doc: Doc) -> bool:
    """Does the text name a full date more than ``LATER_DAYS`` days after the document's own?"""
    if not doc.available:
        return False
    for month, d, year in FULL_DATE.findall(doc.text):
        try:
            named = date(int(year), MONTHS.index(month.lower()) + 1, int(d))
        except ValueError:
            continue
        if (named - date.fromisoformat(doc.available)).days > LATER_DAYS:
            return True
    return False


def dates_to_check(cases: list[Case], docs: list[Doc]) -> dict:
    """The documents whose text names a later date, the supporting ones first: their date may be wrong, or
    the text speaks of something planned. To look at by hand; nothing is changed."""
    supporting = {r.doc_id for c in cases for r in c.docs if r.role == "supporting"}
    found = sorted((d.doc_id for d in docs if not d.synthetic and names_later_date(d)), key=lambda i: (i not in supporting, i))
    return {"n": len(found), "supporting": sum(i in supporting for i in found), "first": found[:MOST_LISTED]}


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
            "dates_to_check": dates_to_check(cases, docs),
        },
        "doc_refs_by_role": dict(Counter(r.role for c in cases for r in c.docs).most_common()),
        "docs_per_case": {"min": per_case[0], "median": median(per_case), "max": per_case[-1]} if per_case else None,
    }


def write(ctx: StageContext, cases: list[Case], docs: list[Doc], kept: list[Case], removed: list[tuple[Case, str]],
        extra: dict, used: dict) -> StageResult:
    """``extra``: the metrics of the other steps; ``used``: the config they ran with."""
    ctx.write_output(kept)
    ctx.write_removed(removed)
    ctx.write_documents(docs)
    m = metrics(cases, docs, registry.dataset(ctx.dataset).INFO)
    m["removed_by_split"] = dict(Counter(c.split for c, _ in removed))
    m.update({k: v for k, v in extra.items() if v is not None})
    result = ctx.result(cases, kept, removed=Counter(reason for _, reason in removed), metrics=m)
    result.task2_in = len(cases)   # every loaded case is a candidate: step check has already marked those without an answer
    result.config = {"splits": ctx.cfg.get("splits"), **used}
    return result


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


def status(config, overrides: dict) -> None:
    """Steps forecast-news and complete from the files on disk (readable while the stage runs elsewhere)."""
    have, absent, days = set(forecast_news.local_days()), forecast_news.absent_days(), set()
    lines = []
    for dataset in with_cases():
        ctx = runner.context(dataset, "questions", config, overrides=overrides)
        if not ctx.paths.stage_file("questions").is_file():
            continue
        cases = [Case.from_dict(r) for r in iter_jsonl(ctx.paths.stage_file("questions"))]
        days.update(external.days_of(cases, ctx.cfg))
        module = contract.complete(dataset)
        if module is not None:
            docs = list(ctx.read_documents().values())
            lines.append(f"      {dataset:<14} " + module.summary(module.report(cases, docs, complete.options(ctx, module))))
    missing = len(days - have - absent)
    print(f"  forecast-news  {len(days & have):,}/{len(days):,} days present; {len(days & absent)} not in the "
          f"repository" + (f"; {missing} MISSING" if missing else ""))
    if lines:
        print("  complete       what was recovered so far:")
        print("\n".join(lines))
    print("  write          per dataset:")
