"""Stage reference, step write: the stage's files, in data_build/2_reference/<dataset>/.

    cases.jsonl    every case read; those with a y_hat carry ``reference``, ``t0`` and ``deviation``, the
                   others ``task2_excluded``; ``meta.reference`` says how each was decided
    passages.jsonl what the judge reads: one row per passage of a case, with its target and answer form
    judged.jsonl   every passage with the judge's answer and what came of it (only when it ran)
    to_check.jsonl one row per case with a y_hat, to check it and T0 by reading: question, y, y_hat with its
                   quote, source and date, T0, the day the outcome was known, the part that found it,
                   and, when the rules found it and the judge read it too, what the judge's statements
                   say at T0
    sample.jsonl, funnel.json   written by the runner from what this step returns (report.py)
"""

import generator
from dataset_creation.pipeline.funnel import StageResult
from dataset_creation.stages.reference import judge, report
from dataset_creation.stages.reference.work import State
from utils import console
from utils.io import write_jsonl


def run(state: State) -> StageResult:
    ctx = state.ctx
    ctx.write_output(state.cases)
    folder = ctx.paths.stage_dir(ctx.stage)
    for name in ("passages.jsonl", "to_label.jsonl", "judged.jsonl", "candidates.jsonl"):
        (folder / name).unlink(missing_ok=True)   # of an earlier run
    write_jsonl(folder / "to_check.jsonl", (report.check_view(c) for c in state.kept))
    if state.passages:
        write_jsonl(folder / "passages.jsonl", (p.shown() for p in state.passages))
    if state.by_judge is not None:
        write_jsonl(folder / "judged.jsonl", judge.rows(state.passages))
    console.line(ctx.dataset, f"-> {ctx.paths.stage_dir(ctx.stage)}")
    result = ctx.result(state.cases, state.cases, metrics=report.metrics(state))
    result.config = {**state.cfg, "llm": generator.describe(ctx.cfg["llm"]) if state.calls else None}
    return result
