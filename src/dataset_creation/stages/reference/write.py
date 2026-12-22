"""Stage reference, step write: the stage's files, in data_build/2_reference/<dataset>/.

    cases.jsonl    every case read; those with a y_hat carry ``reference``, ``t0`` and ``deviation``, the
                   others ``task2_excluded``; ``meta.reference`` says how each was decided
    judged.jsonl   what the judge returned for the cases it was asked about (only when it ran)
    sample.jsonl, funnel.json   written by the runner from what this step returns (report.py)
"""

from dataclasses import asdict

import llm
from dataset_creation.pipeline.funnel import StageResult
from dataset_creation.stages.reference import report
from dataset_creation.stages.reference.work import State
from utils import console
from utils.io import write_jsonl


def run(state: State) -> StageResult:
    ctx = state.ctx
    ctx.write_output(state.cases)
    file = ctx.paths.stage_dir(ctx.stage) / "judged.jsonl"
    file.unlink(missing_ok=True)   # of an earlier run
    if state.by_judge is not None:
        write_jsonl(file, ({"case_id": w.case.case_id, **asdict(w.found)} for w in state.judged))
    console.line(ctx.dataset, f"-> {ctx.paths.stage_dir(ctx.stage)}")
    result = ctx.result(state.cases, state.cases, metrics=report.metrics(state))
    result.config = {**state.cfg, "llm": llm.describe(ctx.cfg["llm"]) if state.calls else None}
    return result
