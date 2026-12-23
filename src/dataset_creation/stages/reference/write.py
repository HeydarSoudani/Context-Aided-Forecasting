"""Stage reference, step write: the stage's files, in data_build/2_reference/<dataset>/. Each thing is
written once; the files join by ``case_id`` and ``passage``.

    reference.jsonl  one row per case the stage worked on, with what it decided and nothing the case
                     already holds (0_source/<dataset>/cases.jsonl): the exclusion, y, y_hat, T0, the
                     deviation, the timeline, the judge's target (``report.row``). The stages after
                     read the cases with these rows laid over them (``report.apply``)
    passages.jsonl   what the judge reads: one row per passage of a case, with its text (also when
                     the judge does not run)
    judged.jsonl     the judge's answer on each passage and what came of it (only when it ran)
    sample.jsonl     to read by hand: every case with a y_hat, and a sample of the excluded ones
    funnel.json      counts, metrics, config, progress
    (sample.jsonl and funnel.json: written by the runner from what this step returns and report.py;
    llm_cache.jsonl: the cache of the LLM calls, not a result)
A --limit run writes them whole too: the cases done before, worked on again, and the new ones.
"""

import generator
from dataset_creation.pipeline.funnel import StageResult
from dataset_creation.stages.reference import judge, report
from dataset_creation.stages.reference.work import State
from utils import console
from utils.io import write_jsonl


def run(state: State) -> StageResult:
    ctx = state.ctx
    folder = ctx.paths.stage_dir(ctx.stage)
    ctx.write_rows(state.cases, (report.row(c) for c in state.eligible))
    for name in ("passages.jsonl", "judged.jsonl"):
        (folder / name).unlink(missing_ok=True)   # of an earlier run
    if state.passages:
        write_jsonl(folder / "passages.jsonl", (p.shown() for p in state.passages))
    if state.by_judge is not None:
        write_jsonl(folder / "judged.jsonl", judge.rows(state.passages))
    console.line(ctx.dataset, f"-> {folder}")
    result = ctx.result(state.cases, state.cases, metrics=report.metrics(state))
    result.config = {**state.cfg, "llm": generator.describe(ctx.cfg["llm"]) if state.calls else None}
    return result
