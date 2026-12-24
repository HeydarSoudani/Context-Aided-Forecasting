"""Stage causes, step write: the stage's files, in data_build/3_causes/<dataset>/.

    causes.jsonl       one row per case the stage worked on (``report.row``); the stages after read the cases
                       with these rows laid over them (``report.apply``)
    cases/<case>.json  one file per case, to read by hand (``report.case_view``); which first: ``to_read`` of
                       funnel.json
    funnel.json        counts by step, the result, the LLM calls, config, progress (written by the runner)
    llm_cache.jsonl    the cache of the LLM calls, not a result
A --limit run writes them whole too: the cases done before, from the cache, and the new ones.
"""

import generator
from dataset_creation.pipeline import case_files
from dataset_creation.pipeline.funnel import StageResult
from dataset_creation.stages.causes import report
from dataset_creation.stages.causes.work import State


def run(state: State) -> StageResult:
    ctx = state.ctx
    rows = ctx.write_rows(state.cases, (report.row(w) for w in state.works))
    views = {w.case.case_id: w for w in state.works}
    files = case_files.write(ctx, state.eligible, lambda case: report.case_view(views[case.case_id]))
    result = ctx.result(state.cases, state.cases)
    result.sections = report.sections(state)
    state.steps["write"] = {"folder": str(ctx.paths.stage_dir(ctx.stage)), "causes.jsonl": f"{rows:,} rows",
                            "cases/": f"{files:,} files"}   # for the log only
    result.sample = False   # the files of cases/ are what is read
    result.config = {**state.cfg, "llm": generator.describe(ctx.cfg["llm"])}
    return result
