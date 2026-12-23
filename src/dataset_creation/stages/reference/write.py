"""Stage reference, step write: the stage's files, in data_build/2_reference/<dataset>/. Each thing is
written once.

    reference.jsonl    one row per case the stage worked on, with what it decided and nothing the case
                       already holds (0_source/<dataset>/cases.jsonl): the exclusion, y, y_hat, T0, the
                       deviation (``report.row``). The stages after read the cases with these rows laid
                       over them (``report.apply``)
    cases/<case>.json  one file per case of reference.jsonl, to read by hand: the question, the decision,
                       what the rules said, the judge's question, the timeline, and every passage the judge
                       reads with its answer (``report.case_view``; the name: ``paths.case_name``).
                       Which to read first: ``to_read`` of funnel.json
    funnel.json        counts by step, the result, the LLM calls, config, progress (written by the runner
                       from what this step returns: ``report.sections``)
    cache/llm.jsonl    the cache of the LLM calls, not a result (pipeline/llm_calls.py)
A --limit run writes them whole too: the cases done before, worked on again, and the new ones.
"""

from collections import defaultdict

import generator
from dataset_creation.pipeline.funnel import StageResult
from dataset_creation.pipeline.paths import case_name
from dataset_creation.stages.reference import report
from dataset_creation.stages.reference.work import State
from utils.io import write_readable


def case_files(state: State) -> int:
    """cases/: one file per case on its way to Task 2 when the stage started; the files of an earlier
    run that no case of this one has are removed."""
    folder = state.ctx.paths.cases_dir(state.ctx.stage)
    work = {w.case.case_id: w for w in state.todo}
    passages = defaultdict(list)
    for p in state.passages:
        passages[p.case_id].append(p)
    names: dict[str, str] = {}
    for case in state.eligible:
        name = f"{case_name(case.case_id)}.json"
        if name in names:
            raise RuntimeError(f"{case.case_id} and {names[name]} have the same file name ({name}): paths.case_name")
        names[name] = case.case_id
        write_readable(folder / name, report.case_view(case, work.get(case.case_id), passages[case.case_id], state.calls is not None))
    for old in folder.glob("*.json"):
        if old.name not in names:
            old.unlink()
    return len(names)


def run(state: State) -> StageResult:
    ctx = state.ctx
    rows = ctx.write_rows(state.cases, (report.row(c) for c in state.eligible))
    files = case_files(state)
    result = ctx.result(state.cases, state.cases)
    result.sections = report.sections(state)
    state.steps["write"] = {"folder": str(ctx.paths.stage_dir(ctx.stage)), "reference.jsonl": f"{rows:,} rows",
                            "cases/": f"{files:,} files"}   # for the log only
    result.sample = False   # the files of cases/ are what is read
    result.config = {**state.cfg, "llm": generator.describe(ctx.cfg["llm"]) if state.calls else None}
    return result
