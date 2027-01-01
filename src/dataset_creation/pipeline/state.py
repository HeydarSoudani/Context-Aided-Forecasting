"""What the stages per dataset have in common (reference, causes, relevance, release, human).

    StageState    the run of one dataset, as the steps of a stage hand it on (``runner.run_steps``); each
                  stage adds its own fields (stages/<stage>/work.py)
    write_stage   the last step: the rows, one file per case to read (not of reference), and the stage's result
    need_llm      for a stage that is made of LLM steps
    by_grade      the grades of a passage judge, counted
"""

from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Iterable

import generator
from dataset_creation.pipeline import samples
from dataset_creation.pipeline.context import StageContext
from dataset_creation.pipeline.funnel import StageResult
from dataset_creation.schema import Case


@dataclass
class StageState:
    ctx: StageContext
    cfg: dict                          # the stage's section of the config
    cases: list[Case]                  # every case read
    eligible: list[Case]               # those still on the way to Task 2 when the stage started: each gets a row
    steps: dict[str, dict] = field(default_factory=dict, kw_only=True)    # step -> its counts: printed after it, and ``steps`` of funnel.json
    reasons: Counter = field(default_factory=Counter, kw_only=True)       # exact reason -> cases taken out so far

    def exclude(self, case: Case, reason: str) -> None:
        """The case leaves Task 2 at this stage."""
        self.ctx.exclude(case, reason)
        self.reasons[reason] += 1


def need_llm(ctx: StageContext) -> None:
    if not ctx.cfg["llm"].get("backend"):
        raise RuntimeError(f"stage {ctx.stage} reads its passages with an LLM: run it with --llm-backend api or vllm")


def by_grade(answers: Iterable) -> dict[str, int]:
    """How many answers have each grade, from 3 down to 0 (None, a failed call: not counted)."""
    n = Counter(a.grade for a in answers if a is not None)
    return {str(g): n[g] for g in (3, 2, 1, 0)}


def write_stage(state: StageState, rows: Iterable[dict], view: Callable[[Case], dict | None] | None, sections: dict,
                llm: bool = True) -> StageResult:
    """<stage>.jsonl (``rows``) and cases/ (``view`` of every eligible case; None: no file. Stage reference has no ``view``: no cases/); returns the stage's result with its
    blocks of funnel.json (``sections``). ``llm``: did the stage use one (recorded in its config)?"""
    ctx = state.ctx
    written = ctx.write_rows(state.cases, rows)
    files = {"cases/": f"{samples.write_case_files(ctx, state.eligible, view):,} files"} if view else {}
    result = ctx.result(state.cases, state.cases)
    result.sections = sections
    state.steps["write"] = {"folder": str(ctx.paths.stage_dir(ctx.stage)), **{name: f"{n:,} rows" for name, n in written.items()}, **files}   # for the log only
    result.config = {**state.cfg, "llm": generator.describe(ctx.cfg["llm"]) if llm else None}
    return result
