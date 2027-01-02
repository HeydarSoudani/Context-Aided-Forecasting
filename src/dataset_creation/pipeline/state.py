"""What the stages per dataset have in common (reference, causes, relevance, release, human).

    StageState    the run of one dataset, as the steps of a stage hand it on (``runner.run_steps``); each
                  stage adds its own fields (stages/<stage>/work.py)
    row_of        the row of a case
    write_stage   the last step: the rows, what the LLM said, and the stage's result
    need_llm      for a stage that is made of LLM steps
    by_grade      the grades of a passage judge, counted
    too_many_failed   did too many calls on the passages of a case fail?

The files of the stages reference, causes, relevance and release are the same, in data_build/<n>_<stage>/<dataset>/:

    <stage>.jsonl     one row per kept case: what the stage decided, and nothing an earlier file has
    excluded.jsonl    one row per case that is out for good, with the reason; no file when there is none
    pending.jsonl     one row per case that waits (for an LLM, a person, another run), with the reason; no file when there is none
    judge.jsonl       one row per case an LLM read: what it said. A passage is named by its ``place`` (shared/passages.py), its text is
                      not repeated. Not of release, which has no LLM
    documents.jsonl   of release only: the dataset's own documents in a corpus, with their text; no file when there is none
    funnel.json       the counts, the config, the progress (pipeline/funnel.py)
and no results but kept for the next run: search.jsonl (what the search chose) and llm_cache.jsonl.
What is empty is not written.
"""

from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable

import generator
from dataset_creation.pipeline.context import StageContext
from dataset_creation.pipeline.funnel import StageResult
from dataset_creation.schema import Case, filled
from utils.io import write_jsonl

#: The share of a case's passages whose call may fail: some fail in every run, and one of 500 must not keep a case waiting for good.
MAX_UNREAD = 0.05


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


def too_many_failed(failed: int, passages: int) -> bool:
    """Did so many calls on the passages of a case fail that it cannot be said to have nothing?"""
    return failed > MAX_UNREAD * passages


def row_of(case: Case, always: tuple[str, ...] = (), **decided) -> dict:
    """The row of a case: its id, the status and the reason when it is not kept, and what the stage ``decided``, without what is
    empty (but for the keys in ``always``)."""
    return filled({"case_id": case.case_id, **({} if case.kept else case.decision()), **decided}, always)


def write_stage(state: StageState, rows: Iterable[dict], sections: dict, judged: Iterable[dict] = (), llm: bool = True) -> StageResult:
    """Writes judge.jsonl (``judged``; none without a row) and the ``rows``; returns the stage's result with its blocks of funnel.json
    (``sections``). ``llm``: did the stage use one (recorded in its config)?"""
    ctx, rows, judged = state.ctx, list(rows), list(judged)
    file = ctx.paths.judge_file(ctx.stage)
    if judged:   # before the rows: a case an LLM read is never there without what it said
        write_jsonl(file, judged)
    else:   # of an earlier run: no result of it is left
        file.unlink(missing_ok=True)
    written = ctx.write_rows(state.cases, rows) | ({file.name: len(judged)} if judged else {})
    result = ctx.result(state.cases, state.cases)
    result.sections = sections
    state.steps["write"] = {"folder": str(ctx.paths.stage_dir(ctx.stage)), **{name: f"{n:,} rows" for name, n in written.items()}}   # for the log only
    result.config = {**state.cfg, "llm": generator.describe(ctx.cfg["llm"]) if llm else None}
    return result
