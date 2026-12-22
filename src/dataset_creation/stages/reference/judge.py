"""Stage reference, step judge: the dataset's judge, on the cases its rules left open.

Only with --backend, and only if the dataset has one (``judge(cases, tools)``, contract.py): an LLM
answers the closed question the dataset defines. The judge gets the cases blind (``blind``) and the
documents of candidates.py. A case it does not answer stays open.
"""

from dataclasses import replace

from dataset_creation.pipeline.llm_calls import LLMCalls
from dataset_creation.schema import Case
from dataset_creation.stages.reference import candidates, report
from dataset_creation.stages.reference.contract import OPEN, JudgeTools, still_open
from dataset_creation.stages.reference.work import State
from utils import console


def blind(case: Case) -> Case:
    """The case as a judge gets it: no y, no reasoning of the dataset, no outcome documents."""
    return replace(case, answer="", intermediate={}, docs=[d for d in case.docs if d.role != "outcome"])


def run(state: State) -> None:
    ctx, hooks = state.ctx, state.hooks
    left = [w for w in state.todo if w.found.status == OPEN]
    if not ctx.cfg["llm"].get("backend"):
        console.line(ctx.dataset, f"not run (no --backend): {len(left):,} cases stay open")
    elif hooks.judge is None:
        console.line(ctx.dataset, f"this dataset has no judge yet: {len(left):,} cases stay open")
    elif not left:
        console.line(ctx.dataset, "no open cases")
    else:
        state.calls = LLMCalls(ctx, ctx.cfg["llm"])
        known = {w.case.case_id: w.known for w in state.todo}
        tools = JudgeTools(state.cfg, state.calls,
                           lambda cs: candidates.gather(cs, state.docs, state.cfg, hooks, state.selected, known)[0])
        answers = hooks.judge([blind(w.case) for w in left], tools)
        for w in left:
            w.found = answers.get(w.case.case_id) or still_open()
            if w.found.status != OPEN:
                w.part = "judge"
        state.judged = left
        state.by_judge = report.tally(w.found for w in left)
        console.line(ctx.dataset, f"{report.describe(state.by_judge)}; LLM {state.calls.counts}")
