"""Stage reference, step prepare: the cases, their documents, and y in the form y_hat is compared in.

The cases are those the stage has done and, with --limit N, the next N it has not (all that are left
without it; pipeline/context.py): the rules and the judge work on the same ones. A case whose answer has
not the form of its answer type (``values.normalize``), or whose outcome has no day it became known,
leaves Task 2 here: ``answer_not_comparable``.
"""

from dataset_creation.schema import Doc
from dataset_creation.stages.reference import candidates, values
from dataset_creation.stages.reference.contract import Hooks
from dataset_creation.stages.reference.work import State, Work
from utils import console
from utils.io import iter_jsonl


def run(ctx, hooks: Hooks) -> State:
    cfg = ctx.cfg["reference"]
    cases = ctx.read_input()
    eligible = ctx.eligible(cases)
    docs = {d["doc_id"]: Doc(**d) for d in iter_jsonl(ctx.paths.docs_file("source"))}
    selected = candidates.load_selected(eligible, hooks)
    state = State(ctx, cfg, hooks, cases, eligible, docs, selected, candidates.case_dates(eligible, docs, selected))
    for case in eligible:
        framing = hooks.framing(case)
        y = values.normalize(hooks.outcome(case, cfg) or "", *framing)
        known = hooks.known(case)
        if y is None or not known:
            state.exclude(case, "answer_not_comparable")
        else:
            state.todo.append(Work(case, framing, y, known, unit=float(hooks.unit(case)) if framing[0] == "numeric" else 1.0))
    console.line(ctx.dataset, f"{len(cases):,} cases ({ctx.said()}), {len(state.todo):,} with an outcome y_hat can be compared with")
    return state
