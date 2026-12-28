"""Stage reference, steps prepare and rules (``rules``).

Prepare: the cases, their documents, and y in the form y_hat is compared in.

The cases are those the stage has done and, with --limit N, the next N it has not (all that are left
without it; pipeline/context.py): the rules and the judge work on the same ones. A case whose answer has
not the form of its answer type (``values.normalize``), or whose outcome has no day it became known,
leaves Task 2 here: ``answer_not_comparable``.

Rules: what the dataset's rules find, without an LLM. ``rules(case, cfg, docs)`` of
datasets/<name>/reference.py (contract.py) says for each case: found (with dated expectations), impossible
(with a reason) or open. A dataset without rules leaves every case open.
"""

from dataset_creation.external.expectations import check_fetched, matches
from dataset_creation.stages.reference import candidates, report, values
from dataset_creation.stages.reference.contract import Hooks
from dataset_creation.stages.reference.work import State, Work


def run(ctx, hooks: Hooks) -> State:
    cfg = ctx.cfg["reference"]
    cases = ctx.read_input()
    eligible = ctx.eligible(cases)
    matched = {case_id for case_id, m in matches.load(ctx.dataset).items() if m["confirmed"] is not False}
    if any(c.case_id in matched or hooks.expectations_needed(c) for c in eligible):
        check_fetched(ctx.dataset)
    docs = ctx.read_documents()
    selected = candidates.load_selected(eligible, hooks)
    state = State(ctx, cfg, cases, eligible, hooks, docs, selected, candidates.case_dates(eligible, docs, selected))
    for case in eligible:
        framing = hooks.framing(case)
        y = values.normalize(hooks.outcome(case, cfg) or "", *framing)
        known = hooks.known(case)
        if y is None or not known:
            state.exclude(case, "answer_not_comparable")
        else:
            state.todo.append(Work(case, framing, y, known, unit=float(hooks.unit(case)) if framing[0] == "numeric" else 1.0))
    state.steps["prepare"] = {"cases": len(cases), "on_the_way_to_task2": len(eligible), "comparable": len(state.todo)}
    return state


def rules(state: State) -> None:
    for w in state.todo:
        w.rules = w.found = state.hooks.rules(w.case, state.cfg, state.docs)
    state.steps["rules"] = report.tally(w.found for w in state.todo)
