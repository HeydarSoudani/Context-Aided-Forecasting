"""Stage reference, steps prepare and rules (``rules``).

Prepare: the cases, their documents, and y in the form y_hat is compared in.

The cases are those the stage has done and, with --limit N, the next N it has not (all that are left
without it; pipeline/context.py): the rules and the judge work on the same ones. A case whose answer has
not the form of its answer type (``values.normalize``), or whose outcome has no day it became known,
leaves Task 2 here: ``answer_not_comparable``.

Rules: what the dataset's rules find, without an LLM. ``rules(case, cfg, docs)`` of
datasets/<name>/reference.py (contract.py) says for each case: found (with dated expectations), impossible
(with a reason) or open. A dataset without rules leaves every case open.

The rules also say which cases need an LLM (``need_llm``): the open ones and, for a dataset that asks for a majority
(``JUDGE_MAJORITY``: Dr-CiK), those found, when the dataset words a question for them. What an LLM found for a case in an earlier
run is kept as it is (``Work.saved``) unless this run has the same model: then its answers come from the cache and the case is worked on
again, by the present code (or kept after all, when news of its days is not stored here: step passages, judge.py). So a run without an LLM, or with another model, neither loses such a result nor pays for it
twice. It is not kept when the rules now decide the case, or when its y or the day its outcome was known is another one.
"""

from dataset_creation.external.expectations import check_fetched, matches
from dataset_creation.pipeline.context import unfinished
from dataset_creation.stages.reference import judge, report, values
from dataset_creation.stages.reference.contract import FOUND, OPEN, Hooks
from dataset_creation.stages.reference.work import State, Work


def run(ctx, hooks: Hooks) -> State:
    cfg = ctx.cfg["reference"]
    cases = ctx.read_input()
    eligible = ctx.eligible(cases)
    matched = {case_id for case_id, m in matches.load(ctx.dataset).items() if m["confirmed"] is not False}
    if any(c.case_id in matched or hooks.expectations_needed(c) for c in eligible):
        check_fetched(ctx.dataset)
    docs = ctx.read_documents()
    state = State(ctx, cfg, cases, eligible, hooks, docs)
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
        w.found = state.hooks.rules(w.case, state.cfg, state.docs)
        w.known = min(w.known, w.found.known or w.known)
    need_llm(state)
    state.steps["rules"] = {**report.tally(w.found for w in state.todo), "need_an_llm": sum(w.asked is not None for w in state.todo),
                            "of_them_kept_from_before": sum(w.saved is not None for w in state.todo)}


def need_llm(state: State) -> None:
    ctx, rows = state.ctx, state.ctx.own_rows()
    llm = ctx.cfg["llm"]
    model = judge.model_of(llm) if llm.get("backend") else None
    for w in state.todo:
        if w.found.status != OPEN and not (w.found.status == FOUND and state.hooks.JUDGE_MAJORITY):
            continue
        w.asked = judge.question_of(state, w)
        if w.asked is None:
            continue
        w.held = w.case.case_id in ctx.on_hold
        row = rows.get(w.case.case_id)
        if row and row.get("llm") and (report.y_of(w.case, row), row.get("outcome_known_date")) == (w.y, w.known):
            w.earlier = row
            if model is None or w.held or (row["llm"] != model and not unfinished(row)):
                w.saved = row
