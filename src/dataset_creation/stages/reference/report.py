"""Stage reference: what it writes about a case (its row, and the case from it
again; what the LLM said of it, judge.jsonl), the blocks of funnel.json, and step write (``write``): the files, in
data_build/2_reference/<dataset>/. Each thing is written once, and nothing that an earlier file has.

    reference.jsonl    one row per kept case: T0 and y_hat, and nothing the case already holds
                       (0_questions/<dataset>/cases.jsonl; ``row``)
    excluded.jsonl     one row per case that is out for good, with the reason. No file when there is none
    pending.jsonl      one row per case that waits for an LLM or a person, with the reason. No file when there is none
                       A case the stage worked on is in one of the three. The stages after read the cases with these rows laid
                       over them (``apply``)
    judge.jsonl        one row per case an LLM read, with what it said (``judge_row``). No file when it read none
    funnel.json        the cases by reason, the result, the LLM calls, config, progress (written by the runner
                       from what this step returns: ``sections``)
    llm_cache.jsonl    the cache of the LLM calls, not a result (pipeline/llm_calls.py)
A --limit run writes them whole too: the cases done before, worked on again, and the new ones.
"""

from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import date

from dataset_creation.pipeline.funnel import StageResult, prune, quartiles
from dataset_creation.pipeline.state import write_stage
from dataset_creation.schema import EXCLUDED, PENDING, Case, Reference, filled, saved_reason
from dataset_creation.shared.passages import TO_READ
from dataset_creation.stages.reference.contract import FOUND, IMPOSSIBLE, OPEN
from dataset_creation.stages.reference.work import State, Work
from utils.io import iter_jsonl, write_jsonl


def tally(results) -> dict:
    """found, impossible (by reason) and open, of what the rules or the judge returned."""
    results = list(results)
    n = Counter(r.status for r in results)
    return {FOUND: n[FOUND], IMPOSSIBLE: n[IMPOSSIBLE], OPEN: n[OPEN],
            "impossible_by_reason": dict(Counter(r.reason for r in results if r.status == IMPOSSIBLE).most_common())}


def judged_before(state: State) -> dict[str, dict]:
    """case_id -> its row of judge.jsonl of an earlier run."""
    file = state.ctx.paths.judge_file(state.ctx.stage)
    return {row["case_id"]: row for row in iter_jsonl(file)} if file.is_file() else {}


def rules_vs_judge(works: list[Work]) -> dict | None:
    """The measure of the judge, on the cases the rules found and it also read, with a T0 or not: do its statements give the
    expectation of the rules (agree, disagree, no_view: they have no favourite; select.py)?"""
    seen = Counter(w.vs_rules if w.judged is None else w.judged.get("vs_rules") for w in works)
    return {k: seen[k] for k in ("agree", "disagree", "no_view")} if set(seen) - {None} else None


def row(case: Case) -> dict:
    """The row of a case: what the stage decided about it. What is empty is not written, nor what the case already holds:

        status, reason  of a case that is not kept: pending | excluded, and why: "reference/<reason>" (schema.MERGED). The status says in which
                        file the row goes, and is not written in it (``write_rows``, pipeline/context.py)
        y               y in the form y_hat is compared in, when that is not the case's ``answer`` itself
        outcome_known_date   the day the outcome became known: T1, or before it
        t0, y_hat       of a case that passes, or waits for a person to confirm it: T0 and the ``Reference``: value, kind, doc_id, support,
                        statements; ``date`` when it is not T0; ``quote`` of a record whose numbers are not in the case (none for a market
                        that is the question itself, nor when the judge found it)
        llm             the model that worked on the case
    """
    own = case.meta.get("reference") or {}
    y_hat = asdict(case.reference) if case.reference else {}
    if y_hat.get("date") == case.t0:
        y_hat.pop("date", None)
    return filled({"case_id": case.case_id, **({} if case.kept else case.decision()), "y": own.get("y") if own.get("y") != case.answer else None,
                   "outcome_known_date": own.get("outcome_known_date"), "t0": case.t0, "y_hat": filled(y_hat), "llm": own.get("llm")})


def y_of(case: Case, row: dict) -> str:
    """y in the form y_hat is compared in, from the case's row."""
    return row.get("y", case.answer)


def apply(case: Case, row: dict) -> None:
    """The case as this stage left it, from its row (the stages after read it so)."""
    case.outcome_of(row)
    case.t0 = row.get("t0")
    case.reference = Reference(**{"date": case.t0, "quote": "", **row["y_hat"]}) if row.get("y_hat") else None
    case.meta["reference"] = {"y": y_of(case, row), "outcome_known_date": row.get("outcome_known_date"), "llm": row.get("llm")}


def judge_row(case: Case, w: Work, passages: list) -> dict | None:
    """judge.jsonl: what the LLM said of a case it read, in this run or in an earlier one whose result is kept (``Work.judged``). None when
    it read nothing of it. What is empty is not written.

        exact_reason   why the case is not kept, when its saved reason stands for several (schema.MERGED)
        vs_rules       of a case the rules found (Dr-CiK): do the judge's statements give their expectation (agree | disagree | no_view)?
        grades         its documents by their best grade
        failed         how many passages were not read: their calls failed
        passages       those with a grade of 2 or 3, by date: ``place`` (the document, and which part of it: shared/passages.py
                       ``at_place`` gives its text), grade, the judge's reason; of a 3 also the value, ``value_used`` when its form in the
                       question is another one, and what came of it (``used``: statement | value_not_usable | same_document)
    """
    reason = (case.reason or "").rpartition("/")[2]
    if w.judged is not None:   # the row of the case has the saved reason only
        exact = w.judged.get("exact_reason") or ""
        return filled({**w.judged, "exact_reason": exact if saved_reason(exact) == reason else ""})
    if w.judge is None:
        return None
    shown = sorted((p for p in passages if p.answer is not None and p.answer.grade >= TO_READ), key=lambda p: p.date or "")
    return filled({"case_id": case.case_id, "exact_reason": reason if saved_reason(reason) != reason else "", "vs_rules": w.vs_rules,
                   "grades": w.judge.info["grades"], "failed": w.judge.info.get("failed"), "passages": [p.shown() for p in shown]})


def sections(state: State) -> dict:
    """The stage's blocks of funnel.json, without their empty parts:

        steps    the counts of the steps that took cases out (by the exact reason) or read them with an LLM; the run prints those
                 of every step (``state.steps``; what they are: the step's module). Of the judge also ``vs_rules``,
                 its measure (``rules_vs_judge``)
        result   the cases with a y_hat: how many, by its kind; days from T0 to T1, and its support (quartiles)
        llm      the calls and tokens (when the judge ran)
    """
    kept = state.kept
    read = ("passages", "judge") if state.calls else ()
    steps = {name: dict(counts) for name, counts in state.steps.items() if name in read or PENDING in counts or EXCLUDED in counts}
    if state.judged:
        steps["judge"]["vs_rules"] = rules_vs_judge(state.todo)
    return prune({
        "steps": steps,
        "result": {
            "with_y_hat": len(kept),
            "kind": dict(Counter(c.reference.kind for c in kept).most_common()),
            "days_t0_to_t1": quartiles([(date.fromisoformat(c.t1) - date.fromisoformat(c.t0)).days for c in kept if c.t1]),
            "support": quartiles([c.reference.support for c in kept if c.reference.support is not None]),
        },
        "llm": state.calls.report() if state.calls else None,
    })


def write(state: State) -> StageResult:
    passages = defaultdict(list)
    for p in state.passages:
        passages[p.case_id].append(p)
    read = [r for w in state.todo if (r := judge_row(w.case, w, passages[w.case.case_id]))]
    file = state.ctx.paths.judge_file(state.ctx.stage)
    if read:   # before the rows: one of a case an LLM read is there only with what it said
        write_jsonl(file, read)
    else:   # of an earlier run: no result of it is left
        file.unlink(missing_ok=True)
    result = write_stage(state, (row(c) for c in state.eligible), None, sections(state), llm=state.calls is not None)
    if read:
        state.steps["write"][file.name] = f"{len(read):,} rows"
    return result
