"""Stage reference: its metrics (funnel.json) and what its sample shows of a case."""

from collections import Counter
from datetime import date

from dataset_creation.pipeline.funnel import quartiles
from dataset_creation.schema import Case
from dataset_creation.stages.reference.contract import FOUND, IMPOSSIBLE, OPEN
from dataset_creation.stages.reference.work import State


def tally(results) -> dict:
    """found, impossible (by reason) and open, of what the rules or the judge returned."""
    results = list(results)
    n = Counter(r.status for r in results)
    return {FOUND: n[FOUND], IMPOSSIBLE: n[IMPOSSIBLE], OPEN: n[OPEN],
            "impossible_by_reason": dict(Counter(r.reason for r in results if r.status == IMPOSSIBLE).most_common())}


def describe(t: dict) -> str:
    why = f" {t['impossible_by_reason']}" if t["impossible_by_reason"] else ""
    return f"found {t[FOUND]:,}, impossible {t[IMPOSSIBLE]:,}{why}, open {t[OPEN]:,}"


def numbers(infos: list[dict]) -> dict:
    """The quartiles of every number recorded about the chosen cases."""
    out: dict[str, list[float]] = {}
    for info in infos:
        for k, v in info.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out.setdefault(k, []).append(v)
    return {k: quartiles(v) for k, v in out.items()}


def rules_vs_judge(kept: list[Case]) -> dict | None:
    """Of the kept cases the rules found and the judge also read: does the judge's view at T0 give the
    same y_hat?"""
    seen = [c.meta["reference"]["judge"].get("agrees") for c in kept if "at_t0" in (c.meta["reference"].get("judge") or {})]
    return {"agree": seen.count(True), "disagree": seen.count(False), "no_statement": seen.count(None)} if seen else None


def check_view(case: Case) -> dict:
    """to_check.jsonl: what a reader needs to check the y_hat and T0 of a case."""
    r, info = case.reference, case.meta["reference"]
    judge = info.get("judge")
    return {"case_id": case.case_id, "question": case.question, "options": case.options,
            "y": info["y"], "y_hat": r.value, "quote": r.quote, "by": r.holder or r.kind, "source": r.source, "doc_id": r.doc_id,
            "date": r.date, "t0": case.t0, "known": info.get("known"), "part": info.get("part"),
            **({"judge_at_t0": judge.get("at_t0"), "judge_agrees": judge.get("agrees")} if judge and "at_t0" in judge else {})}


def metrics(state: State) -> dict:
    kept = state.kept
    part = {w.case.case_id: w.part for w in state.todo}
    return {
        "cases": len(state.eligible),
        "rules": state.by_rules,
        "judge": state.by_judge,
        "judge_passages": state.judge_report,
        "rules_vs_judge": rules_vs_judge(kept),
        "with_y_hat": len(kept),
        "y_hat_by_part": dict(Counter(part[c.case_id] for c in kept)),
        "y_hat_kind": dict(Counter(c.reference.kind for c in kept).most_common()),
        "y_hat_source": dict(Counter(c.reference.source for c in kept).most_common()),
        "days_t0_to_t1": quartiles([(date.fromisoformat(c.t1) - date.fromisoformat(c.t0)).days for c in kept if c.t1]),
        "chosen": numbers([c.meta["reference"] for c in kept]),
        "llm": state.calls.report() if state.calls else None,
    }


def sample_view(case: Case) -> dict:
    r, info = case.reference, case.meta.get("reference") or {}
    return {"case_id": case.case_id, "question": case.question, "answer_type": case.answer_type,
            "options": case.options, "t1": case.t1, "t0": case.t0,
            "y_hat": None if r is None else {k: getattr(r, k) for k in ("value", "kind", "holder", "source",
                                                                       "probability", "date", "doc_id", "quote")},
            "y": info.get("y") or case.answer[:200],
            "deviation": case.deviation, "task2_excluded": case.task2_excluded,
            "info": {k: v for k, v in info.items() if k not in ("y", "timeline")}}
