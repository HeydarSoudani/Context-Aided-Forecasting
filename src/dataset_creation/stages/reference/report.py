"""Stage reference: a case's row of reference.jsonl (and the case from it again), the metrics
(funnel.json), and the sample: which cases, and what it shows of each."""

import random
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import date

from dataset_creation.pipeline.funnel import quartiles
from dataset_creation.schema import Case, Reference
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


def rules_vs_judge(cases: list[Case], kept: list[Case]) -> dict | None:
    """The measure of the judge, on the cases the rules found and it also read. Of the kept ones: does its
    view at T0 give the same y_hat (agree, disagree, no_statement)? Of all (``all_days``): on the days
    its statements give a prevailing expectation, is it the one of the rules (``select.versus``)?"""
    def judged(c: Case) -> dict:
        return (c.meta.get("reference") or {}).get("judge") or {}

    seen = [judged(c).get("agrees") for c in kept if "at_t0" in judged(c)]
    days = [judged(c)["vs_rules"] for c in cases if "vs_rules" in judged(c)]
    if not seen and not days:
        return None
    return {"agree": seen.count(True), "disagree": seen.count(False), "no_statement": seen.count(None),
            "all_days": {"cases": len(days), "cases_agree_on_all": sum(d["agree"] == d["days"] for d in days),
                         "days": sum(d["days"] for d in days), "agree": sum(d["agree"] for d in days)} if days else None}


#: What the sample shows of the judge's reading of a case (``judge`` of its row).
JUDGE_KEYS = ("passages", "statements", "labels", "failed", "outcome_reported_from", "outcome_reported_days_before_known", "vs_rules")

#: What the steps record of a case (``case.meta["reference"]``) that has its own key in the row.
OWN_KEYS = ("part", "y", "known", "timeline", "judge")


def row(case: Case) -> dict:
    """reference.jsonl: what the stage decided about a case, and nothing the case already holds.

        task2_excluded  None, or "reference/<reason>"
        part            rules | judge: which of them found the expectations (None: nobody)
        y, known        y in the form y_hat is compared in; the day the outcome became known
        t0, y_hat, deviation   of a case that passes: T0, the ``Reference`` (value, kind, holder, source,
                        date, doc_id, quote, probability), how y differs from it
        info            what the rules and the steps record: the source of the expectation, days and
                        wrong days of the timeline, support, documents before and after T0, the
                        dataset's own numbers
        timeline        the prevailing expectation day by day: [date, value, support, wrong]
        judge           the target and the answer form its passages were read for; when it ran, its
                        passages, labels and statements (``failed``: passages not read;
                        ``outcome_reported_from``: the earliest passage that reports the outcome); for a
                        case of the rules, ``vs_rules`` (days its view is the rules') and its view at T0
    """
    info = dict(case.meta.get("reference") or {})
    own = {k: info.pop(k, None) for k in OWN_KEYS}
    return {"case_id": case.case_id, "task2_excluded": case.task2_excluded, "part": own["part"], "y": own["y"],
            "known": own["known"], "t0": case.t0, "y_hat": asdict(case.reference) if case.reference else None,
            "deviation": case.deviation, "info": info, "timeline": own["timeline"], "judge": own["judge"]}


def apply(case: Case, row: dict) -> None:
    """The case as this stage left it, from its row (the stages after read it so)."""
    case.task2_excluded, case.t0, case.deviation = row["task2_excluded"], row["t0"], row["deviation"]
    case.reference = Reference(**row["y_hat"]) if row["y_hat"] else None
    case.meta["reference"] = {**{k: row[k] for k in OWN_KEYS if row[k] is not None}, **row["info"]}


def metrics(state: State) -> dict:
    kept = state.kept
    part = {w.case.case_id: w.part for w in state.todo}
    return {
        "cases": len(state.eligible),
        "rules": state.by_rules,
        "judge": state.by_judge,
        "judge_passages": state.judge_report,
        "rules_vs_judge": rules_vs_judge(state.eligible, kept),
        "with_y_hat": len(kept),
        "y_hat_by_part": dict(Counter(part[c.case_id] for c in kept)),
        "y_hat_kind": dict(Counter(c.reference.kind for c in kept).most_common()),
        "y_hat_source": dict(Counter(c.reference.source for c in kept).most_common()),
        "days_t0_to_t1": quartiles([(date.fromisoformat(c.t1) - date.fromisoformat(c.t0)).days for c in kept if c.t1]),
        "chosen": numbers([c.meta["reference"] for c in kept]),
        "llm": state.calls.report() if state.calls else None,
    }


def sample_pick(cfg: dict, cases: list[Case]) -> list[Case]:
    """The cases of sample.jsonl: every case with a y_hat, then ``report.sample_size`` of the excluded
    ones, as many of each reason as of any other (fixed seed)."""
    report = cfg.get("report") or {}
    rng = random.Random(report.get("seed", 0))
    by_reason: dict[str, list[Case]] = defaultdict(list)
    for c in cases:
        if c.task2_excluded:
            by_reason[c.task2_excluded].append(c)
    for group in by_reason.values():
        rng.shuffle(group)
    excluded: list[Case] = []
    size = min(report.get("sample_size", 50), sum(map(len, by_reason.values())))
    while len(excluded) < size:
        for group in by_reason.values():
            if group and len(excluded) < size:
                excluded.append(group.pop())
    return [c for c in cases if c.task2_excluded is None] + excluded


def sample_view(case: Case) -> dict:
    """sample.jsonl: what a reader needs to check the y_hat and T0 of a case, or why it has none."""
    r, info = case.reference, case.meta.get("reference") or {}
    judge = info.get("judge") or {}
    return {"case_id": case.case_id, "question": case.question, "answer_type": case.answer_type, "options": case.options,
            "t1": case.t1, "y": info.get("y") or case.answer[:200], "task2_excluded": case.task2_excluded,
            "part": info.get("part"), "y_hat": r and r.value, "quote": r and r.quote, "by": r and (r.holder or r.kind),
            "source": r and r.source, "doc_id": r and r.doc_id, "date": r and r.date, "probability": r and r.probability,
            "t0": case.t0, "known": info.get("known"), "deviation": case.deviation,
            **({"judge_at_t0": judge["at_t0"], "judge_agrees": judge.get("agrees")} if "at_t0" in judge else {}),
            **({"judge": seen} if (seen := {k: judge[k] for k in JUDGE_KEYS if k in judge}) else {}),
            "info": {k: v for k, v in info.items() if k not in OWN_KEYS}}
