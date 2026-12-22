"""Stage reference (stage 2): the reference prediction y_hat, T0, and how y differs from y_hat.

y_hat is never generated: it is what people expected before the outcome, as a real source recorded it
(a market price, an analyst consensus, a poll, odds, guidance, a plan). T0 is a day it was the
prevailing expectation and was wrong. Every dataset goes through the same steps:

  1. prepare   the cases (the first N with --limit; both parts work on the same ones), and y in the form
               y_hat is compared in                                                 (values.py)
  2. rules     no LLM: the dataset's gold fields, prices, annotations. Each case is found (with dated
               expectations), impossible (with a reason) or open     (datasets/<name>/reference.py)
  3. judge     only with --backend, only the open cases, only if the dataset has one: an LLM answers the
               closed question the dataset defines; the same three results          (the same module)
  4. select    T0 and y_hat from the dated expectations                             (select.py)
  5. check     y_hat != y, y_hat prevailed at T0, T0 before the outcome was known   (check.py)
  6. write     cases.jsonl, judged.jsonl (what the judge returned), sample.jsonl, funnel.json

What a dataset provides, and the defaults: hooks.py. Without --backend nothing calls an LLM and the
cases the rules leave open are reported as ``open``.

Excludes (``task2_excluded = "reference/<reason>"``):
  answer_not_comparable   y has not the form of its answer type
  <the dataset's reasons> its rules or judge say no y_hat is possible
  open                    no y_hat yet: no rule covers the case, and no judge ran or it could not tell
  value_not_comparable, no_valid_t0, no_prevailing_view, expectation_right_throughout   select.py
  no_deviation, not_prevailing, t0_after_outcome                                        check.py
Metrics: found, impossible (by reason) and open, for the rules and for the judge; y_hat by part, kind and
source; days from T0 to T1, documents before and after T0, and every number the dataset records about
its chosen cases (quartiles); the LLM calls and tokens.
Sample: question, y_hat (value, kind, holder, quote, source, date, probability), T0, T1, y, deviation.
"""

from collections import Counter
from dataclasses import asdict, replace
from datetime import date
from statistics import quantiles

import llm
from dataset_creation.pipeline import console
from dataset_creation.pipeline.funnel import StageResult
from dataset_creation.pipeline.llm_calls import LLMCalls
from dataset_creation.schema import Case, Doc, Reference
from dataset_creation.stages.reference import candidates, check, select, values
from dataset_creation.stages.reference.hooks import FOUND, IMPOSSIBLE, OPEN, Found, Hooks, JudgeTools, still_open
from utils.io import iter_jsonl, write_jsonl

STEPS = ("prepare", "rules", "judge", "select", "check", "write")


def run(ctx) -> StageResult:
    cfg, steps = ctx.cfg["reference"], console.Steps("reference", STEPS)
    hooks = Hooks.of(ctx.dataset)
    reasons: Counter = Counter()

    def exclude(case: Case, reason: str) -> None:
        ctx.exclude(case, reason)
        reasons[reason] += 1

    # ── 1 prepare ─────────────────────────────────────────────────────────────
    steps.start("prepare")
    cases = ctx.read_input()
    eligible = ctx.eligible(cases)
    docs = {d["doc_id"]: Doc(**d) for d in iter_jsonl(ctx.inputs.docs_file("source"))}
    selected = candidates.load_selected(eligible, hooks)
    dates = candidates.case_dates(eligible, docs, selected)
    framing = {c.case_id: hooks.framing(c) for c in eligible}
    ys = {c.case_id: values.normalize(hooks.outcome(c, cfg) or "", *framing[c.case_id]) for c in eligible}
    known = {c.case_id: hooks.known(c) for c in eligible}
    todo = []
    for case in eligible:
        if ys[case.case_id] is None or not known[case.case_id]:
            exclude(case, "answer_not_comparable")
        else:
            todo.append(case)
    console.line(ctx.dataset, f"{len(cases):,} cases, {len(todo):,} with an outcome y_hat can be compared with"
                 + (f" [--limit {ctx.limit}]" if ctx.limit is not None else ""))

    # ── 2 rules ───────────────────────────────────────────────────────────────
    steps.start("rules")
    results: dict[str, Found] = {c.case_id: hooks.rules(c, cfg, docs) for c in todo}
    part = {cid: "rules" for cid in results}
    by_rules = _tally(results.values())
    console.line(ctx.dataset, _describe(by_rules))

    # ── 3 judge ───────────────────────────────────────────────────────────────
    steps.start("judge")
    left = [c for c in todo if results[c.case_id].status == OPEN]
    by_judge, calls = None, None
    if not ctx.cfg["llm"].get("backend"):
        console.line(ctx.dataset, f"not run (no --backend): {len(left):,} cases stay open")
    elif hooks.judge is None:
        console.line(ctx.dataset, f"this dataset has no judge yet: {len(left):,} cases stay open")
    elif not left:
        console.line(ctx.dataset, "no open cases")
    else:
        calls = LLMCalls(ctx, ctx.cfg["llm"])
        tools = JudgeTools(cfg, calls, lambda cs: candidates.gather(cs, docs, cfg, hooks, selected, known)[0])
        answers = hooks.judge([_blind(c) for c in left], tools)
        judged = {c.case_id: answers.get(c.case_id) or still_open() for c in left}
        results.update(judged)
        part.update({cid: "judge" for cid, r in judged.items() if r.status != OPEN})
        by_judge = _tally(judged.values())
        console.line(ctx.dataset, f"{_describe(by_judge)}; LLM {calls.counts}")

    # ── 4 select ──────────────────────────────────────────────────────────────
    steps.start("select")
    chosen: list[tuple[Case, select.Day, list[select.Day]]] = []
    for case in todo:
        cid, r = case.case_id, results[case.case_id]
        info = case.meta["reference"] = {"part": None if r.status == OPEN else part[cid], **r.info, "y": ys[cid]}
        if framing[cid] != (case.answer_type, case.options):   # compared in another form (Dr-CiK: a direction)
            info["compared_as"] = dict(zip(("answer_type", "options"), framing[cid]))
        if r.status != FOUND:
            exclude(case, r.reason if r.status == IMPOSSIBLE else "open")
            continue
        fixed = hooks.fixed_t0(case)
        day, days, reason = select.pick(r, ys[cid], case.answer, *framing[cid], known[cid], cfg, fixed)
        info.update(days=len(days), wrong_days=sum(d.wrong for d in days),
                    timeline=[[d.date, d.value, None if d.support is None else round(d.support, 3), d.wrong] for d in days])
        if day is None:
            exclude(case, reason)
            continue
        case.t0 = fixed or day.date
        chosen.append((case, day, days))
    console.line(ctx.dataset, f"{len(chosen):,}/{len(todo):,} cases with T0 and y_hat")

    # ── 5 check ───────────────────────────────────────────────────────────────
    steps.start("check")
    kept: list[Case] = []
    for case, day, days in chosen:
        cid, e, info = case.case_id, day.expectation, case.meta["reference"]
        deviation, broken = check.check(day, days, case.t0, ys[cid], framing[cid][0], known[cid], cfg,
                                        hooks.fixed_t0(case) is not None)
        if broken:
            case.t0 = None
            exclude(case, broken)
            continue
        case.deviation = deviation
        case.reference = Reference(value=day.value, kind=e.kind, doc_id=e.doc_id, quote=e.quote, date=e.date,
                                   verified=True, probability=e.probability, source=e.source, holder=e.holder)
        pre, post = select.counts(dates[cid], case.t0, case.t1 or known[cid], cfg)
        info.update(t0=case.t0, support=round(day.support, 3) if day.support is not None else None, pre=pre, post=post,
                    **hooks.report(case, case.t0, days, cfg))
        kept.append(case)
    console.line(ctx.dataset, f"{len(kept):,}/{len(chosen):,} pass; excluded in all {dict(reasons.most_common()) or 'none'}")

    # ── 6 write ───────────────────────────────────────────────────────────────
    steps.start("write")
    ctx.write_output(cases)
    file = ctx.paths.stage_dir(ctx.stage) / "judged.jsonl"
    file.unlink(missing_ok=True)   # of an earlier run
    if by_judge is not None:
        write_jsonl(file, ({"case_id": c.case_id, **asdict(results[c.case_id])} for c in left))
    metrics = {
        "cases": len(eligible),
        "rules": by_rules,
        "judge": by_judge,
        "with_y_hat": len(kept),
        "y_hat_by_part": dict(Counter(part[c.case_id] for c in kept)),
        "y_hat_kind": dict(Counter(c.reference.kind for c in kept).most_common()),
        "y_hat_source": dict(Counter(c.reference.source for c in kept).most_common()),
        "days_t0_to_t1": _quartiles([(date.fromisoformat(c.t1) - date.fromisoformat(c.t0)).days for c in kept if c.t1]),
        "chosen": _numbers([c.meta["reference"] for c in kept]),
        "llm": calls.report() if calls else None,
    }
    console.line(ctx.dataset, f"-> {ctx.paths.stage_dir(ctx.stage)}")
    result = ctx.result(cases, cases, metrics=metrics)
    result.config = {**cfg, "llm": llm.describe(ctx.cfg["llm"]) if calls else None}
    return result


def _blind(case: Case) -> Case:
    """The case as a judge gets it: no y, no reasoning of the dataset, no outcome documents."""
    return replace(case, answer="", intermediate={}, docs=[d for d in case.docs if d.role != "outcome"])


def _tally(results) -> dict:
    results = list(results)
    n = Counter(r.status for r in results)
    return {FOUND: n[FOUND], IMPOSSIBLE: n[IMPOSSIBLE], OPEN: n[OPEN],
            "impossible_by_reason": dict(Counter(r.reason for r in results if r.status == IMPOSSIBLE).most_common())}


def _describe(t: dict) -> str:
    why = f" {t['impossible_by_reason']}" if t["impossible_by_reason"] else ""
    return f"found {t[FOUND]:,}, impossible {t[IMPOSSIBLE]:,}{why}, open {t[OPEN]:,}"


def _quartiles(numbers: list[float]) -> dict | None:
    if not numbers:
        return None
    q = quantiles(numbers, n=4, method="inclusive") if len(numbers) > 1 else numbers * 3
    return {"min": min(numbers), "q1": q[0], "median": q[1], "q3": q[2], "max": max(numbers)}


def _numbers(infos: list[dict]) -> dict:
    """The quartiles of every number recorded about the chosen cases."""
    out: dict[str, list[float]] = {}
    for info in infos:
        for k, v in info.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out.setdefault(k, []).append(v)
    return {k: _quartiles(v) for k, v in out.items()}


def sample_view(case: Case) -> dict:
    r, info = case.reference, case.meta.get("reference") or {}
    return {"case_id": case.case_id, "question": case.question, "answer_type": case.answer_type,
            "options": case.options, "t1": case.t1, "t0": case.t0,
            "y_hat": None if r is None else {k: getattr(r, k) for k in ("value", "kind", "holder", "source",
                                                                       "probability", "date", "doc_id", "quote")},
            "y": info.get("y") or case.answer[:200],
            "deviation": case.deviation, "task2_excluded": case.task2_excluded,
            "info": {k: v for k, v in info.items() if k not in ("y", "timeline")}}
