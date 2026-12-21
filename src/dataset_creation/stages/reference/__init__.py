"""Stage reference (stage 2): the reference prediction y_hat, T0, and whether y differs from y_hat.

y_hat is never generated: it is an expectation a person or institution published before the outcome
(an analyst consensus, a poll, bookmakers' odds, a market price, guidance, a plan), quoted from a
dated document of the case, or a market price. Its date is T0.

A case takes one of two paths:
  direct  the dataset's data gives y_hat and T0 without an LLM (``hooks.decide``; WorldReasoner's
          Polymarket questions: the market's favourite on the day it was most confident against y).
          It may see y, to pick among the expectations the data records.
  LLM     steps 1 to 4 below, which never see y.

  1. candidates  the case's own documents and the articles stage corpus selected for it: those
                 dated in its window with expectation words. No search               (candidates.py)
  2. extract     LLM: the expectations each candidate states, with a verbatim quote (extract.py)
  3. verify      the quote is in the document, the value fits the answer type, and a second LLM
                 pass confirms the passage states it, as an expectation, about this question
  4. t0          the confident verified expectation whose date leaves enough documents before and
                 after it, the latest of them; its date is T0                      (choose.py)
  5. deviation   y against y_hat, per answer type (the only step that sees y)  (deviation.py)
  6. write       cases.jsonl, candidates.jsonl, sample.jsonl, funnel.json

A dataset changes the defaults with ``datasets/<name>/reference.py`` (hooks.py): WorldReasoner decides
its Polymarket questions directly, Dr-CiK takes only its own documents and fixes T0 at its forecast date.

Excludes (``task2_excluded = "reference/<reason>"``), in this order:
  no_market_prices       direct: the market has no daily prices
  options_not_exclusive  direct: several options of the market won (no single favourite)
  answer_disagrees_with_market direct: the market resolved to another answer than the release's
  market_right_throughout direct: the favourite was y every day (no miss to explain)
  no_candidates          no candidate document
  no_reference_found     the candidates state no expectation about the question
  reference_unverified   none passed step verify (or none fits the answer type)
  low_confidence         none is confident (probability below min_confidence, or not "clear")
  no_valid_t0            none leaves min_pre_docs / min_post_docs documents and min_gap_days
  answer_not_comparable  y cannot be put in the form of y_hat
  no_deviation           y = y_hat
Metrics: cases at each step; candidates per case; expectations by verdict; y_hat by kind and source;
days from T0 to T1, documents before and after T0 (quartiles); the LLM calls and tokens.
Sample: question, y_hat (value, kind, holder, quote, source, date, probability), T0, T1, y, deviation.

Options: ``reference`` of the config (its comments say what each does), the LLM: ``llm`` and the
command line (``--model``, ``--backend``, ``--workers``).
"""

from collections import Counter
from datetime import date
from statistics import quantiles

from pydantic import BaseModel

import llm
from dataset_creation.pipeline import console
from dataset_creation.pipeline.funnel import StageResult
from dataset_creation.pipeline.llm_calls import LLMCalls
from dataset_creation.prompts import messages
from dataset_creation.schema import Case, Doc, Reference
from dataset_creation.stages.reference import candidates as cand_step
from dataset_creation.stages.reference import choose, deviation, extract
from dataset_creation.stages.reference.hooks import Hooks
from utils.io import iter_jsonl, write_jsonl

STEPS = ("candidates", "extract", "verify", "t0", "deviation", "write")
REASONS = ("no_market_prices", "options_not_exclusive", "answer_disagrees_with_market", "market_right_throughout", "no_candidates", "no_reference_found", "reference_unverified", "low_confidence", "no_valid_t0",
           "answer_not_comparable", "no_deviation")


def _quartiles(values: list[float]) -> dict | None:
    if not values:
        return None
    if len(values) == 1:
        return {"min": values[0], "q1": values[0], "median": values[0], "q3": values[0], "max": values[0]}
    q = quantiles(values, n=4, method="inclusive")
    return {"min": min(values), "q1": q[0], "median": q[1], "q3": q[2], "max": max(values)}


def run(ctx) -> StageResult:
    cfg, steps = ctx.cfg["reference"], console.Steps("reference", STEPS)
    hooks = Hooks.of(ctx.dataset)
    cases = ctx.read_input()
    todo = ctx.eligible(cases)
    docs = {d["doc_id"]: Doc(**d) for d in iter_jsonl(ctx.inputs.docs_file("source"))}
    framing = {c.case_id: hooks.framing(c) for c in todo}

    # ── 1 candidates (and the direct path) ────────────────────────────────────
    steps.start("candidates")
    selected = cand_step.load_selected(todo, hooks)
    dates = cand_step.case_dates(todo, docs, selected)
    decided = {c.case_id: d for c in todo if (d := hooks.decide(c, cfg, dates[c.case_id])) is not None}
    rest = [c for c in todo if c.case_id not in decided]
    picked, cand_metrics = cand_step.gather(rest, docs, cfg, hooks, selected)
    picked.update({cid: [] for cid in decided})
    console.line(ctx.dataset, f"{len(todo):,} cases: {len(decided):,} decided from the data (no LLM); "
                 f"{len(rest):,} to read: {cand_metrics['own']:,} own documents and "
                 f"{cand_metrics['corpus']:,} selected articles")

    # ── 2 extract ─────────────────────────────────────────────────────────────
    steps.start("extract")
    calls = LLMCalls(ctx, ctx.cfg["llm"])
    by_case = {c.case_id: c for c in todo}
    items = [(cid, cd) for cid, cs in picked.items() for cd in cs]
    answers = calls.run("extract", items, lambda it: extract.extract_messages(by_case[it[0]], framing[it[0]], it[1]),
                        extract.Extracted, label="extract")
    for (cid, cd), a in zip(items, answers):
        cd.expectations = [extract.check(by_case[cid], framing[cid], cd, e) for e in (a.expectations if a else [])]
    found = sum(len(cd.expectations) for _, cd in items)
    console.line(ctx.dataset, f"{len(items):,} documents read, {found:,} expectations stated; LLM {calls.counts}")

    # ── 3 verify ──────────────────────────────────────────────────────────────
    steps.start("verify")
    pending = [(cid, cd, e) for cid, cd in items for e in cd.expectations if e["verdict"] == "pending"]
    if cfg.get("verify", True):
        verdicts = calls.run("verify", pending,
                             lambda it: extract.verify_messages(by_case[it[0]], framing[it[0]], it[1], it[2]),
                             extract.Verdict, label="verify")
        for (_, _, e), v in zip(pending, verdicts):
            extract.apply_verdict(e, v)
    else:
        for _, _, e in pending:
            e["verdict"] = "ok"
    verdict_counts = Counter(e["verdict"] for _, cd in items for e in cd.expectations)
    console.line(ctx.dataset, f"verdicts {dict(verdict_counts.most_common())}")

    # ── 4 t0 ──────────────────────────────────────────────────────────────────
    steps.start("t0")
    reached = Counter()
    chosen: dict[str, tuple[dict, dict]] = {}
    for case in todo:
        cid = case.case_id
        if cid in decided:
            d = decided[cid]
            case.meta["reference"] = {"path": "direct", **d["info"]}
            if "reason" in d:
                ctx.exclude(case, d["reason"])
                reached[d["reason"]] += 1
                continue
            best = d["best"]
            chosen[cid] = (best, case.meta["reference"])
            _set_reference(case, best)
            continue
        exps = [{**e, "doc_id": cd.doc_id, "date": cd.date, "source": cd.source}
                for cd in picked[cid] for e in cd.expectations]
        ok = [e for e in exps if e["verdict"] == "ok"]
        sure = [e for e in ok if choose.confident(e, float(cfg["min_confidence"]))]
        reason = ("no_candidates" if not picked[cid] else
                  "no_reference_found" if not exps else
                  "reference_unverified" if not ok else
                  "low_confidence" if not sure else None)
        info: dict = {"path": "llm", "candidates": len(picked[cid]), "expectations": len(exps),
                      "verified": len(ok), "confident": len(sure)}
        answer_type, options, _ = framing[cid]
        if (answer_type, options) != (case.answer_type, case.options):   # the dataset puts it otherwise (Dr-CiK)
            info["compared_as"] = {"answer_type": answer_type, "options": options}
        best = None
        if reason is None:
            best, more = choose.pick(case, sure, dates[cid], cfg, hooks.fixed_t0(case))
            info.update(more)
            if best is None:
                reason = "no_valid_t0"
        case.meta["reference"] = info
        if reason:
            ctx.exclude(case, reason)
            reached[reason] += 1
            continue
        chosen[cid] = (best, info)
        _set_reference(case, best)
    console.line(ctx.dataset, f"{len(chosen):,}/{len(todo):,} cases with y_hat and T0; excluded {dict(reached)}")

    # ── 5 deviation ───────────────────────────────────────────────────────────
    steps.start("deviation")

    ys = {cid: choose.normalize(hooks.outcome(by_case[cid], cfg) or "", framing[cid][0], framing[cid][1])
          for cid in chosen}
    # entity answers whose names differ: one LLM call each, all at once, before comparing
    judged: dict[str, bool] = {}
    if cfg.get("entity_judge", True):
        pairs = [cid for cid, (best, _) in chosen.items() if framing[cid][0] == "entity" and ys[cid]
                 and choose.name_key(ys[cid]) != choose.name_key(best["normalized"])]
        same = calls.run("same_entity", pairs,
                         lambda cid: messages("reference_same_entity", question=by_case[cid].question,
                                              a=ys[cid], b=chosen[cid][0]["normalized"]),
                         SameEntity, label="same entity")
        judged = {cid: bool(r and r.same) for cid, r in zip(pairs, same)}

    deviating = 0
    for cid, (best, info) in chosen.items():
        case = by_case[cid]
        y = ys[cid]
        dev, why = deviation.compare(y, best["normalized"], framing[cid][0], cfg,
                                     (lambda a, b, c=cid: judged.get(c, False)) if judged else None)
        info["y"] = y
        if why:
            ctx.exclude(case, why)
            reached[why] += 1
        elif dev is None:
            ctx.exclude(case, "no_deviation")
            reached["no_deviation"] += 1
        else:
            case.deviation = dev
            deviating += 1
    console.line(ctx.dataset, f"{deviating:,}/{len(chosen):,} with y != y_hat")

    # ── 6 write ───────────────────────────────────────────────────────────────
    steps.start("write")
    ctx.write_output(cases)
    write_jsonl(ctx.paths.stage_dir(ctx.stage) / "candidates.jsonl",
                ({"case_id": cid, "documents": [{**cd.to_dict(), "expectations": [_clean(e) for e in cd.expectations]}
                                                for cd in picked[cid]]} for cid in picked if cid not in decided))
    metrics = _metrics(todo, picked, verdict_counts, chosen, reached, cand_metrics, decided, calls, deviating)
    console.line(ctx.dataset, f"-> {ctx.paths.stage_dir(ctx.stage)}")
    result = ctx.result(cases, cases, metrics=metrics)
    result.config = {**cfg, "llm": llm.describe(ctx.cfg["llm"])}
    return result


def _set_reference(case: Case, best: dict) -> None:
    case.t0 = best["t0"]
    case.reference = Reference(value=best["normalized"], kind=best.get("kind") or "other", doc_id=best["doc_id"],
                               quote=best.get("quote") or "", date=best["date"], verified=True,
                               probability=best.get("probability"), source=best["source"],
                               holder=best.get("holder") or "")


class SameEntity(BaseModel):
    same: bool


def _clean(e: dict) -> dict:
    return {k: v for k, v in e.items() if not k.startswith("_")}


def _metrics(todo, picked, verdicts, chosen, reached, cand_metrics, decided, calls, deviating) -> dict:
    llm_cases = [c for c in todo if c.case_id not in decided]
    per_case = [len(picked[c.case_id]) for c in llm_cases]
    gaps = [(date.fromisoformat(c.t1) - date.fromisoformat(c.t0)).days for c in todo if c.t0 and c.t1]
    infos = [info for _, info in chosen.values()]
    direct = [info for cid, (_, info) in chosen.items() if cid in decided]
    return {
        "cases": len(todo),
        "reached": {"direct": len(decided),
                    "direct_with_t0": len(direct),
                    "llm": len(llm_cases),
                    "llm_with_candidates": sum(1 for c in llm_cases if picked[c.case_id]),
                    "llm_with_expectation": sum(1 for c in llm_cases if c.meta["reference"]["expectations"]),
                    "llm_with_verified": sum(1 for c in llm_cases if c.meta["reference"]["verified"]),
                    "llm_with_confident": sum(1 for c in llm_cases if c.meta["reference"]["confident"]),
                    "with_t0": len(chosen), "deviating": deviating},
        "excluded_by_reason": {r: reached.get(r, 0) for r in REASONS},
        "direct": _direct_metrics(decided, direct) if decided else None,
        "candidates": {**cand_metrics, "per_case": _quartiles(per_case)},
        "expectations_by_verdict": dict(verdicts.most_common()),
        "y_hat_kind": dict(Counter(b.get("kind") for b, _ in chosen.values()).most_common()),
        "y_hat_source": dict(Counter(b["source"] for b, _ in chosen.values()).most_common()),
        "days_t0_to_t1": _quartiles(gaps),
        "documents_before_t0": _quartiles([i["pre"] for i in infos if i.get("pre") is not None]),
        "documents_after_t0": _quartiles([i["post"] for i in infos if i.get("post") is not None]),
        "same_day_disagreement": sum(bool(i.get("disagree_same_day")) for i in infos),
        "llm": calls.report(),
    }


def _direct_metrics(decided: dict, chosen: list[dict]) -> dict:
    """What the direct path found (WorldReasoner Polymarket): how wrong the market was, where T0
    fell, the gold key events on each side of T0."""
    infos = [d["info"] for d in decided.values()]
    rises = [max(i["y_price_rise_near_key_events"]) for i in chosen if i["y_price_rise_near_key_events"]]
    return {"market_days": _quartiles([i["market_days"] for i in infos if "market_days" in i]),
            "wrong_days": _quartiles([i["wrong_days"] for i in infos if "wrong_days" in i]),
            "wrong_stretches": _quartiles([i["wrong_stretches"] for i in chosen]),
            "stretch_days_at_t0": _quartiles([i["stretch_days"] for i in chosen]),
            "days_from_market_start": _quartiles([i["days_from_market_start"] for i in chosen]),
            "y_hat_price": _quartiles([i["y_hat_price"] for i in chosen]),
            "y_price_at_t0": _quartiles([i["y_price_at_t0"] for i in chosen]),
            "key_events_pre": _quartiles([i["key_events_pre"] for i in chosen]),
            "key_events_post": _quartiles([i["key_events_post"] for i in chosen]),
            "cases_without_key_event_after_t0": sum(1 for i in chosen if not i["key_events_post"]),
            "max_y_price_rise_near_key_event": _quartiles(rises)}


def sample_view(case: Case) -> dict:
    r = case.reference
    return {"case_id": case.case_id, "question": case.question, "answer_type": case.answer_type,
            "options": case.options, "t1": case.t1, "t0": case.t0,
            "y_hat": None if r is None else {"value": r.value, "kind": r.kind, "holder": r.holder, "source": r.source,
                                             "probability": r.probability, "date": r.date, "doc_id": r.doc_id,
                                             "quote": r.quote},
            "y": (case.meta.get("reference") or {}).get("y") or case.answer[:200],
            "deviation": case.deviation, "task2_excluded": case.task2_excluded,
            "counts": {k: v for k, v in (case.meta.get("reference") or {}).items() if k not in ("y", "timeline")}}
