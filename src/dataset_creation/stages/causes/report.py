"""Stage causes: what it writes about a case (its row of causes.jsonl, and the case from it again; its file
to read, cases/<case>.json), the blocks of funnel.json, and step write (``write``): the files, in
data_build/3_causes/<dataset>/.

    causes.jsonl       one row per case the stage worked on (``row``); the stages after read the cases
                       with these rows laid over them (``apply``)
    cases/<case>.json  one file per case, to read by hand (``case_view``); which first: ``to_read`` of
                       funnel.json
    funnel.json        counts by step, the result, the LLM calls, config, progress (written by the runner)
    llm_cache.jsonl    the cache of the LLM calls, not a result
A --limit run writes them whole too: the cases done before, from the cache, and the new ones.
"""

from collections import Counter
from dataclasses import asdict

import generator
from dataset_creation.pipeline import samples
from dataset_creation.pipeline.funnel import StageResult, prune, quartiles
from dataset_creation.schema import Case
from dataset_creation.stages.causes.work import State, Statement, Work


def info(w: Work) -> dict:
    """What the row says beside the causes: the passages by what came of them, the statements that did not
    pass by reason, the failed calls, and whether a development is stated (the strict subset)."""
    return {
        "stated": any(d.origin == "stated" for c in w.case.causes for d in c.developments),
        "passages": len(w.passages),
        "used": dict(Counter(p.used or "nothing" for p in w.passages).most_common()),
        "rejected_causes": dict(Counter(c.rejected for c in w.found if c.rejected)),
        "rejected_developments": dict(Counter(d.rejected for c in w.found for d in c.developments if d.rejected)),
        **({"failed": w.failed} if w.failed else {}),
    }


def row(w: Work) -> dict:
    """causes.jsonl: {"case_id", "task2_excluded", "causes" (``schema.Cause``, without the gold documents, which
    stage relevance adds), "info"}."""
    causes = [asdict(c) for c in w.case.causes]
    for d in (d for c in causes for d in c["developments"]):
        del d["gold_doc_ids"]
    return {"case_id": w.case.case_id, "task2_excluded": w.case.task2_excluded, "causes": causes, "info": info(w)}


def apply(case: Case, row: dict) -> None:
    """The case as this stage left it, from its row (the stages after read it so)."""
    case.task2_excluded = row["task2_excluded"]
    case.causes = Case.causes_from(row["causes"])
    case.meta["causes"] = row["info"]


def _shown(s: Statement) -> dict:
    out = {"text": s.text, "rejected": s.rejected or None}
    if s.evidence:
        out |= {"sources": s.sources, "evidence": [asdict(e) for e in s.evidence]}
    if s.link:
        out["link"] = s.link
    out["check"] = s.check.model_dump() if s.check else None
    return out


def case_view(w: Work) -> dict:
    """cases/<case>.json: everything to read about one case, in the order it is read.

        case      the question, y and y_hat as the LLM steps saw them, T0, the day the outcome was known
        decision  the exclusion and ``info``
        causes    every cause found, also the rejected ones (``rejected``: why), with its quotes, what the
                  check said, and its developments in the same form, by origin
        passages  what step explain read, by what came of it, those with a cause first: its answer, the text
    """
    order = ("cause", "hint", "quote_not_in_passage", "outcome_quote_missing", "outcome", "failed", "")
    return {
        "case": {"case_id": w.case.case_id, **asdict(w.miss), "t0": w.case.t0, "known": w.known},
        "decision": {"task2_excluded": w.case.task2_excluded, **info(w)},
        "causes": [{**_shown(c), "developments": [{"origin": d.origin, **_shown(d)} for d in c.developments]} for c in w.found],
        "passages": [p.shown() for p in sorted(w.passages, key=lambda p: (order.index(p.used), p.date or ""))],
    }


def sections(state: State) -> dict:
    kept = [w.case for w in state.todo]
    causes = [c for case in kept for c in case.causes]
    developments = [d for c in causes for d in c.developments]
    return prune({
        "steps": state.steps,
        "result": {
            "with_causes": len(kept),
            "with_stated_development": sum(any(d.origin == "stated" for c in case.causes for d in c.developments) for case in kept),
            "causes": len(causes),
            "causes_without_development": sum(not c.developments for c in causes),
            "held_before_t0": dict(Counter(c.held_before_t0 for c in causes).most_common()),
            "developments": dict(Counter(d.origin for d in developments).most_common()),
            "causes_per_case": quartiles([len(case.causes) for case in kept]),
            "developments_per_case": quartiles([sum(len(c.developments) for c in case.causes) for case in kept]),
            "sources_per_cause": quartiles([c.sources for c in causes]),
        },
        "llm": {"explain_merge": state.calls.report(), "propose_check": state.statement_calls.report()},
        "to_read": samples.to_read(state.ctx.cfg, state.eligible, "with_causes"),
    })


def write(state: State) -> StageResult:
    ctx = state.ctx
    rows = ctx.write_rows(state.cases, (row(w) for w in state.works))
    views = {w.case.case_id: w for w in state.works}
    files = samples.write_case_files(ctx, state.eligible, lambda case: case_view(views[case.case_id]))
    result = ctx.result(state.cases, state.cases)
    result.sections = sections(state)
    state.steps["write"] = {"folder": str(ctx.paths.stage_dir(ctx.stage)), "causes.jsonl": f"{rows:,} rows",
                            "cases/": f"{files:,} files"}   # for the log only
    result.sample = False   # the files of cases/ are what is read
    result.config = {**state.cfg, "llm": generator.describe(ctx.cfg["llm"])}
    return result
