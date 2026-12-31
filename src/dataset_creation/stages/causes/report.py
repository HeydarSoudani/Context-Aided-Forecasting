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

from dataset_creation.pipeline import samples
from dataset_creation.pipeline.funnel import StageResult, prune, quartiles
from dataset_creation.pipeline.state import write_stage
from dataset_creation.schema import NO_LABEL, Case
from dataset_creation.shared.passages import below, to_read
from dataset_creation.stages.causes.work import State, Statement, Work


def info(w: Work) -> dict:
    """What the row says beside the causes: how many targets the case has (0: nothing to look for before T0), the
    passages by what came of them, the statements that did not become part of a cause by reason, the failed calls."""
    return {
        "targets": len(w.case.targets()),
        "passages": len(w.passages),
        "used": dict(Counter(p.used or "not_about_outcome" for p in w.passages).most_common()),
        "dropped": dict(Counter(s.became for s in w.found if s.became and not s.became.startswith("K"))),
        **({"failed": w.failed} if w.failed else {}),
    }


def row(w: Work) -> dict:
    """causes.jsonl: {"case_id", "task2_excluded", "causes" (``schema.Cause``, without the gold documents, which
    stage relevance adds), "info"}."""
    causes = [asdict(c) for c in w.case.causes]
    for c in causes:
        for x in (c, *c["developments"]):
            del x["gold_doc_ids"]
    return {"case_id": w.case.case_id, "task2_excluded": w.case.task2_excluded, "causes": causes, "info": info(w)}


def apply(case: Case, row: dict) -> None:
    """The case as this stage left it, from its row (the stages after read it so)."""
    case.task2_excluded = row["task2_excluded"]
    case.causes = Case.causes_from(row["causes"])
    case.meta["causes"] = row["info"]


def _shown(s: Statement) -> dict:
    return {"became": s.became or None, "text": s.text, "evidence": asdict(s.evidence)}


def case_view(w: Work) -> dict:
    """cases/<case>.json: everything to read about one case, in the order it is read.

        case        the question, y and y_hat as the LLM saw them, T0, the day the outcome was known
        decision    the exclusion and ``info``
        causes      the causes of the case, with their developments
        events      the events of the dataset in the window, and the development each became, or why none
        statements  every cause step extract found, with its quote, and what became of it: the cause it is
                    part of (K1), or over_limit
        passages    what step extract read and graded 2 or 3, those with a cause first: the answer, the text
        others      the other passages, by grade: their document only (shared/passages.py ``below``)
    """
    order = ("cause", "hint", "cause_missing", "cause_quote_missing", "outcome", "failed", "")
    return {
        "case": {"case_id": w.case.case_id, **asdict(w.miss), "t0": w.case.t0, "known": w.known},
        "decision": {"task2_excluded": w.case.task2_excluded, **info(w)},
        "causes": row(w)["causes"],
        **({"events": [{**asdict(x), "became": w.linked.get(x.lead_id)} for x in w.events]} if w.events else {}),
        "statements": [_shown(s) for s in w.found],
        "passages": [p.shown() for p in sorted(filter(to_read, w.passages), key=lambda p: (order.index(p.used), p.date or ""))],
        "others": below(w.passages),
    }


def sections(state: State) -> dict:
    kept = [w.case for w in state.todo]
    causes = [c for case in kept for c in case.causes]
    targets = [t for case in kept for t in case.targets()]
    return prune({
        "steps": state.steps,
        "result": {
            "with_causes": len(kept),
            "with_target": sum(bool(case.targets()) for case in kept),
            "causes": len(causes),
            "explains_deviation": dict(Counter(c.explains_deviation or NO_LABEL for c in causes).most_common()),
            "named_a_day_after_t0": sum(bool(c.after_t0) for c in causes),
            "developments": sum(len(c.developments) for c in causes),
            **({"annotated_causes": n} if (n := sum(c.annotated for c in causes)) else {}),
            "targets": dict(Counter(t.origin for t in targets).most_common()),
            "causes_per_case": quartiles([len(case.causes) for case in kept]),
            "targets_per_case": quartiles([len(case.targets()) for case in kept]),
            "sources_per_cause": quartiles([c.sources for c in causes]),
        },
        "llm": {"extract": state.extract_calls.report(), "select": state.select_calls.report(),
                "develop": state.develop_calls.report(), "link": state.link_calls.report()},
        "to_read": samples.to_read(state.ctx.cfg, state.eligible, "with_causes"),
    })


def write(state: State) -> StageResult:
    works = {w.case.case_id: w for w in state.works}
    return write_stage(state, (row(w) for w in state.works), lambda case: case_view(works[case.case_id]), sections(state))
