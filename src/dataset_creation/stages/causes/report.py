"""Stage causes: what it writes about a case (its row of causes.jsonl, and the case from it again; what the LLM said of it,
judge.jsonl), the blocks of funnel.json, and step write (``write``), in data_build/3_causes/<dataset>/. The files are those of
the stages around it (pipeline/state.py); a row of causes.jsonl has the causes (``row``), one of judge.jsonl what each passage gave
(``judge_row``). How the miss was worded for the LLM is in no file: ``Hooks.miss`` gives it again.
A --limit run writes them whole too: the cases done before, from the cache, and the new ones.
"""

from collections import Counter
from dataclasses import asdict

from dataset_creation.pipeline.funnel import StageResult, prune, quartiles
from dataset_creation.pipeline.state import by_grade, row_of, write_stage
from dataset_creation.schema import NO_LABEL, Case, Cause, filled
from dataset_creation.shared.passages import below, to_read
from dataset_creation.stages.causes.cause_extraction import EXPLAINED
from dataset_creation.stages.causes.cause_selection import sources
from dataset_creation.stages.causes.contract import Passage, Statement
from dataset_creation.stages.causes.work import State, Work

#: Counts of the steps that are printed after them and left out of funnel.json: ``result`` has them.
IN_RESULT = {"select": ("causes", "explains_deviation", "named_a_day_after_t0"), "develop": ("causes", "developments")}


def _cause(c: Cause) -> dict:
    """A cause as it is saved: ``schema.Cause`` without the gold documents, which stage relevance adds, and without what is empty."""
    return filled({**asdict(c), "gold_doc_ids": None, "evidence": [filled(asdict(e)) for e in c.evidence],
                   "developments": [filled({**asdict(d), "gold_doc_ids": None}) for d in c.developments]})


def row(w: Work) -> dict:
    """causes.jsonl: {"case_id", "causes"}; of a case that is not kept the status and the reason (``row_of``). A cause without
    ``explains_deviation`` has no label."""
    return row_of(w.case, causes=[_cause(c) for c in w.case.causes])


def apply(case: Case, row: dict) -> None:
    """The case as this stage left it, from its row (the stages after read it so)."""
    case.outcome_of(row)
    case.causes = Case.causes_from(row.get("causes", []))


def _statement(s: Statement) -> dict:
    """A cause a passage gave and what became of it: the cause it is part of (K1), which has its quote, or why none, with the quote."""
    return filled({"cause": s.text, "became": s.became, "quote": None if s.became.startswith("K") else s.evidence.quote})


def _passage(p: Passage) -> dict:
    """``used`` is of a 3. An annotation has its text here: it is no document that could be looked up."""
    own = {"title": p.title, "text": p.text} if p.source == "annotation" else {}
    return filled({"place": p.place, "grade": p.answer.grade, "reason": p.answer.reason, "used": p.used if p.answer.grade == EXPLAINED else None,
                   "causes": [_statement(s) for s in p.given], **own})


def judge_row(w: Work) -> dict | None:
    """judge.jsonl: what the LLM said of a case; None when it had no passage. What is empty is not written.

        grades     the passages by grade
        failed     how many calls on the case failed, of every step
        passages   those with a grade of 2 or 3, by date: ``place`` (shared/passages.py ``at_place`` gives the text), grade, reason, and of a 3
                   what came of it (``used``: cause | cause_missing | cause_quote_missing) and the causes it gave
        others     grade (or "failed") -> the places of the others
        events     an event of the dataset -> the development it became, or why none (event_link.py)
    """
    if not w.passages:
        return None
    return filled({"case_id": w.case.case_id, "grades": by_grade(p.answer for p in w.passages), "failed": w.failed or None,
                   "passages": [_passage(p) for p in sorted(filter(to_read, w.passages), key=lambda p: p.date or "")],
                   "others": below(w.passages), "events": w.linked})


def sections(state: State) -> dict:
    """The stage's blocks of funnel.json: ``steps`` (the counts of the steps that had cases), ``result`` and ``llm`` (of the steps that asked)."""
    kept = [w.case for w in state.todo]
    causes = [c for case in kept for c in case.causes]
    targets = [t for case in kept for t in case.targets()]
    idle = [name for name, of in (("develop", "cases"), ("link", "cases_with_events")) if not state.steps[name][of]]
    calls = {"extract": state.extract_calls, "select": state.select_calls, "develop": state.develop_calls, "link": state.link_calls}
    return prune({
        "steps": {name: {k: v for k, v in counts.items() if k not in IN_RESULT.get(name, ())} for name, counts in state.steps.items() if name not in idle},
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
            "sources_per_cause": quartiles([sources(c.evidence) for c in causes]),
        },
        "llm": {name: c.report() for name, c in calls.items() if any(c.counts.values())},
    })


def write(state: State) -> StageResult:
    return write_stage(state, map(row, state.works), sections(state), filter(None, map(judge_row, state.works)))
