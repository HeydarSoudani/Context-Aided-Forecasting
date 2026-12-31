"""Stage reference: what it writes about a case (its row of reference.jsonl, and the case from it
again; its file to read, cases/<case>.json), the blocks of funnel.json, which cases to read first, and
step write (``write``): the files, in data_build/1_reference/<dataset>/. Each thing is written once.

    reference.jsonl    one row per case the stage worked on, with what it decided and nothing the case
                       already holds (0_questions/<dataset>/cases.jsonl): the exclusion, y, y_hat, T0, the
                       deviation (``row``). The stages after read the cases with these rows laid
                       over them (``apply``)
    cases/<case>.json  one file per case of reference.jsonl, to read by hand: the question, the decision,
                       what the rules said, the judge's question, the timeline, and the passages the judge
                       graded 2 or 3 with its answer (``case_view``; the name: ``paths.case_name``).
                       Which to read first: ``to_read`` of funnel.json
    funnel.json        counts by step, the result, the LLM calls, config, progress (written by the runner
                       from what this step returns: ``sections``)
    llm_cache.jsonl    the cache of the LLM calls, not a result (pipeline/llm_calls.py)
A --limit run writes them whole too: the cases done before, worked on again, and the new ones.
"""

from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import date

from dataset_creation.pipeline import samples
from dataset_creation.pipeline.funnel import StageResult, prune, quartiles
from dataset_creation.pipeline.paths import case_name
from dataset_creation.pipeline.state import write_stage
from dataset_creation.schema import Case, Reference
from dataset_creation.shared.passages import below, to_read
from dataset_creation.stages.reference.contract import FOUND, IMPOSSIBLE, OPEN
from dataset_creation.stages.reference.work import State, Work
from utils.io import read_json


def tally(results) -> dict:
    """found, impossible (by reason) and open, of what the rules or the judge returned."""
    results = list(results)
    n = Counter(r.status for r in results)
    return {FOUND: n[FOUND], IMPOSSIBLE: n[IMPOSSIBLE], OPEN: n[OPEN],
            "impossible_by_reason": dict(Counter(r.reason for r in results if r.status == IMPOSSIBLE).most_common())}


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
    return {"at_t0": {"agree": seen.count(True), "disagree": seen.count(False), "no_statement": seen.count(None)} if seen else None,
            "all_days": {"cases": len(days), "cases_agree_on_all": sum(d["agree"] == d["days"] for d in days),
                         "days": sum(d["days"] for d in days), "agree": sum(d["agree"] for d in days)} if days else None}


#: What the steps record of a case (``case.meta["reference"]``) that has its own key in its row.
OWN_KEYS = ("part", "llm", "y", "known", "judge")
#: ... and what is only for a reader: in the case's file, not in its row.
READ_ONLY = ("timeline",)
JUDGE_READ_ONLY = ("question", "answer_form")


def row(case: Case) -> dict:
    """reference.jsonl: what the stage decided about a case, and nothing the case already holds or only
    a reader needs (the timeline, the judge's question, the passages: the case's file, ``case_view``).

        task2_excluded  None, or "reference/<reason>"
        part            rules | judge: which of them found the expectations (None: nobody)
        llm             the model that worked on the case (None: none did, the rules decided or it waits for one)
        y, known        y in the form y_hat is compared in; the day the outcome became known
        t0, y_hat, deviation   of a case that passes, or waits for a person to confirm it: T0, the ``Reference`` (value, kind, holder, source,
                        date, doc_id, quote, probability), how y differs from it
        info            what the rules and the steps record: the source of the expectation, days and
                        wrong days of the timeline, support, where the chain of expectations comes from (``chain``: market, record or llm), of
                        a y_hat of the judge the documents behind it (``statements``) and what a person said (``y_hat_confirmed``), the dataset's own numbers
        judge           when it read the case: its documents, passages, grades (the best of a document) and statements (``failed``:
                        passages not read; ``near_miss``: hints (grade 2), nothing stated; ``outcome_reported_from``: the day a second document
                        reports the outcome; ``outcome_reported_once``: the day of the only one that does); for a case of the rules, ``vs_rules`` (days its view is the rules')
                        and its view at T0
    """
    info = {k: v for k, v in (case.meta.get("reference") or {}).items() if k not in READ_ONLY}
    own = {k: info.pop(k, None) for k in OWN_KEYS}
    judge = {k: v for k, v in (own["judge"] or {}).items() if k not in JUDGE_READ_ONLY}
    return {"case_id": case.case_id, "task2_excluded": case.task2_excluded, "part": own["part"], "llm": own["llm"], "y": own["y"],
            "known": own["known"], "t0": case.t0, "y_hat": asdict(case.reference) if case.reference else None,
            "deviation": case.deviation, "info": info, "judge": judge or None}


def apply(case: Case, row: dict) -> None:
    """The case as this stage left it, from its row (the stages after read it so)."""
    case.task2_excluded, case.t0, case.deviation = row["task2_excluded"], row["t0"], row["deviation"]
    case.reference = Reference(**row["y_hat"]) if row["y_hat"] else None
    case.meta["reference"] = {**{k: row[k] for k in OWN_KEYS if row.get(k) is not None}, **row["info"]}


def case_view(case: Case, w: Work | None, passages: list, before: dict | None = None) -> dict:
    """cases/<case>.json: everything to read about one case, each thing once, in the order of the steps.

        case       the question, its answer type and options, T1, y (in the form y_hat is compared in),
                   the day the outcome became known
        decision   as its row of reference.jsonl: the exclusion, the part that found the expectations,
                   T0, y_hat (the ``Reference``), the deviation, ``info``
        rules      what the dataset's rules said: found, impossible or open, the reason, how many
                   expectations and of which kinds
        judge      the question and the answer form its passages are read for and, when it ran, what it found (as ``judge`` of the row)
        timeline   the prevailing expectation day by day: [date, value, support, wrong]
        documents  the days and the number of the documents the judge reads (step passages)
        passages   when the judge ran, those with a grade of 2 or 3, by date: the document and which part of it, the
                   judge's answer on it and what came of it, the text
        others     the other passages, by grade: their document only (shared/passages.py ``below``)

    ``w``: the case's ``Work``; None for a case that left at step prepare (no part after ``decision``). ``before``: its file of
    an earlier run, for a case whose result is kept (``Work.saved``): the same, with the present decision.
    """
    info = dict(case.meta.get("reference") or {})
    timeline = info.pop("timeline", None)
    own = {k: info.pop(k, None) for k in OWN_KEYS}
    view = {
        "case": {"case_id": case.case_id, "question": case.question, "answer_type": case.answer_type, "options": case.options,
                 "t1": case.t1, "y": own["y"] or case.answer[:200], "known": own["known"]},
        "decision": {"task2_excluded": case.task2_excluded, "part": own["part"], "llm": own["llm"], "t0": case.t0,
                     "y_hat": asdict(case.reference) if case.reference else None, "deviation": case.deviation, "info": info},
    }
    if before is not None:
        return {**before, "decision": view["decision"]}
    if w is None:
        return view
    r = w.rules
    view["rules"] = {"status": r.status, "reason": r.reason or None, "expectations": len(r.expectations),
                     "kinds": sorted({e.kind for e in r.expectations})}
    view["judge"] = own["judge"]
    view["timeline"] = timeline
    view["documents"] = w.documents
    if w.judge is not None:
        view["passages"] = [p.shown() for p in sorted(filter(to_read, passages), key=lambda p: p.date or "")]
        view["others"] = below(passages)
    return view


def sections(state: State) -> dict:
    """The stage's blocks of funnel.json, without their empty parts:

        steps    the counts of each step, as the run printed them, with the cases it excluded by reason
                 (``state.steps``; what they are: the step's module). Of the judge also ``vs_rules``,
                 its measure (``rules_vs_judge``)
        result   the cases with a y_hat: how many, by the part that found it, by kind and by source of
                 the expectation; days from T0 to T1, and every number recorded about them (quartiles)
        llm      the calls and tokens (when the judge ran)
        to_read  the files of cases/ to read first (``pipeline/samples.py``)
    """
    kept = state.kept
    part = {w.case.case_id: w.part for w in state.todo}
    steps = {name: dict(counts) for name, counts in state.steps.items()}
    if state.judged:
        steps["judge"]["vs_rules"] = rules_vs_judge(state.eligible, kept)
    return prune({
        "steps": steps,
        "result": {
            "with_y_hat": len(kept),
            "by_part": dict(Counter(part[c.case_id] for c in kept)),
            "by_chain": dict(Counter(c.meta["reference"]["chain"] for c in kept if "chain" in c.meta["reference"])),
            "kind": dict(Counter(c.reference.kind for c in kept).most_common()),
            "source": dict(Counter(c.reference.source for c in kept).most_common()),
            "days_t0_to_t1": quartiles([(date.fromisoformat(c.t1) - date.fromisoformat(c.t0)).days for c in kept if c.t1]),
            "chosen": numbers([c.meta["reference"] for c in kept]),
        },
        "llm": state.calls.report() if state.calls else None,
        "to_read": samples.to_read(state.ctx.cfg, state.eligible, "with_y_hat"),
    })


def write(state: State) -> StageResult:
    work = {w.case.case_id: w for w in state.todo}
    passages = defaultdict(list)
    for p in state.passages:
        passages[p.case_id].append(p)
    folder = state.ctx.paths.cases_dir(state.ctx.stage)

    def view(case: Case) -> dict:
        w, file = work.get(case.case_id), folder / f"{case_name(case.case_id)}.json"
        return case_view(case, w, passages[case.case_id], read_json(file) if w and w.saved and file.is_file() else None)
    return write_stage(state, (row(c) for c in state.eligible), view, sections(state), llm=state.calls is not None)
