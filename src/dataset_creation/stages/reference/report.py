"""Stage reference: what it writes about a case (its row of reference.jsonl, and the case from it
again; its file to read, cases/<case>.json), the blocks of funnel.json, and step write (``write``): the files, in
data_build/1_reference/<dataset>/. Each thing is written once.

    reference.jsonl    one row per case the stage worked on, with what it decided and nothing the case
                       already holds (0_questions/<dataset>/cases.jsonl): the status, y, T0, y_hat (``row``). The stages
                       after read the cases with these rows laid over them (``apply``)
    cases/<case>.json  one file per case that is decided, to read by hand: the question, the decision with the exact reason,
                       what the rules said, the judge's question, the timeline, and the passages the judge
                       graded 2 or 3 with its answer (``case_view``; the name: ``paths.case_name``). A case that waits
                       for an LLM has none
    funnel.json        counts by step, the result, the LLM calls, config, progress (written by the runner
                       from what this step returns: ``sections``)
    llm_cache.jsonl    the cache of the LLM calls, not a result (pipeline/llm_calls.py)
A --limit run writes them whole too: the cases done before, worked on again, and the new ones.
"""

from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import date

from dataset_creation.pipeline.context import WAITING
from dataset_creation.pipeline.funnel import StageResult, prune, quartiles
from dataset_creation.pipeline.paths import case_name
from dataset_creation.pipeline.state import write_stage
from dataset_creation.schema import Case, Reference, saved_reason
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


def earlier_file(state: State, case: Case) -> dict | None:
    """The case's file of an earlier run."""
    file = state.ctx.paths.cases_dir(state.ctx.stage) / f"{case_name(case.case_id)}.json"
    return read_json(file) if file.is_file() else None


def judged(w: Work) -> dict | None:
    """``judge`` of the case's file: the question and the answer form its passages are read for and, when it ran, what it found:
    the documents, passages and grades (the best of a document), ``failed`` (passages not read), the number of statements and,
    of Dr-CiK, how many documents give which answer (``votes``) and whether they give the expectation of the rules
    (``vs_rules``: agree | disagree | no_view)."""
    if w.file is not None:
        return w.file.get("judge")
    if not w.asked:
        return None
    ran = {"statements": len(w.judge.expectations), **w.judge.info, **w.measure} if w.judge is not None else {}
    return {"question": w.asked[0], "answer_form": w.asked[1], **ran}


def rules_vs_judge(works: list[Work]) -> dict | None:
    """The measure of the judge, on the cases the rules found and it also read, with a T0 or not: do its statements give the
    expectation of the rules (agree, disagree, no_view: they have no favourite; select.py)?"""
    seen = Counter((judged(w) or {}).get("vs_rules") for w in works)
    return {k: seen[k] for k in ("agree", "disagree", "no_view")} if set(seen) - {None} else None


#: What the case holds of the stage beside its fields (``case.meta["reference"]``).
KEYS = ("y", "known", "llm")


def row(case: Case) -> dict:
    """reference.jsonl: what the stage decided about a case, and nothing the case already holds or only
    a reader needs (the exact reason, the timeline, the judge's findings: the case's file, ``case_view``).

        status, reason  kept | pending | excluded, and why: "reference/<reason>" (schema.MERGED)
        y, known        y in the form y_hat is compared in; the day the outcome became known
        t0, y_hat       of a case that passes, or waits for a person to confirm it: T0 and the ``Reference`` (value, kind, doc_id,
                        quote: none when the judge found it, date, support, statements)
        llm             the model that worked on the case (None: none did, the rules decided or it waits for one)
    """
    own = case.meta.get("reference") or {}
    return {"case_id": case.case_id, **case.decision(), "y": own.get("y"), "known": own.get("known"), "t0": case.t0,
            "y_hat": asdict(case.reference) if case.reference else None, "llm": own.get("llm")}


def apply(case: Case, row: dict) -> None:
    """The case as this stage left it, from its row (the stages after read it so)."""
    case.outcome_of(row)
    case.t0 = row["t0"]
    case.reference = Reference(**row["y_hat"]) if row["y_hat"] else None
    case.meta["reference"] = {k: row[k] for k in KEYS}


def case_view(case: Case, w: Work | None, passages: list) -> dict | None:
    """cases/<case>.json: everything to read about one case, each thing once, in the order of the steps. None (no file) for a case
    that waits for an LLM: nothing is decided.

        case       the question, its answer type and options, T1, y (in the form y_hat is compared in),
                   the day the outcome became known; when they are not the question's own, the form y is compared in (``compared_as``:
                   Dr-CiK, a direction) and the ``unit`` its number is in
        decision   as its row of reference.jsonl: status, reason, T0, y_hat, llm; and ``exact_reason`` when the saved reason
                   stands for several (schema.MERGED)
        rules      what the dataset's rules said: found, impossible or open, the reason, how many
                   expectations and of which kinds, and what they looked at (the market, a closing favourite that is not y)
        judge      ``judged``
        timeline   the prevailing expectation day by day: [date, value, support, wrong]
        documents  the days and the number of the documents the judge reads (step passages)
        passages   when the judge ran, those with a grade of 2 or 3, by date: the document and which part of it, the
                   judge's answer on it and what came of it, the text
        others     the other passages, by grade: their document only (shared/passages.py ``below``)

    ``w``: the case's ``Work``; None for a case that left at step prepare (no part after ``decision``). A case whose result of an
    earlier run is kept (``Work.saved``) keeps that run's file, with the present decision.
    """
    exact = (case.reason or "").rpartition("/")[2]
    if exact == WAITING:
        return None
    mine = row(case)
    if w is not None and w.file is not None:   # the row it is from has the saved reason only
        before = w.file["decision"].get("exact_reason") or ""
        exact = before if before and saved_reason(before) == exact else exact
    decision = {k: mine[k] for k in ("status", "reason", "t0", "y_hat", "llm")}
    if exact and saved_reason(exact) != exact:
        decision["exact_reason"] = exact
    if w is not None and w.file is not None:
        return {**w.file, "decision": decision}
    view = {
        "case": {"case_id": case.case_id, "question": case.question, "answer_type": case.answer_type, "options": case.options,
                 "t1": case.t1, "y": mine["y"] or case.answer[:200], "known": mine["known"]},
        "decision": decision,
    }
    if w is None or w.saved is not None:
        return view
    if w.framing != (case.answer_type, case.options):
        view["case"]["compared_as"] = dict(zip(("answer_type", "options"), w.framing))
    if w.unit != 1:
        view["case"]["unit"] = w.unit
    r = w.rules
    view["rules"] = {"status": r.status, "reason": r.reason or None, "expectations": len(r.expectations),
                     "kinds": sorted({e.kind for e in r.expectations}), **r.info}
    view["judge"] = judged(w)
    view["timeline"] = [[d.date, d.value, None if d.support is None else round(d.support, 3), d.wrong] for d in w.days] or None
    view["documents"] = w.documents
    if w.judge is not None:
        view["passages"] = [p.shown() for p in sorted(filter(to_read, passages), key=lambda p: p.date or "")]
        view["others"] = below(passages)
    return view


def sections(state: State) -> dict:
    """The stage's blocks of funnel.json, without their empty parts:

        steps    the counts of each step, as the run printed them, with the cases it took out by the exact reason
                 (``state.steps``; what they are: the step's module). Of the judge also ``vs_rules``,
                 its measure (``rules_vs_judge``)
        result   the cases with a y_hat: how many, by its kind; days from T0 to T1, and its support (quartiles)
        llm      the calls and tokens (when the judge ran)
    """
    kept = state.kept
    steps = {name: dict(counts) for name, counts in state.steps.items()}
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
    work = {w.case.case_id: w for w in state.todo}
    passages = defaultdict(list)
    for p in state.passages:
        passages[p.case_id].append(p)
    return write_stage(state, (row(c) for c in state.eligible), lambda c: case_view(c, work.get(c.case_id), passages[c.case_id]),
                       sections(state), llm=state.calls is not None)
