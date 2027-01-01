"""Stage relevance: what it writes about a case (its row of relevance.jsonl, and the case from it again; what the LLM said of it,
judge.jsonl), the blocks of funnel.json, and step write, in data_build/4_relevance/<dataset>/. The files are those of the stages
around it (pipeline/state.py).
"""

from collections import Counter

from dataset_creation.shared.leads import EVENT, leads_of
from dataset_creation.pipeline.funnel import StageResult, prune, quartiles
from dataset_creation.pipeline.state import by_grade, row_of, write_stage
from dataset_creation.schema import NO_LABEL, ORIGINS, Case, Target, filled
from dataset_creation.shared.passages import below, to_read
from dataset_creation.stages.relevance.judge import REPORTED
from dataset_creation.stages.relevance.work import Pair, State, Work


def row(w: Work) -> dict:
    """relevance.jsonl: {"case_id", "pool" (the documents judged, against one target or more: which, is in judge.jsonl), "gold" (target id ->
    its gold documents, also the empty ones), "copies" (gold document -> its copies among the documents of the case), "info"}; of a case that
    is not kept the status and the reason too (``row_of``)."""
    return row_of(
        w.case, always=("pool", "gold"),
        pool=list(dict.fromkeys(p.doc_id for p in w.pairs)),
        gold={t.target_id: w.gold(t.target_id) for t in w.case.targets()},
        copies=w.gold_copies,
        info={"pre_t0": w.pre_t0, "coverage": w.coverage,
              "causes": {c.cause_id: w.evidence(c) for c in w.case.causes},
              "stated": any(t.origin == "stated" and w.gold(t.target_id) for t in w.case.targets()),
              "pairs": len(w.pairs), **({"failed": w.failed} if w.failed else {})})


def apply(case: Case, row: dict) -> None:
    """The case as this stage left it, from its row: the gold documents of every target, and without the
    developments that have none."""
    gold = row["gold"]
    for c in case.causes:
        c.gold_doc_ids = gold.get(c.cause_id, [])
        for d in c.developments:
            d.gold_doc_ids = gold.get(d.development_id, [])
        c.developments = [d for d in c.developments if d.gold_doc_ids]
    case.outcome_of(row)
    case.pre_t0_doc_ids = row["pool"]
    case.gold_doc_ids = list(dict.fromkeys(i for ids in gold.values() for i in ids))
    case.gold_copies = row.get("copies", {})
    case.meta["relevance"] = row["info"]


def _passage(p: Pair) -> dict:
    """A document as it was judged; of a long one the part its grade is of. ``used`` is of a 3: gold | quote_missing."""
    return filled({"place": p.place, "grade": p.answer.grade, "quote": p.answer.quote, "used": p.used if p.answer.grade == REPORTED else None})


def _target(w: Work, t: Target) -> dict:
    pairs = [p for p in w.pairs if p.target.target_id == t.target_id]
    return filled({"target_id": t.target_id, "text": t.text,
                   "passages": [_passage(p) for p in sorted(filter(to_read, pairs), key=lambda p: p.date or "")], "others": below(pairs)})


def judge_row(w: Work) -> dict | None:
    """judge.jsonl: what the LLM said of a case; None when nothing of it was judged. What is empty is not written.

        grades    the pairs of a target and a document by grade
        failed    how many of them were not judged: their calls failed
        targets   per target its id and text, its documents with a grade of 2 or 3 (``passages``, by date: place, grade, quote, and of a 3 what
                  came of it, ``used``) and the places of the ``others`` by grade
    """
    if not w.pairs:
        return None
    return filled({"case_id": w.case.case_id, "grades": by_grade(p.answer for p in w.pairs), "failed": w.failed or None,
                   "targets": [_target(w, t) for t in w.case.targets()]})


def cause_counts(kept: list[Work]) -> dict:
    """The causes with and without evidence before T0, also by whether they explain the deviation; what the evidence reports; the best
    grade of those whose documents all fell short (many 2s: a strict judge rather than no evidence)."""
    found = [(c, w.evidence(c)) for w in kept for c in w.case.causes]
    return {
        "all": len(found),
        "by_evidence": dict(Counter(e["pre_t0"] for _, e in found).most_common()),
        "explains_deviation": {x: dict(Counter(e["pre_t0"] for c, e in found if (c.explains_deviation or NO_LABEL) == x).most_common())
                               for x in ("yes", "no", NO_LABEL)},
        "gold_reports": dict(Counter(e["by"] for _, e in found if "by" in e).most_common()),
        "best_grade_without_gold": dict(sorted(Counter(str(e["best_grade"]) for _, e in found if "best_grade" in e).items(), reverse=True))}


def against_annotations(works: list[Work]) -> dict:
    """Our labels against the dataset's own annotations. They change no label and the judge never saw them: what does not
    agree is worth reading by hand (the judge may be wrong, or the annotation).

        roles              the dataset's own documents that were judged, by the role it gives them: how many are gold for a
                           target, and the best grade of each
        gold_distractors   the documents it calls irrelevant that are gold: "<case_id> <doc_id>"
        event_articles     the developments that are an event of the dataset, by the best grade an article the
                           event rests on got for it ("not_judged": none of them was among the documents)"""
    roles: dict[str, dict[str, Counter]] = {}
    odd, events = [], Counter()
    for w in works:
        role = {p.doc_id: p.role for p in w.pairs if p.source == "own"}
        best: dict[str, tuple[int, bool]] = {}
        for p in w.pairs:
            if p.answer and p.doc_id in role:
                grade, gold = best.get(p.doc_id, (0, False))
                best[p.doc_id] = max(grade, p.answer.grade), gold or p.used == "gold"
        for i, (grade, gold) in best.items():
            n = roles.setdefault(role[i], {"n": Counter(), "best": Counter()})
            n["n"].update(documents=1, gold=int(gold))
            n["best"][str(grade)] += 1
            if gold and role[i] == "distractor":
                odd.append(f"{w.case.case_id} {i}")
        linked = {d.development_id: d.lead for c in w.case.causes for d in c.developments if d.lead and not d.after_t0}
        leads = {x.lead_id: x for x in leads_of(w.case, EVENT)} if linked else {}
        for target_id, lead in linked.items():
            x = leads.get(lead)
            grades = [p.answer.grade for p in w.pairs if x and p.answer and p.target.target_id == target_id
                      and (x.rests_on(p.doc_id, p.title) or any(map(x.rests_on, p.copies)))]
            events[str(max(grades)) if grades else "not_judged"] += 1
    return {"roles": {r: {"documents": n["n"]["documents"], "gold": n["n"]["gold"], "best_grade": dict(sorted(n["best"].items(), reverse=True))}
                      for r, n in sorted(roles.items())},
            "gold_distractors": odd, "event_articles": dict(sorted(events.items()))}


def sections(state: State) -> dict:
    kept = [w for w in state.works if w.case.kept]
    with_gold = [w for w in kept if w.pre_t0 == "gold"]
    targets = [(w, t) for w in state.works for t in w.case.targets()]
    return prune({
        "steps": state.steps,
        "result": {
            "cases": dict(Counter(w.pre_t0 for w in kept).most_common()),
            "causes_with_evidence": dict(Counter(w.coverage for w in kept).most_common()),
            "causes": cause_counts(kept),
            "with_stated_gold": sum(row(w)["info"]["stated"] for w in with_gold),
            "targets": {o: {"all": sum(t.origin == o for _, t in targets),
                            "with_gold": sum(t.origin == o and bool(w.gold(t.target_id)) for w, t in targets)}
                        for o in ORIGINS if o in ("stated", "hypothesised") or any(t.origin == o for _, t in targets)},
            "gold_copies": sum(len({i for ids in w.gold_copies.values() for i in ids}) for w in state.works),
            "gold_per_case": quartiles([len({p.doc_id for p in w.pairs if p.used == "gold"}) for w in with_gold]),
        },
        "against_annotations": against_annotations(state.works),
        "llm": state.calls.report(),
    })


def write(state: State) -> StageResult:
    return write_stage(state, map(row, state.works), sections(state), filter(None, map(judge_row, state.works)))
