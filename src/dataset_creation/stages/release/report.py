"""Stage release: what it writes about a case (its row of release.jsonl, and the case from it again; its file to read,
cases/<case>.json), the blocks of funnel.json, and step write, in data_build/5_release/<dataset>/.
"""

from dataset_creation.pipeline.funnel import StageResult, prune, quartiles
from dataset_creation.pipeline.state import write_stage
from dataset_creation.schema import Case
from dataset_creation.shared.pool.documents import Lookup
from dataset_creation.stages.release.work import State
from utils.io import write_jsonl


def row(state: State, case: Case) -> dict:
    """The corpus by reference (work.py ``Corpus``; read.py puts it together), the gold and the judged documents in it, and the counts. Of a
    case that waits only the reason."""
    c = state.corpora.get(case.case_id)
    if c is None:
        return {"case_id": case.case_id, **case.decision()}
    return {"case_id": case.case_id, **case.decision(), "days": c.days and list(c.days), "own": c.own, "left_out": c.left_out,
            "gold": case.gold_doc_ids, "judged": case.pre_t0_doc_ids,   # of stage relevance, which ran before
            "info": {"documents": len(c.own) + c.articles, "own": len(c.own), "articles": c.articles, "gold": len(case.gold_doc_ids),
                     "judged": len(case.pre_t0_doc_ids), "first": c.first, "last": c.last}}


def apply(case: Case, row: dict) -> None:
    """The case as this stage left it, from its row."""
    case.outcome_of(row)
    if "info" in row:
        case.meta["release"] = row["info"]


def case_view(state: State, case: Case) -> dict:
    """cases/<case>.json: the question, T0, the counts, and by date the own and the gold documents. The articles are named by their days only:
    there are tens of thousands."""
    gold, r = set(case.gold_doc_ids), row(state, case)
    shown = sorted({*r.get("own", ()), *gold} & set(state.shown), key=lambda i: (state.shown[i][0], i))
    return {"case": {"case_id": case.case_id, "question": case.question, "t0": case.t0},
            "decision": {**case.decision(), **r.get("info", {})}, "days": r.get("days"),
            "own_and_gold": [f"{state.shown[i][0]}  {'GOLD  ' if i in gold else ''}{state.shown[i][1]}  [{i}]" for i in shown]}


def write(state: State) -> StageResult:
    ctx, lookup = state.ctx, Lookup(state.docs)
    write_jsonl(ctx.paths.docs_file(ctx.stage), (lookup.row(i) for i in sorted({i for c in state.corpora.values() for i in c.own})))
    infos = [r["info"] for c in state.eligible if (r := row(state, c)).get("info", {}).get("documents")]
    return write_stage(state, (row(state, c) for c in state.eligible), lambda c: case_view(state, c), prune({
        "steps": state.steps,
        "result": {"cases_with_corpus": len(infos), "documents": state.documents,
                   "documents_of_several_cases": state.of_several,
                   "documents_per_case": quartiles([i["documents"] for i in infos]),
                   "only_gold_is_y_hat": sum(bool(c.reference) and set(c.gold_doc_ids) == {c.reference.doc_id} for c in state.eligible if c.kept),
                   "judged_per_case": quartiles([i["judged"] for i in infos]),
                   "gold_per_case": quartiles([i["gold"] for i in infos])}}), llm=False)
