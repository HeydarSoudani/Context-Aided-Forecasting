"""Stage release: what it writes about a case (its row of release.jsonl, and the case from it again), the
blocks of funnel.json, and step write, in data_build/5_release/<dataset>/.
"""

from dataset_creation.pipeline.funnel import StageResult, prune, quartiles
from dataset_creation.pipeline.state import row_of, write_stage
from dataset_creation.schema import Case
from dataset_creation.shared.pool.documents import Lookup
from dataset_creation.stages.release.work import State
from utils.io import write_jsonl


def row(state: State, case: Case) -> dict:
    """The corpus by reference (work.py ``Corpus``; read.py puts it together), the gold and the judged documents in it, and the counts."""
    c = state.corpora[case.case_id]
    return row_of(case, days=c.days and list(c.days), own=c.own, left_out=c.left_out,
                  gold=case.gold_doc_ids, judged=c.judged,
                  info={"documents": len(c.own) + c.articles, "own": len(c.own), "articles": c.articles, "gold": len(case.gold_doc_ids),
                        "judged": len(c.judged), "first": c.first, "last": c.last})


def apply(case: Case, row: dict) -> None:
    """The case as this stage left it, from its row."""
    case.outcome_of(row)
    case.meta["release"] = row["info"]


def write(state: State) -> StageResult:
    ctx, lookup = state.ctx, Lookup(state.docs)
    write_jsonl(ctx.paths.docs_file(ctx.stage), (lookup.row(i) for i in sorted({i for c in state.corpora.values() for i in c.own})))
    rows = [row(state, c) for c in state.eligible]
    infos = [r["info"] for r in rows if r["info"]["documents"]]
    return write_stage(state, rows, prune({
        "steps": state.steps,
        "result": {"cases_with_corpus": len(infos), "documents": state.documents,
                   "documents_of_several_cases": state.of_several,
                   "documents_per_case": quartiles([i["documents"] for i in infos]),
                   "only_gold_is_y_hat": sum(bool(c.reference) and set(c.gold_doc_ids) == {c.reference.doc_id} for c in state.eligible),
                   "judged_per_case": quartiles([i["judged"] for i in infos]),
                   "gold_per_case": quartiles([i["gold"] for i in infos])}}), llm=False)
