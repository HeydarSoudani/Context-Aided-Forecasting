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
    """The corpus by reference (work.py ``Corpus``; read.py puts it together), and the gold and the judged documents in it."""
    c = state.corpora[case.case_id]
    return row_of(case, days=c.days and list(c.days), articles=c.articles, own=c.own, left_out=c.left_out, gold=case.gold_doc_ids, judged=c.judged)


def apply(case: Case, row: dict) -> None:
    """The case as this stage left it, from its row."""
    case.outcome_of(row)


def write(state: State) -> StageResult:
    ctx, lookup = state.ctx, Lookup(state.docs)
    own, file = sorted({i for c in state.corpora.values() for i in c.own}), ctx.paths.docs_file(ctx.stage)
    if own:
        write_jsonl(file, map(lookup.row, own))
    else:   # of an earlier run
        file.unlink(missing_ok=True)
    found = [(case, c) for case in state.eligible if (c := state.corpora[case.case_id]).own or c.articles]
    return write_stage(state, (row(state, c) for c in state.eligible), prune({
        "steps": state.steps,
        "result": {"documents_per_case": quartiles([len(c.own) + c.articles for _, c in found]),
                   "only_gold_is_y_hat": sum(bool(c.reference) and set(c.gold_doc_ids) == {c.reference.doc_id} for c in state.eligible),
                   "judged_per_case": quartiles([len(c.judged) for _, c in found]),
                   "gold_per_case": quartiles([len(case.gold_doc_ids) for case, _ in found])}}), llm=False)
