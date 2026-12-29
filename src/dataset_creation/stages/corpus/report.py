"""Stage corpus: what it writes about a case (its row of corpus.jsonl, and the case from it again; its file to read,
cases/<case>.json), the blocks of funnel.json, and step write, in data_build/5_corpus/<dataset>/.
"""

from collections import Counter

from dataset_creation.shared.pool.store import Texts, pool_index
from dataset_creation.pipeline import samples
from dataset_creation.pipeline.funnel import StageResult, prune, quartiles
from dataset_creation.pipeline.state import write_stage
from dataset_creation.schema import Case
from dataset_creation.stages.corpus.work import State
from utils.io import write_jsonl


def row(state: State, case: Case) -> dict:
    ids = state.docs.get(case.case_id, [])
    dates = [d for i in ids if (d := state.about[i]["date"])]
    own = len(set(ids) & set(case.doc_ids()))   # the others were selected for it, also when they are another dataset's
    return {"case_id": case.case_id, "task2_excluded": case.task2_excluded, "docs": ids,
            "info": {"documents": len(ids), "own": own, "articles": len(ids) - own, "gold": len(set(case.gold_doc_ids) & set(ids)),
                     "first": min(dates, default=None), "last": max(dates, default=None)}}


def apply(case: Case, row: dict) -> None:
    """The case as this stage left it, from its row."""
    case.task2_excluded = row["task2_excluded"]
    case.pre_t0_doc_ids = row["docs"]
    case.meta["corpus"] = row["info"]


def case_view(state: State, case: Case) -> dict:
    """cases/<case>.json: the question, T0 and the documents of the corpus by date, the gold ones marked."""
    gold, r = set(case.gold_doc_ids), row(state, case)
    return {"case": {"case_id": case.case_id, "question": case.question, "t0": case.t0},
            "decision": {"task2_excluded": case.task2_excluded, **r["info"]},
            "documents": [f"{state.about[i]['date'] or 'undated'}  {'GOLD  ' if i in gold else ''}{state.about[i]['title']}  [{i}]"
                          for i in r["docs"]]}


def write(state: State) -> StageResult:
    ctx = state.ctx
    texts = Texts(pool_index(set(state.about)))
    write_jsonl(ctx.paths.docs_file(ctx.stage), (texts.row(i) for i in sorted(state.about)))
    texts.close()
    infos = [row(state, c)["info"] for c in state.eligible if state.docs.get(c.case_id)]
    used_by = Counter(i for ids in state.docs.values() for i in ids)
    return write_stage(state, (row(state, c) for c in state.eligible), lambda c: case_view(state, c), prune({
        "steps": state.steps,
        "result": {"cases_with_corpus": len(infos), "documents": len(state.about),
                   "documents_of_several_cases": sum(n > 1 for n in used_by.values()),
                   "documents_per_case": quartiles([i["documents"] for i in infos]),
                   "only_gold_is_y_hat": sum(bool(c.reference) and set(c.gold_doc_ids) == {c.reference.doc_id} for c in state.eligible if c.task2_excluded is None),
                   "gold_per_case": quartiles([i["gold"] for i in infos])},
        "to_read": samples.to_read(ctx.cfg, state.eligible, "on_the_way_to_task2")}), llm=False)
