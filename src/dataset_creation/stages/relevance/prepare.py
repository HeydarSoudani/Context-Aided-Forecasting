"""Stage relevance, step prepare: the documents to judge against each target of a case.

They are all documents of the case from T0 - ``days_before`` to T0 - ``buffer_days`` (shared/pool/documents.py, the same for every
stage): its own and every usable article, each with every target. No search and no maximum. Those the dataset marks as reporting the
outcome are never among them. Copies are judged once, the earliest; the others are kept with it (``Pair.copies``),
since a copy of a gold document is as good an answer. A dataset whose documents are available by design (Dr-CiK)
has these only, whatever their dates.

The texts are read whole, a long one in parts (shared/passages.py); a document gets the best grade of its parts (judge.py).
"""

from collections import Counter

from dataset_creation.pipeline.funnel import quartiles
from dataset_creation.shared.passages import passages_of
from dataset_creation.shared.pool.documents import Document, open_pool
from dataset_creation.schema import Case
from dataset_creation.stages.relevance.work import Pair, State, Work
from dataset_creation.windows import before_t0
from utils import console


def pairs(case: Case, documents: list[Document]) -> list[Pair]:
    """Every target of the case with every document, by its passages."""
    targets = case.targets()
    if not targets:
        return []
    of_document = [(d, passages_of([d], Pair, target=targets[0])) for d in documents]
    return [Pair(p.doc_id, p.date, p.source, p.role, p.title, p.body, part=p.part, parts=p.parts, target=t, copies=[c.doc_id for c in d.copies])
            for t in targets for d, ps in of_document for p in ps]


def run(ctx) -> State:
    cfg = ctx.cfg["relevance"]
    first, last = int(cfg["days_before"]), int(cfg["buffer_days"])
    if first < last:
        raise ValueError(f"--days-before {first}: must be at least relevance.buffer_days ({last})")
    cases = ctx.read_input()
    eligible = ctx.eligible(cases)
    state = State(ctx, cfg, cases, eligible, [Work(c) for c in eligible])
    todo = [w for w in state.works if w.case.targets()]   # without a target there is nothing to judge
    judged, n_copies, per_case = Counter(), 0, []
    bar, pool = console.step_bar(len(todo), "the documents before T0", unit="case"), open_pool(ctx)
    for w in todo:
        documents = pool.documents(w.case, *before_t0(w.case.t0, first, last))
        w.pairs = pairs(w.case, documents)
        judged.update(d.source for d in documents)
        n_copies += sum(len(d.copies) for d in documents)
        per_case.append(len(documents))
        bar.update(1)
    bar.close()
    state.steps["prepare"] = {
        "cases": len(cases), "on_the_way_to_task2": len(state.works), "without_target": len(state.works) - len(todo),
        "days_before": first,
        "documents": {"own": judged["own"], "articles": judged["corpus"]}, "documents_per_case": quartiles(per_case), "copies_left_out": n_copies,
        "cases_without_document": per_case.count(0),
        "targets": sum(len(w.case.targets()) for w in state.works),
        "passages": sum(len(w.pairs) for w in state.works),   # each with a target: the calls at most
        "progress": ctx.progress}
    return state
