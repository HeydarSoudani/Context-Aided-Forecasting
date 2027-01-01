"""Stage relevance, step prepare: the documents to judge against each target of a case.

They are documents of the case from T0 - ``days_before`` to T0 - ``buffer_days`` (shared/pool/documents.py, the same for every
stage): its own, with every target, and for each target the best of the usable articles for its text (shared/search_space/select.py); with
--search-space-reduction no all of them, with every target. Those the dataset marks as reporting the outcome are never among them. Copies are judged once, the earliest; the others are kept with it (``Pair.copies``),
since a copy of a gold document is as good an answer. A dataset whose documents are available by design (Dr-CiK)
has these only, whatever their dates.

The texts are read whole, a long one in parts (shared/passages.py); a document gets the best grade of its parts (judge.py).
"""

from collections import Counter
from collections.abc import Callable

from dataset_creation.pipeline.funnel import quartiles
from dataset_creation.shared.passages import passages_of
from dataset_creation.shared.pool.documents import Document, open_pool
from dataset_creation.shared.search_space.select import open_search
from dataset_creation.schema import Case, Target
from dataset_creation.stages.relevance.work import Pair, State, Work
from dataset_creation.windows import before_t0
from utils import console


def pairs(case: Case, documents_of: Callable[[Target], list[Document]]) -> list[Pair]:
    """Every target of the case with each of its documents (``documents_of``), by their passages."""
    passages: dict[str, list[Pair]] = {}   # of a document: split once, for all targets
    out = []
    for t in case.targets():
        for d in documents_of(t):
            if d.doc_id not in passages:
                passages[d.doc_id] = passages_of([d], Pair, target=t)
            out += [Pair(p.doc_id, p.date, p.source, p.role, p.title, p.body, part=p.part, parts=p.parts, target=t, copies=[c.doc_id for c in d.copies])
                    for p in passages[d.doc_id]]
    return out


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
    search = open_search(ctx)
    for w in todo:
        days = before_t0(w.case.t0, first, last)
        documents = pool.documents(w.case, *days)
        w.pairs = pairs(w.case, lambda t: search.select(w.case, documents, t.text, *days))
        read = {p.doc_id for p in w.pairs}
        judged.update(d.source for d in documents if d.doc_id in read)
        n_copies += sum(len(d.copies) for d in documents)
        per_case.append(len(read))
        bar.update(1)
    bar.close()
    search.save()
    state.steps["prepare"] = {
        "cases": len(cases), "on_the_way_to_task2": len(state.works), "without_target": len(state.works) - len(todo),
        "days_before": first, "search": search.report(),
        "documents": {"own": judged["own"], "articles": judged["corpus"]}, "documents_per_case": quartiles(per_case), "copies_left_out": n_copies,
        "cases_without_document": per_case.count(0),
        "targets": sum(len(w.case.targets()) for w in state.works),
        "passages": sum(len(w.pairs) for w in state.works),   # each with a target: the calls at most
        "progress": ctx.progress}
    return state
