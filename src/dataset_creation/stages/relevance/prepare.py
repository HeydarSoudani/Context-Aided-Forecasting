"""Stage relevance, step prepare: the documents to judge against each target of a case.

They are all the documents of the case (corpora/pool.py: its own and the articles stage corpus selected for it)
from T0 - ``window_days`` to T0 - ``buffer_days``, each with every target. Those the dataset marks as reporting the
outcome are never among them. Copies are judged once, the earliest; the others are kept with it (``Pair.copies``),
since a copy of a gold document is as good an answer. A dataset whose documents are available by design (Dr-CiK)
has these only, whatever their dates.

The judge reads the whole text up to ``max_doc_chars``, else the paragraphs with the most words of the target.
"""

from collections import Counter

from dataset_creation.corpora.merged import content_words, excerpt
from dataset_creation.corpora.pool import Document, open_pool
from dataset_creation.schema import Case
from dataset_creation.stages.relevance.work import Pair, State, Work
from utils import console
from utils.normalize import shift


def pairs(case: Case, documents: list[Document], cfg: dict) -> list[Pair]:
    """Every target of the case with every document."""
    limit = int(cfg["max_doc_chars"])
    return [Pair.of(d, excerpt(d.text, words, limit, None), target=t, copies=[c.doc_id for c in d.copies])
            for t in case.targets() for words in (content_words(t.text),) for d in documents]


def run(ctx) -> State:
    cfg = ctx.cfg["relevance"]
    first, last = int(cfg["window_days"]), int(cfg["buffer_days"])
    if first < last:
        raise ValueError(f"--relevance-window-days {first}: must be at least relevance.buffer_days ({last})")
    cases = ctx.read_input()
    eligible = ctx.eligible(cases)
    state = State(ctx, cfg, cases, eligible, [Work(c) for c in eligible])
    todo = [w for w in state.works if w.case.targets()]   # without a target there is nothing to judge
    judged, n_copies, without_document = Counter(), 0, 0
    bar = console.step_bar(len(todo), "the documents before T0", unit="case")
    with bar, open_pool(ctx, [w.case for w in todo]) as pool:
        for w in todo:
            found = pool.documents(w.case, shift(w.case.t0, -first), shift(w.case.t0, -last))
            documents = [d for d in found if d.text]
            w.pairs = pairs(w.case, documents, cfg)
            judged.update(d.source for d in documents)
            n_copies += sum(len(d.copies) for d in documents)
            without_document += not documents
            bar.update(1)
    state.steps["prepare"] = {
        "cases": len(cases), "on_the_way_to_task2": len(state.works), "without_target": len(state.works) - len(todo),
        "window_days": first,
        "documents": {"own": judged["own"], "corpus": judged["corpus"]}, "copies_left_out": n_copies,
        "cases_without_document": without_document,
        "targets": sum(len(w.case.targets()) for w in state.works),
        "pairs": sum(len(w.pairs) for w in state.works),
        "progress": ctx.progress}
    return state
