"""Stage relevance, step prepare: the documents to judge against each target of a case.

They are all the documents of the case (shared/pool/documents.py: its own and every article of the pool)
from T0 - ``days_before`` to T0 - ``buffer_days``, each with every target. Those the dataset marks as reporting the
outcome are never among them. Copies are judged once, the earliest; the others are kept with it (``Pair.copies``),
since a copy of a gold document is as good an answer. A dataset whose documents are available by design (Dr-CiK)
has these only, whatever their dates.

With a corpus chosen by date a case can have tens of thousands of documents, and every one of them with every target is a call
of the LLM. How this stage is to choose what to judge of them is not decided yet. Until then it stops before any call when
a case has more than ``max_pairs_per_case``.

The judge reads the whole text up to ``max_doc_chars``, else the paragraphs with the most words of the target.
"""

from collections import Counter

from dataset_creation.shared.text import content_words, excerpt
from dataset_creation.shared.pool.documents import Document, open_pool
from dataset_creation.schema import Case
from dataset_creation.stages.relevance.work import Pair, State, Work
from dataset_creation.windows import before_t0
from utils import console


def pairs(case: Case, documents: list[Document], cfg: dict) -> list[Pair]:
    """Every target of the case with every document."""
    limit = int(cfg["max_doc_chars"])
    return [Pair.of(d, excerpt(d.text, words, limit, None), target=t, copies=[c.doc_id for c in d.copies])
            for t in case.targets() for words in (content_words(t.text),) for d in documents]


def check_size(found: list[tuple[Case, int]], most: int) -> None:
    """Raises when a case has more pairs of a target and a document than ``most``. ``found``: the cases, with their documents."""
    pairs_of = {case.case_id: len(case.targets()) * n for case, n in found}
    over = {i: n for i, n in pairs_of.items() if n > most}
    if over:
        raise RuntimeError(f"{len(over)} of {len(pairs_of)} cases have more than {most:,} pairs of a target and a document "
                           f"(all cases: {sum(pairs_of.values()):,}, one LLM call each). The corpus is chosen by date only, and which of its "
                           "documents this stage judges is not decided yet. For a small test: fewer --days-before; the limit: "
                           "relevance.max_pairs_per_case")


def run(ctx) -> State:
    cfg = ctx.cfg["relevance"]
    first, last = int(cfg["days_before"]), int(cfg["buffer_days"])
    if first < last:
        raise ValueError(f"--days-before {first}: must be at least relevance.buffer_days ({last})")
    cases = ctx.read_input()
    eligible = ctx.eligible(cases)
    state = State(ctx, cfg, cases, eligible, [Work(c) for c in eligible])
    todo = [w for w in state.works if w.case.targets()]   # without a target there is nothing to judge
    judged, n_copies, without_document = Counter(), 0, 0
    bar = console.step_bar(len(todo), "the documents before T0", unit="case")
    with bar, open_pool(ctx, [w.case for w in todo]) as pool:
        of_case = [pool.before(w.case, *before_t0(w.case.t0, first, last)) for w in todo]
        check_size([(w.case, len(found)) for w, found in zip(todo, of_case)], int(cfg["max_pairs_per_case"]))
        for w, found in zip(todo, of_case):
            documents = [d for d in found if d.text]
            w.pairs = pairs(w.case, documents, cfg)
            judged.update(d.source for d in documents)
            n_copies += sum(len(d.copies) for d in documents)
            without_document += not documents
            bar.update(1)
    state.steps["prepare"] = {
        "cases": len(cases), "on_the_way_to_task2": len(state.works), "without_target": len(state.works) - len(todo),
        "days_before": first,
        "documents": {"own": judged["own"], "corpus": judged["corpus"]}, "copies_left_out": n_copies,
        "cases_without_document": without_document,
        "targets": sum(len(w.case.targets()) for w in state.works),
        "pairs": sum(len(w.pairs) for w in state.works),
        "progress": ctx.progress}
    return state
