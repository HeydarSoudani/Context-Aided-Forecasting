"""Stage relevance, step pool: the documents to judge against each target of a case.

No search and no ranking: every document the case already has, its own (any role) and the forecast-news articles
stage corpus selected for it (with its question, never with a target), that is available from T0 - ``window_days``
to T0 - ``buffer_days``. Each is judged against every target. Copies (same title and text) are judged once, the
earliest; the others are kept with it (``Pair.copies``), since a copy of a gold document is as good an answer.

A case whose documents are available by design (Dr-CiK) has these only, whatever their dates.

The judge reads the whole text up to ``max_doc_chars``, else the paragraphs with the most words of the target.
"""

from dataclasses import dataclass, field

from dataset_creation.corpora.merged import Texts, content_words, copy_groups, corpus_index, excerpt, selected_for
from dataset_creation.schema import Case, Doc
from dataset_creation.stages.relevance.work import Pair, State, Work
from utils import console
from utils.io import iter_jsonl
from utils.normalize import shift


@dataclass
class Document:
    doc_id: str
    date: str | None               # None: available by design
    source: str                    # own | corpus
    title: str
    text: str
    copies: list[str] = field(default_factory=list)


def window(case: Case, cfg: dict) -> tuple[str, str]:
    """The first and the last day of the documents of a case."""
    return shift(case.t0, -int(cfg["window_days"])), shift(case.t0, -int(cfg["buffer_days"]))


def own_documents(case: Case, docs: dict[str, Doc], cfg: dict) -> list[Document]:
    """The case's own documents with text: those available by design when it has any, else those in the window."""
    own = [docs[i] for i in dict.fromkeys(case.doc_ids()) if i in docs and docs[i].text.strip()]
    if any(d.available_by_design for d in own):
        return [Document(d.doc_id, None, "own", d.title, d.text.strip()) for d in own if d.available_by_design]
    start, end = window(case, cfg)
    return [Document(d.doc_id, d.available, "own", d.title, d.text.strip()) for d in own
            if d.available and start <= d.available <= end]


def articles(case: Case, selected: dict[str, dict], cfg: dict) -> dict[str, str]:
    """id -> date of the selected articles in the window."""
    start, end = window(case, cfg)
    return {r[0]: r[1] for r in (selected.get(case.case_id) or {}).get("docs") or [] if r[1] and start <= r[1] <= end}


def without_copies(found: list[Document]) -> list[Document]:
    """The documents by date, of the copies of one only the earliest, with the ids of the others."""
    by_id = {d.doc_id: d for d in sorted(found, key=lambda d: (d.date or "", d.doc_id))}
    out = []
    for first, *others in copy_groups(by_id, lambda i: (by_id[i].title, by_id[i].text)):
        by_id[first].copies = others
        out.append(by_id[first])
    return out


def pairs(case: Case, documents: list[Document], cfg: dict) -> list[Pair]:
    """Every target of the case with every document."""
    limit = int(cfg["max_doc_chars"])
    return [Pair(t, d.doc_id, d.date, d.source, d.title, excerpt(d.text, words, limit, None), copies=d.copies)
            for t in case.targets() for words in (content_words(t.text),) for d in documents]


def run(ctx) -> State:
    cfg = ctx.cfg["relevance"]
    if int(cfg["window_days"]) < int(cfg["buffer_days"]):
        raise ValueError(f"--window-days {cfg['window_days']}: must be at least relevance.buffer_days ({cfg['buffer_days']})")
    cases = ctx.read_input()
    eligible = ctx.eligible(cases)
    state = State(ctx, cfg, cases, eligible, [Work(c) for c in eligible])
    todo = [w for w in state.works if w.case.targets()]   # without a target there is nothing to judge
    docs = {d["doc_id"]: Doc(**d) for d in iter_jsonl(ctx.paths.docs_file("source"))}
    own = {w.case.case_id: own_documents(w.case, docs, cfg) for w in todo}
    selected = selected_for(f"{ctx.dataset}/")
    days = {w.case.case_id: articles(w.case, selected, cfg) for w in todo}
    texts = Texts(corpus_index({i for found in days.values() for i in found}))
    judged = {"own": 0, "corpus": 0}
    n_copies = without_document = 0
    bar = console.step_bar(len(todo), "the documents before T0", unit="case")
    try:
        for w in todo:
            found = own[w.case.case_id]
            have = {d.doc_id for d in found}
            if not any(d.date is None for d in found):   # else: available by design, these only
                for i, day in days[w.case.case_id].items():
                    if i not in have:
                        title, text = texts(i)
                        if text.strip():
                            found.append(Document(i, day, "corpus", title, text.strip()))
            documents = without_copies(found)
            w.pairs = pairs(w.case, documents, cfg)
            for d in documents:
                judged[d.source] += 1
            n_copies += len(found) - len(documents)
            without_document += not documents
            bar.update(1)
    finally:
        bar.close()
        texts.close()
    state.steps["pool"] = {
        "cases": len(cases), "on_the_way_to_task2": len(state.works), "without_target": len(state.works) - len(todo),
        "window_days": int(cfg["window_days"]),
        "documents": judged, "copies_left_out": n_copies, "cases_without_document": without_document,
        "targets": sum(len(w.case.targets()) for w in state.works),
        "pairs": sum(len(w.pairs) for w in state.works),
        "progress": ctx.progress}
    return state
