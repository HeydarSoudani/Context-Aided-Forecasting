"""Stage relevance, step pool: the documents to judge against each target of a case.

Of a BM25 search over the merged corpus (corpora/search.py) with the text of the target, the ``per_target``
best, and of one with the question alone, the ``per_question`` best; both in the documents available from T0 -
``window_days`` to T0 - ``buffer_days``. Copies (same title) are judged once, the earliest. A case
whose documents are available by design (Dr-CiK) is searched in its own documents only. A case without a target
is not searched.

The judge reads the whole text up to ``max_doc_chars``, else the paragraphs with the most words of the target.
"""

from functools import lru_cache

from dataset_creation.corpora.merged import Texts, content_words, corpus_index, excerpt, title_key
from dataset_creation.corpora.search import Search
from dataset_creation.schema import Case, Doc
from dataset_creation.stages.relevance.work import Pair, State, Work
from utils import console
from utils.io import iter_jsonl
from utils.normalize import shift

COPIES = 3        # so many times the documents wanted are asked for, as copies are left out
QUESTION = ""     # the search with the question alone, beside those named by the id of their target


def without_copies(found: list[tuple], title_of) -> list[tuple]:
    """Documents with one title count once: the earliest of them, at the place of the best."""
    best: dict[str, tuple] = {}
    for row in found:
        key = title_key(title_of(row[0]), row[0])
        if key not in best or (row[1], row[0]) < (best[key][1], best[key][0]):
            best[key] = row   # a dict keeps the place of the first
    return list(best.values())


class OwnDocuments:
    """The documents of one case, for a dataset that declares them available at forecast time. Read as
    ``merged.Texts`` is."""

    def __init__(self, case: Case, docs: dict[str, Doc]):
        own = (docs[i] for i in case.doc_ids() if i in docs)
        self.docs = {d.doc_id: d for d in own if d.available_by_design and d.text.strip()}

    def __call__(self, doc_id: str) -> tuple[str, str]:
        return self.docs[doc_id].title, self.docs[doc_id].text

    def title(self, doc_id: str) -> str:
        return self.docs[doc_id].title

    def top(self, query: str, k: int) -> list[tuple]:
        """The ``k`` that share the most words with the query (a few dozen documents: no index)."""
        asked = content_words(query)
        scored = sorted(((len(asked & content_words(f"{d.title} {d.text}")), i) for i, d in self.docs.items()), key=lambda x: (-x[0], x[1]))
        return [(i, "", float(n)) for n, i in scored[:k] if n]


def queries(case: Case, cfg: dict) -> list[tuple[str, str, int]]:
    """The searches of a case: (its name, the query, the documents to keep)."""
    return [(QUESTION, case.question, int(cfg["per_question"])),
            *((t.target_id, t.text, int(cfg["per_target"])) for t in case.targets())]


def pairs(case: Case, found: dict[str, list[tuple]], texts, cfg: dict) -> list[Pair]:
    """Every target of the case with the documents of its own search and of the one with the question.
    ``found``: search -> [(doc id, date, score)], best first, copies among them."""
    read = lru_cache(maxsize=None)(texts)   # a document of the question's search is read for every target
    kept = {name: without_copies(found[name], texts.title)[:k] for name, _, k in queries(case, cfg)}
    out = []
    for t in case.targets():
        words = content_words(t.text)
        mine: dict[str, Pair] = {}
        for route, name in (("target", t.target_id), ("question", QUESTION)):
            for i, day, _ in kept[name]:
                if i in mine:
                    mine[i].routes.append(route)
                    continue
                title, text = read(i)
                mine[i] = Pair(t, i, day or None, [route], title, excerpt(text, words, int(cfg["max_doc_chars"]), None))
        out += mine.values()
    return out


def run(ctx) -> State:
    cfg = ctx.cfg["relevance"]
    cases = ctx.read_input()
    eligible = ctx.eligible(cases)
    state = State(ctx, cfg, cases, eligible, [Work(c) for c in eligible])
    docs = {d["doc_id"]: Doc(**d) for d in iter_jsonl(ctx.paths.docs_file("source"))}
    todo = [w for w in state.works if w.case.targets()]
    own = {w.case.case_id: OwnDocuments(w.case, docs) for w in todo}
    in_corpus = [w.case for w in todo if not own[w.case.case_id].docs]
    search = Search(ctx.dataset, int(ctx.cfg["corpus"]["score_words"])) if in_corpus else None

    found: dict[str, dict[str, list[tuple]]] = {}   # case -> search -> its rows
    for case in in_corpus:
        window = shift(case.t0, -int(cfg["window_days"])), shift(case.t0, -int(cfg["buffer_days"]))
        found[case.case_id] = {name: search.top(q, COPIES * k, *window) for name, q, k in queries(case, cfg)}
    texts = Texts(corpus_index({r[0] for rows in found.values() for f in rows.values() for r in f}))
    bar = console.step_bar(len(todo), "the documents before T0", unit="case")
    try:
        for w in todo:
            mine = own[w.case.case_id]
            if mine.docs:
                w.pairs = pairs(w.case, {name: mine.top(q, k) for name, q, k in queries(w.case, cfg)}, mine, cfg)
            else:
                w.pairs = pairs(w.case, found[w.case.case_id], texts, cfg)
            bar.update(1)
    finally:
        bar.close()
        texts.close()
    state.steps["pool"] = {
        "cases": len(cases), "on_the_way_to_task2": len(state.works), "without_target": len(state.works) - len(todo),
        "documents_indexed": len(search) if search else None,
        "targets": sum(len(w.case.targets()) for w in state.works),
        "pairs": sum(len(w.pairs) for w in state.works),
        "progress": ctx.progress}
    return state
