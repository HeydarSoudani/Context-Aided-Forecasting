"""Stage relevance, step pool: the documents to judge against each target of a case.

Of a BM25 search over the merged corpus (corpora/search.py) with the text of the target, the ``per_target``
best, and of one with the question alone, the ``per_question`` best; both in the documents available from T0 -
``window_days`` to T0 - ``buffer_days``. Of a target's, ``recent_share`` come from the last ``recent_days`` before
T0, as far as there are any: a target is mostly about the weeks before T0, and the words alone also find the same
subject a year earlier. Copies (same title and text) are judged once, the earliest; the others the corpus holds in
the window are kept with it (``Pair.copies``), since a copy of a gold document is as good an answer. A case
whose documents are available by design (Dr-CiK) is searched in its own documents only. A case without a target
is not searched.

The judge reads the whole text up to ``max_doc_chars``, else the paragraphs with the most words of the target.
"""

from functools import lru_cache

from dataset_creation.corpora.merged import Texts, content_words, copy_groups, corpus_index, excerpt, same_text, same_title, title_key
from dataset_creation.corpora.search import Search
from dataset_creation.schema import Case, Doc
from dataset_creation.stages.relevance.work import Pair, State, Work
from utils import console
from utils.io import iter_jsonl
from utils.normalize import shift

COPIES = 3        # so many times the documents wanted are asked for, as copies are left out
QUESTION = ""     # the search with the question alone, beside those named by the id of their target


def choose(found: list[tuple], texts, k: int, recent: int = 0, recent_from: str = "") -> list[tuple]:
    """The ``k`` documents of a search to judge, of ``found`` (best first): up to ``recent`` dated from
    ``recent_from`` on, then the best of the others. Copies count once: the earliest, at the place of the best."""
    row = {r[0]: r for r in found}
    ranked = [min((row[i] for i in g), key=lambda r: (r[1], r[0])) for g in copy_groups(row, texts)]
    late = [r for r in ranked if r[1] >= recent_from][:recent]
    return late + [r for r in ranked if r not in late][:k - len(late)]


class OwnDocuments:
    """The documents of one case, for a dataset that declares them available at forecast time. Read as
    ``merged.Texts`` is."""

    def __init__(self, case: Case, docs: dict[str, Doc]):
        own = (docs[i] for i in case.doc_ids() if i in docs)
        self.docs = {d.doc_id: d for d in own if d.available_by_design and d.text.strip()}

    def __call__(self, doc_id: str) -> tuple[str, str]:
        return self.docs[doc_id].title, self.docs[doc_id].text

    def top(self, query: str, k: int) -> list[tuple]:
        """The ``k`` that share the most words with the query (a few dozen documents: no index)."""
        asked = content_words(query)
        scored = sorted(((len(asked & content_words(f"{d.title} {d.text}")), i) for i, d in self.docs.items()), key=lambda x: (-x[0], x[1]))
        return [(i, "", float(n)) for n, i in scored[:k] if n]


def queries(case: Case, cfg: dict) -> list[tuple[str, str, int]]:
    """The searches of a case: (its name, the query, the documents to keep)."""
    return [(QUESTION, case.question, int(cfg["per_question"])),
            *((t.target_id, t.text, int(cfg["per_target"])) for t in case.targets())]


def recent(k: int, cfg: dict) -> int:
    """How many of the ``k`` documents of a target come from the last ``recent_days``."""
    return int(k * float(cfg["recent_share"]) + 0.5)


def search_corpus(case: Case, search: Search, cfg: dict) -> dict[str, list[tuple]]:
    """search -> [(doc id, date, score)], best first, copies among them; of a target also its best recent ones."""
    start, end = shift(case.t0, -int(cfg["window_days"])), shift(case.t0, -int(cfg["buffer_days"]))
    late = shift(case.t0, -int(cfg["recent_days"]))
    out = {}
    for name, query, k in queries(case, cfg):
        rows = search.top(query, COPIES * k, start, end)
        if name != QUESTION:
            rows += [r for r in search.top(query, COPIES * recent(k, cfg), late, end) if r not in rows]   # these score lower
        out[name] = rows
    return out


def pairs(case: Case, found: dict[str, list[tuple]], texts, cfg: dict) -> list[Pair]:
    """Every target of the case with the documents of its own search and of the one with the question.
    ``found``: as ``search_corpus`` gives it."""
    read = lru_cache(maxsize=None)(texts)   # a document of the question's search is read for every target
    late = shift(case.t0, -int(cfg["recent_days"]))
    kept = {name: choose(found[name], read, k, 0 if name == QUESTION else recent(k, cfg), late)
            for name, _, k in queries(case, cfg)}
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


def add_copies(works: list[Work], search: Search, cfg: dict) -> None:
    """``Pair.copies``: the other copies of its document that the corpus holds in the window of the case."""
    index = same_title({title_key(p.title, p.doc_id) for w in works for p in w.pairs if p.title})
    day = {i: d for i, d in zip(search.ids, search.dates) if i in index}   # without the other datasets' documents
    of_title: dict[str, list[str]] = {}
    for i in day:
        of_title.setdefault(title_key(index[i].title, i), []).append(i)
    texts = Texts(index)
    read = lru_cache(maxsize=None)(texts)
    try:
        for w in works:
            start, end = shift(w.case.t0, -int(cfg["window_days"])), shift(w.case.t0, -int(cfg["buffer_days"]))
            for p in w.pairs:
                same = [i for i in of_title.get(title_key(p.title, p.doc_id), []) if start <= day[i] <= end and i != p.doc_id]
                p.copies = sorted(i for i in same if same_text(read(p.doc_id)[1], read(i)[1]))
    finally:
        texts.close()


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

    found = {case.case_id: search_corpus(case, search, cfg) for case in in_corpus}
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
    if search:
        add_copies([w for w in todo if w.case.case_id in found], search, cfg)
    state.steps["pool"] = {
        "cases": len(cases), "on_the_way_to_task2": len(state.works), "without_target": len(state.works) - len(todo),
        "documents_indexed": len(search) if search else None,
        "targets": sum(len(w.case.targets()) for w in state.works),
        "pairs": sum(len(w.pairs) for w in state.works),
        "progress": ctx.progress}
    return state
