"""Stage causes, step prepare: the cases with a y_hat, how their miss is worded (``Hooks.miss``), and the
passages step explain reads.

The passages of a case are documents it already has, no search: its own (the dataset's, any role) and the
forecast-news articles stage corpus selected for it, dated from the day the outcome became known (that of
stage reference), the articles up to ``post_days`` later. The date alone does not make a passage one about
the outcome (a preview can appear on the same day): step explain asks for the sentence that reports it.

  own       at most ``max_own_docs``: the outcome documents first, then the earliest
  articles  at most ``max_corpus_docs``, copies (same title) read once: ``early_share`` of them from the first
            ``early_days``, when the outcome is explained, the rest from the whole span; best first: the BM25
            score of stage corpus (against the question), plus the share it has of the names in the question
            (of two articles on quarterly revenue, the one about this company), plus the share of the names in
            y and y_hat, which the question may not have ("who will win ...")

A passage is the whole text up to ``max_doc_chars``, else its paragraphs with the most words of the
question, names, and sentences that give a reason about one of them (``REASONS``).
"""

import re

from dataset_creation.pipeline.llm_calls import LLMCalls
from dataset_creation.schema import Case, Doc
from dataset_creation.stages.causes.contract import Hooks
from dataset_creation.stages.causes.explain import Passage
from dataset_creation.stages.causes.work import State, Work
from dataset_creation.stages.corpus.outputs import selected_for
from dataset_creation.stages.reference.candidates import Candidate, Texts, corpus_index, excerpt, question_words
from dataset_creation.stages.reference.contract import shift
from utils import console
from utils.io import iter_jsonl

REASONS = re.compile(
    r"\b(because|due to|owing to|thanks to|as a result|result(?:ed|ing) (?:of|from|in)|caused?|causing|reasons?|driven|"
    r"drove|led (?:to|by)|leading to|after|amid|following|in response|retaliat\w+|reflect(?:s|ed|ing)?|"
    r"attribut\w+|blam\w+|cit(?:ed|ing)|explain\w*|contribut\w+|fuel+ed|sparked|prompted|triggered|boosted|"
    r"weighed|hurt by|helped by|why)\b", re.I)
NAME = re.compile(r"\b[A-Z][\w'’-]{3,}")
NO_NAME = set("united states what which will when where does have monthly quarterly".split())   # "US" in most articles; first words


def reason_counter(words: set[str]):
    """paragraph -> its sentences that have a word that gives a reason and one of ``words``."""
    def count(text: str) -> int:
        sentences = re.split(r"(?<=[.!?])\s+", text)
        return sum(bool(REASONS.search(s)) and any(w in s.lower() for w in words) for s in sentences)
    return count


def names(text: str) -> set[str]:
    """The names in a text, in lower case (without a possessive "'s")."""
    return {re.sub(r"['’]s?$", "", n.lower()) for n in NAME.findall(text)} - NO_NAME


def answer_names(case: Case) -> set[str]:
    return names(f"{case.meta['reference']['y']} {case.reference.value}")


def share(wanted: set[str], text: str) -> float:
    return sum(n in text for n in wanted) / len(wanted) if wanted else 0.0


def own_passages(case: Case, docs: dict[str, Doc], known: str, words: set[str], cfg: dict) -> list[Candidate]:
    out = []
    for ref in case.docs:
        doc = docs.get(ref.doc_id)
        if doc and doc.text.strip() and doc.available and doc.available >= known:
            out.append(Candidate(ref.doc_id, doc.available, "own", ref.role, doc.title,
                                 excerpt(doc.text, words, int(cfg["max_doc_chars"]), reason_counter(words))))
    return sorted(out, key=lambda c: (c.role != "outcome", c.date))[:int(cfg["max_own_docs"])]


def articles(case: Case, rows: list, texts: Texts, known: str, words: set[str], skip: set[str], cfg: dict) -> list[Candidate]:
    """``rows``: (doc id, date, BM25 score), those of the span only."""
    asked, answers, top = names(case.question), answer_names(case), max((s for _, _, s in rows), default=0) or 1
    best: dict[str, tuple] = {}   # title -> the (-score, date, id) of its earliest copy, at the best score of them
    for i, day, score in rows:
        if i in skip or i not in texts.index:
            continue
        title, text = texts(i)
        have = f"{title}\n{text}".lower()
        value = score / top + share(asked, have) + share(answers, have)
        key = re.sub(r"\W+", " ", title.lower()).strip() or i
        old = best.get(key)
        best[key] = (-value, day, i) if old is None else (min(old[0], -value), *min((old[1], old[2]), (day, i)))
    ranked = sorted(best.values())
    total, until = int(cfg["max_corpus_docs"]), shift(known, int(cfg["early_days"]))
    early = [r for r in ranked if r[1] <= until][:int(total * float(cfg["early_share"]) + 0.5)]
    chosen = early + [r for r in ranked if r not in early][:total - len(early)]
    return [Candidate(i, day, "corpus", title=texts(i)[0], excerpt=excerpt(texts(i)[1], words, int(cfg["max_doc_chars"]), reason_counter(words)))
            for _, day, i in chosen]


def run(ctx, hooks: Hooks) -> State:
    cfg = ctx.cfg["causes"]
    cases = ctx.read_input()
    llm = ctx.cfg["llm"]
    state = State(ctx, cfg, hooks, cases, ctx.eligible(cases), LLMCalls(ctx, llm), LLMCalls(ctx, llm | (cfg.get("statement_llm") or {})))
    docs = {d["doc_id"]: Doc(**d) for d in iter_jsonl(ctx.paths.docs_file("source"))}
    own_choice = {c.case_id: hooks.passages(c, docs) for c in state.eligible}
    selected = selected_for(f"{ctx.dataset}/") if any(v is None for v in own_choice.values()) else {}
    rows = {}
    for c in state.eligible:
        known = c.meta["reference"]["known"]
        found = (selected.get(c.case_id) or {}).get("docs") or [] if own_choice[c.case_id] is None else []
        rows[c.case_id] = [(r[0], r[1], float(r[2])) for r in found if r[1] and known <= r[1] <= shift(known, int(cfg["post_days"]))]
    texts = Texts(corpus_index({r[0] for found in rows.values() for r in found}))
    bar = console.step_bar(len(state.eligible), "the documents after the outcome", unit="case")
    try:
        for case in state.eligible:
            known = case.meta["reference"]["known"]
            picked = own_choice[case.case_id]
            if picked is None:
                words = question_words(case) | names(case.question) | answer_names(case)
                own = own_passages(case, docs, known, words, cfg)
                picked = own + articles(case, rows[case.case_id], texts, known, words, {c.doc_id for c in own}, cfg)
            w = Work(case, hooks.miss(case), known)
            w.passages = [Passage(c.doc_id, c.date, c.source, c.role, c.title, c.excerpt) for c in picked if c.excerpt.strip()]
            state.works.append(w)
            bar.update(1)
    finally:
        bar.close()
        texts.close()
    state.steps["prepare"] = {
        "cases": len(cases), "on_the_way_to_task2": len(state.eligible),
        "passages": {"own": sum(p.source != "corpus" for w in state.works for p in w.passages),
                     "corpus": sum(p.source == "corpus" for w in state.works for p in w.passages)},
        "cases_without_passage": sum(not w.passages for w in state.works),
        "progress": ctx.progress}
    return state
