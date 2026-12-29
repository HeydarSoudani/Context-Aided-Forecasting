"""Stage causes, step prepare: the cases with a y_hat, how their miss is worded (``Hooks.miss``), and the
passages step extract reads.

The passages of a case are documents it already has, no search (shared/pool/documents.py): its own (the dataset's, any role) and the
forecast-news articles stage articles selected for it, dated from the day the outcome became known (that of
stage reference), the articles up to ``days_after`` later. The date alone does not make a passage one about
the outcome: step extract gives a 0 to one that is not.

  own       at most ``max_own_docs``: the outcome documents first, then the earliest
  articles  at most ``max_corpus_docs``, copies (same title and text) read once: ``early_share`` of them from the first
            ``early_days``, when the outcome is explained, the rest from the whole span; best first: the BM25
            score of stage articles (against the question), plus the share it has of the names in the question
            (of two articles on quarterly revenue, the one about this company), plus the share of the names in
            y and y_hat, which the question may not have ("who will win ...")

A passage is the whole text up to ``max_doc_chars``, else its paragraphs with the most words of the
question, names, and sentences that give a reason about one of them (``REASONS``).
"""

import re

from dataset_creation.shared.text import excerpt, question_words
from dataset_creation.shared.pool.documents import Document, Pool, open_pool
from dataset_creation.shared.leads import CAUSE, events_before, leads_of
from dataset_creation.pipeline.llm_calls import LLMCalls
from dataset_creation.schema import Case
from dataset_creation.stages.causes.contract import Hooks, Passage
from dataset_creation.stages.causes.work import State, Work
from dataset_creation.windows import before_t0
from utils import console
from utils.normalize import shift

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


def own_passages(case: Case, pool: Pool, known: str, words: set[str], cfg: dict) -> list[Passage]:
    found = sorted(pool.own(case, known, outcome=True), key=lambda d: (d.role != "outcome", d.date))[:int(cfg["max_own_docs"])]
    return [Passage.of(d, excerpt(d.text, words, int(cfg["max_doc_chars"]), reason_counter(words))) for d in found]


def articles(case: Case, pool: Pool, known: str, words: set[str], skip: set[str], cfg: dict) -> list[Passage]:
    found = pool.articles(case, known, shift(known, int(cfg["days_after"])), outcome=True, skip=skip)
    asked, answers, top = names(case.question), answer_names(case), max((d.best_score for d in found), default=0) or 1

    def score(d: Document) -> float:
        have = f"{d.title}\n{d.text}".lower()
        return d.score / top + share(asked, have) + share(answers, have)

    def rank(d: Document) -> tuple:   # of the copies of an article the earliest, at the best score of them
        return -max(map(score, (d, *d.copies))), d.date, d.doc_id
    ranked = sorted(found, key=rank)
    total, until = int(cfg["max_corpus_docs"]), shift(known, int(cfg["early_days"]))
    early = [d for d in ranked if d.date <= until][:int(total * float(cfg["early_share"]) + 0.5)]
    chosen = early + [d for d in ranked if d not in early][:total - len(early)]
    cues = reason_counter(words)
    return [Passage.of(d, excerpt(d.text, words, int(cfg["max_doc_chars"]), cues)) for d in chosen]


def add_leads(w: Work, pool: Pool, cfg: dict) -> None:
    """What the dataset's annotations give the steps select and link (dataset_creation/shared/leads.py)."""
    before, buffer = int(cfg["causes"]["days_before"]), int(cfg["relevance"]["buffer_days"])
    w.annotated = {i for x in leads_of(w.case, CAUSE) for i in x.doc_ids}
    w.events = events_before(w.case, before)
    if w.events:
        found = pool.documents(w.case, *before_t0(w.case.t0, before, buffer))
        w.documents_before = sum(bool(d.text) for d in found)


def run(ctx, hooks: Hooks) -> State:
    cfg = ctx.cfg["causes"]
    cases = ctx.read_input()
    llm = ctx.cfg["llm"]
    extract = LLMCalls(ctx, llm)
    state = State(ctx, cfg, cases, ctx.eligible(cases), extract,
                  *(LLMCalls(ctx, llm | (cfg.get(f"{step}_llm") or {}), cache_of=extract) for step in ("select", "develop", "link")))
    bar = console.step_bar(len(state.eligible), "the documents after the outcome", unit="case")
    with bar, open_pool(ctx, state.eligible) as pool:
        for case in state.eligible:
            known = case.meta["reference"]["known"]
            picked = hooks.passages(case, pool.docs, int(cfg["max_doc_chars"]))
            if picked is None:
                words = question_words(case) | names(case.question) | answer_names(case)
                own = own_passages(case, pool, known, words, cfg)
                picked = own + articles(case, pool, known, words, {p.doc_id for p in own}, cfg)
            state.works.append(Work(case, hooks.miss(case), known, [p for p in picked if p.text.strip()]))
            add_leads(state.works[-1], pool, ctx.cfg)
            bar.update(1)
    state.steps["prepare"] = {
        "cases": len(cases), "on_the_way_to_task2": len(state.eligible),
        "passages": {"own": sum(p.source != "corpus" for w in state.works for p in w.passages),
                     "corpus": sum(p.source == "corpus" for w in state.works for p in w.passages)},
        "cases_without_passage": sum(not w.passages for w in state.works),
        **({"leads": {"cases_with_annotated_causes": sum(bool(w.annotated) for w in state.works),
                      "cases_with_events": sum(bool(w.events) for w in state.works),
                      "events": sum(len(w.events) for w in state.works)}} if any(w.annotated or w.events for w in state.works) else {}),
        "progress": ctx.progress}
    return state
