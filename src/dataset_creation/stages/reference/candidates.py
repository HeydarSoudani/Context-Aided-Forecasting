"""Stage reference: the documents of a case that may state y_hat, for the judge
(judge.py: its passages). No search.

A case's candidates come only from what it already has (shared/pool/documents.py, as in stages causes and relevance):
  - its own documents (the dataset's; ``own_roles``, never the outcome role), with text;
  - the forecast-news articles stage articles selected for it (data_build/1_articles/selected.jsonl).

A document is a candidate when
  - it is dated by the hook's latest date (default: buffer_days before the outcome became known) and,
    for a selected article, not before T1 - days_before (an own document has no lower bound: the dataset
    gave it to the case, and Dr-CiK's T1 can be years after its forecast date); undated ones only if
    available by design;
  - its title or text has an expectation word (``text.CUES``: expected, forecast, consensus, odds, favourite,
    poll, guidance, ...) at least ``min_cues`` times;
  - the dataset reads it for the case (``judge_reads``, on its whole text; default: all).
Only then the caps: the own documents first (supporting before the others, newest first, at most
``max_own_docs``), then up to ``max_corpus_docs`` selected articles by their BM25 score from stage
articles: ``recent_share`` of them from the last ``recent_days`` before the outcome (previews of the
event: where expectations are, and where T0 lands), the rest from the whole window, at most
``max_per_month`` per month (``pick_corpus``). Of the copies of one article (same title and text) the
earliest with an expectation word is read, ranked by the best score of them: its date is the day the
expectation was stated.

The documents that a sentence on what was expected rests on, in the dataset's annotations, come first in both
(dataset_creation/shared/leads.py): they still need an expectation word and the days, and the judge is not told which they are.
``leads`` of the counts: how many of them are read, and how many of these would not have been (each in the place of another).

Each has an excerpt to read (``excerpt``): the whole text up to ``max_doc_chars``, else the
paragraphs with the most expectation words and question words, in document order.

How a document of the pool is read: shared/pool/store.py; its expectation words and its excerpt: shared/text.py.

Also here (``case_dates``): the dates of every document of a case (own ones with text, and the
selected articles), from which the documents before and after T0 are counted.
"""

from collections import Counter, defaultdict
from dataclasses import replace

from dataset_creation.shared.pool.store import selected_for
from dataset_creation.shared.text import cue_count, excerpt, question_words
from dataset_creation.shared.pool.documents import Document, Pool, day_of
from dataset_creation.shared.leads import Lead
from dataset_creation.shared.passages import Passage
from dataset_creation.schema import Case, Doc
from dataset_creation.stages.reference.contract import Hooks
from utils import console
from utils.normalize import shift


def pick_corpus(found: list[Document], known: str, cfg: dict, reads=None, counts: Counter | None = None,
                first=lambda d: False) -> list[Document]:
    """The selected articles to read, of ``found``: ``recent_share`` of ``max_corpus_docs`` from the last
    ``recent_days`` before the outcome was known (where expectations about the event are), the rest
    from the whole window, at most ``max_per_month`` a month; best BM25 score first in each.
    ``reads(document)``: does the dataset read it for the case (asked only of an article about to be
    taken; None: all). ``first(document)``: those that come before the others, whatever their score."""
    counts = Counter() if counts is None else counts
    ok = sorted(found, key=lambda d: (not first(d), -d.best_score, d.doc_id))
    asked: dict[str, bool] = {}

    def read(d: Document) -> bool:
        if reads is None:
            return True
        if d.doc_id not in asked:
            asked[d.doc_id] = bool(reads(d))
            counts["corpus_not_for_case"] += not asked[d.doc_id]
        return asked[d.doc_id]

    total = int(cfg["max_corpus_docs"])
    recent, recent_from = int(total * float(cfg["recent_share"]) + 0.5), shift(known, -int(cfg["recent_days"]))
    out: list[Document] = []
    taken: set[str] = set()
    per_month: dict[str, int] = defaultdict(int)
    for d in ok:
        if len(out) >= recent:
            break
        if d.date >= recent_from and read(d):
            out.append(d)
            taken.add(d.doc_id)
            per_month[d.date[:7]] += 1
    for d in ok:
        if len(out) >= total:
            break
        if d.doc_id in taken or per_month[d.date[:7]] >= cfg["max_per_month"] or not read(d):
            continue
        per_month[d.date[:7]] += 1
        out.append(d)
    return out


def with_expectation(d: Document, pool: Pool, min_cues: int) -> Document | None:
    """Of an article and its copies the earliest with ``min_cues`` expectation words, the others as its copies."""
    group = [d, *d.copies]
    first = next((x for x in group if pool.index[x.doc_id].cues >= min_cues), None)
    return None if first is None else replace(first, copies=[x for x in group if x is not first])


def load_selected(cases: list[Case], hooks: Hooks) -> dict[str, dict]:
    """case_id -> its row of stage articles's selection (none when the dataset uses no articles)."""
    return selected_for(f"{cases[0].dataset}/") if cases and hooks.USE_CORPUS else {}


def case_dates(cases: list[Case], docs: dict[str, Doc], selected: dict[str, dict]) -> dict[str, list[str]]:
    """case_id -> the sorted dates of its documents: own ones with text, and the selected articles."""
    dates: dict[str, list[str]] = {}
    for case in cases:
        d = [day_of(docs[r.doc_id], case) for r in case.docs if r.doc_id in docs and docs[r.doc_id].text.strip()]
        d = [x for x in d if x]
        d += [r[1] for r in (selected.get(case.case_id) or {}).get("docs") or [] if r[1]]
        dates[case.case_id] = sorted(d)
    return dates


def gather(cases: list[Case], pool: Pool, cfg: dict, hooks: Hooks, known: dict[str, str],
           leads: dict[str, list[Lead]] | None = None) -> tuple[dict, dict]:
    """(case_id -> [Passage], metrics). ``cases``: as the judge's side gets them (judge.blind); ``pool``: made of the
    whole cases, so that it knows their outcome documents; ``known``: case_id -> the day the outcome became known;
    ``leads``: case_id -> what its annotations say was expected (None: nothing)."""
    window, max_chars, min_cues = int(cfg["days_before"]), int(cfg["max_doc_chars"]), int(cfg["min_cues"])
    roles = set(cfg["own_roles"])
    narrowed = hooks.judge_reads is not Hooks.judge_reads   # the dataset reads only some documents of a case

    picked: dict[str, list[Passage]] = {}
    counts = Counter()
    bar = console.step_bar(len(cases), "the documents the judge reads", unit="case")
    with bar:
        for case in cases:
            bar.update(1)
            picked[case.case_id] = []
            if not case.t1:
                continue
            last = hooks.latest_date(case, cfg, known[case.case_id])
            words = question_words(case)
            said = (leads or {}).get(case.case_id) or []

            def is_led(d: Document) -> bool:
                return any(x.rests_on(c.doc_id, c.title) for x in said for c in (d, *d.copies))   # noqa: B023
            inside = [d for d in pool.own(case, end=last) if d.role in roles]
            counts["own_outside_window"] += sum(d.role in roles for d in pool.own(case)) - len(inside)
            own = []
            for d in inside:
                if cue_count(f"{d.title}\n{d.text}") < min_cues:
                    counts["own_without_cues"] += 1
                elif not hooks.judge_reads(case, d.title, d.text):
                    counts["own_not_for_case"] += 1
                else:
                    own.append(d)
            own.sort(key=lambda d: (d.role == "supporting", d.date), reverse=True)
            without = {d.doc_id for d in own[:cfg["max_own_docs"]]}
            own.sort(key=lambda d: not is_led(d))   # stable: else as before
            counts["own_over_cap"] += max(0, len(own) - int(cfg["max_own_docs"]))
            own = own[:cfg["max_own_docs"]]
            found = pool.articles(case, shift(case.t1, -window), last, skip={d.doc_id for d in own})
            copies = sum(len(d.copies) for d in found)
            with_cues = [first for d in found if (first := with_expectation(d, pool, min_cues))]
            counts["corpus_outside_window"] += pool.outside(case, shift(case.t1, -window), last)
            counts["corpus_copies"] += copies
            counts["corpus_without_cues"] += len(found) - len(with_cues)
            reads = (lambda d: hooks.judge_reads(case, d.title, d.text)) if narrowed else None   # noqa: B023
            corpus = pick_corpus(with_cues, known[case.case_id], cfg, reads, counts, is_led)
            if said:
                without |= {d.doc_id for d in pick_corpus(with_cues, known[case.case_id], cfg, reads)}
                led = {d.doc_id for d in own + corpus if is_led(d)}
                counts["led"] += len(led)
                counts["led_new"] += len(led - without)
            passages = [Passage.of(d, excerpt(d.text, words, max_chars)) for d in own + corpus]
            picked[case.case_id] = [p for p in passages if p.text]
            counts["own"] += len(own)
            counts["corpus"] += len(corpus)

    def part(name: str, reasons: tuple[str, ...]) -> dict:
        return {"read": counts[name], **{r: counts[f"{name}_{r}"] for r in reasons}}

    return picked, {"selected_articles": len(pool.index),
                    **({"leads": {"cases": sum(map(bool, leads.values())), "read": counts["led"], "not_read_without": counts["led_new"]}}
                       if any((leads or {}).values()) else {}),
                    "own": part("own", ("outside_window", "without_cues", "not_for_case", "over_cap")),
                    "corpus": part("corpus", ("outside_window", "copies", "without_cues", "not_for_case"))}
