"""Stage reference: the documents of a case that may state y_hat, for the judge
(judge.py: its passages). No search.

A case's candidates come only from what it already has:
  - its own documents (the dataset's; ``own_roles``, never the outcome role), with text;
  - the forecast-news articles stage corpus selected for it (data_build/1_corpus/selected.jsonl).

A document is a candidate when
  - it is dated by the hook's latest date (default: buffer_days before the outcome became known) and,
    for a selected article, not before T1 - window_days (an own document has no lower bound: the dataset
    gave it to the case, and Dr-CiK's T1 can be years after its forecast date); undated ones only if
    available by design;
  - its title or text has an expectation word (``CUES``: expected, forecast, consensus, odds, favourite,
    poll, guidance, ...) at least ``min_cues`` times;
  - the dataset reads it for the case (``judge_reads``, on its whole text; default: all).
Only then the caps: the own documents first (supporting before the others, newest first, at most
``max_own_docs``), then up to ``max_corpus_docs`` selected articles by their BM25 score from stage
corpus: ``recent_share`` of them from the last ``recent_days`` before the outcome (previews of the
event: where expectations are, and where T0 lands), the rest from the whole window, at most
``max_per_month`` per month (``pick_corpus``). Of the copies of one article (same title) the earliest is
read, ranked by the best score of them: its date is the day the expectation was stated.

Each has an excerpt to read (``excerpt``): the whole text up to ``max_doc_chars``, else the
paragraphs with the most expectation words and question words, in document order.

The corpus is read through an index made once per corpus version
(data_build/1_corpus/reference_index/<version>.jsonl: per document its place in corpus.jsonl, its
expectation words and its title), so a run reads only the articles it needs.

Also here (``case_dates``): the dates of every document of a case (own ones with text, and the
selected articles), from which the documents before and after T0 are counted.
"""

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from dataset_creation.pipeline.paths import MERGED_CORPUS
from dataset_creation.schema import Case, Doc
from dataset_creation.stages.corpus.outputs import CORPUS_FILE, manifest, selected_for
from dataset_creation.stages.reference.contract import Hooks, shift
from utils import console
from utils.io import write_jsonl

INDEX_DIR = MERGED_CORPUS / "reference_index"   # the index of corpus.jsonl, one file per corpus version

CUES = re.compile(
    r"\b(expect(?:s|ed|ing|ation|ations)?|forecast(?:s|ed|ers?|ing)?|predict(?:s|ed|ion|ions)?|"
    r"project(?:ed|ion|ions)|consensus|estimate[sd]?|analysts?|favou?rites?|favou?red|odds|bookmakers?|"
    r"betting|polls?|polling|surveys?|guidance|outlook|anticipat(?:e|es|ed|ion)|target(?:s|ed)?|"
    r"likely|unlikely|chances?|probability|tipped|front-?runner|seeded|priced in|plans? to|planned|"
    r"budget(?:s|ed)?|scheduled|on track)\b", re.I)
WORD = re.compile(r"[a-z0-9]{4,}")
STOP = set("what will which when that this with from their there have been were would could should about "
           "between after before than into over under more less does year years month months week weeks "
           "quarter percent".split())


@dataclass
class Candidate:
    doc_id: str
    date: str | None
    source: str                    # own | corpus
    role: str = ""                 # the dataset's role (own documents)
    title: str = ""
    excerpt: str = ""


@dataclass
class Entry:
    """A document of corpus.jsonl in the index: where its row is, its expectation words, its title."""

    offset: int
    length: int
    cues: int
    title: str


def cue_count(text: str) -> int:
    return len(CUES.findall(text))


def question_words(case: Case) -> set[str]:
    return {w for w in WORD.findall(case.question.lower()) if w not in STOP}


def excerpt(text: str, words: set[str], max_chars: int, cues=cue_count) -> str:
    """The text a judge reads: all of it when short, else the best paragraphs in document order: those with
    the most ``words`` and cues (``cues(paragraph)``; default: expectation words)."""
    text = (text or "").strip()
    if len(text) <= max_chars:
        return text
    paras = [p.strip() for p in re.split(r"\n\s*\n|\n", text) if p.strip()]
    scored = sorted(range(len(paras)), key=lambda i: -(2 * cues(paras[i])
                                                        + len(words & set(WORD.findall(paras[i].lower())))
                                                        + (1 if i == 0 else 0)))
    keep, used = set(), 0
    for i in scored:
        if used + len(paras[i]) > max_chars and keep:
            continue
        keep.add(i)
        used += len(paras[i]) + 9   # with the "[...]" that may come before it
        if used >= max_chars:
            break
    out, last = [], -2
    for i in sorted(keep):
        if i != last + 1 and out:
            out.append("[...]")
        out.append(paras[i][:max_chars])
        last = i
    return "\n\n".join(out)


def _build_index(path: Path) -> None:
    """One pass over corpus.jsonl: [id, offset, length, expectation words, title] per document."""
    bar = console.step_bar(max(1, CORPUS_FILE.stat().st_size // 2 ** 20), "index of the corpus (once per corpus version)", unit="MB")

    def rows():
        offset = done_mb = 0
        with open(CORPUS_FILE, "rb") as f:
            for raw in f:
                row = json.loads(raw)
                title, content = row.get("title") or "", row.get("content") or ""
                yield [row["id"], offset, len(raw), cue_count(f"{title}\n{content}"), title]
                offset += len(raw)
                if offset // 2 ** 20 > done_mb:
                    bar.update(offset // 2 ** 20 - done_mb)
                    done_mb = offset // 2 ** 20
    try:
        write_jsonl(path, rows())
    finally:
        bar.close()


def corpus_index(ids: set[str]) -> dict[str, Entry]:
    """id -> its ``Entry``, for the documents of ``ids`` the corpus holds."""
    if not ids:
        return {}
    version = (manifest() or {}).get("version")
    if not version or not CORPUS_FILE.is_file():
        raise FileNotFoundError(f"{CORPUS_FILE} or its manifest missing: run stage 'corpus' first")
    path = INDEX_DIR / f"{version}.jsonl"
    if not path.is_file():
        _build_index(path)
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:   # a row starts with ["<id>", : parsed only when wanted
            if line[2:line.find('"', 2)] in ids:
                i, offset, length, cues, title = json.loads(line)
                out[i] = Entry(offset, length, cues, title)
    return out


class Texts:
    """(title, content) of a document of the index, read from its place in corpus.jsonl."""

    def __init__(self, index: dict[str, Entry]):
        self.index, self.file = index, None

    def __call__(self, doc_id: str) -> tuple[str, str]:
        e = self.index.get(doc_id)
        if e is None:
            return "", ""
        if self.file is None:
            self.file = open(CORPUS_FILE, "rb")
        self.file.seek(e.offset)
        row = json.loads(self.file.read(e.length))
        return row.get("title") or "", row.get("content") or ""

    def close(self) -> None:
        if self.file is not None:
            self.file.close()


def pick_corpus(rows: list[tuple[str, str, float]], index: dict[str, Entry], inside, skip: set[str], known: str,
                cfg: dict, reads=None, counts: Counter | None = None) -> list[Candidate]:
    """The selected articles to read: ``recent_share`` of ``max_corpus_docs`` from the last
    ``recent_days`` before the outcome was known (where expectations about the event are), the rest
    from the whole window, at most ``max_per_month`` a month; best BM25 score first in each.
    ``rows``: (doc id, date, score); ``reads(doc_id)``: does the dataset read it for the case (asked
    only of an article about to be taken; None: all)."""
    counts = Counter() if counts is None else counts
    copies: dict[str, list] = {}   # title -> [best score, date, id] of its earliest copy
    for i, d, s in rows:
        e = index.get(i)
        if e is None or i in skip:
            continue
        if not inside(d):
            counts["corpus_outside_window"] += 1
            continue
        if e.cues < cfg["min_cues"]:
            counts["corpus_without_cues"] += 1
            continue
        key = re.sub(r"\W+", " ", e.title.lower()).strip() or i
        have = copies.get(key)
        if have is None:
            copies[key] = [s, d, i]
        else:   # a syndicated copy (same title): read once, the earliest, at the best score
            counts["corpus_copies"] += 1
            have[0] = max(have[0], s)
            if (d, i) < (have[1], have[2]):
                have[1], have[2] = d, i
    ok = sorted(((i, d, s) for s, d, i in copies.values()), key=lambda r: (-r[2], r[0]))
    asked: dict[str, bool] = {}

    def read(i: str) -> bool:
        if reads is None:
            return True
        if i not in asked:
            asked[i] = bool(reads(i))
            counts["corpus_not_for_case"] += not asked[i]
        return asked[i]

    total = int(cfg["max_corpus_docs"])
    recent, recent_from = int(total * float(cfg["recent_share"]) + 0.5), shift(known, -int(cfg["recent_days"]))
    out: list[Candidate] = []
    taken: set[str] = set()
    per_month: dict[str, int] = defaultdict(int)
    for i, d, _ in ok:
        if len(out) >= recent:
            break
        if d >= recent_from and read(i):
            out.append(Candidate(i, d, "corpus", title=index[i].title))
            taken.add(i)
            per_month[d[:7]] += 1
    for i, d, _ in ok:
        if len(out) >= total:
            break
        if i in taken or per_month[d[:7]] >= cfg["max_per_month"] or not read(i):
            continue
        per_month[d[:7]] += 1
        out.append(Candidate(i, d, "corpus", title=index[i].title))
    return out


def day_of(doc: Doc, case: Case) -> str | None:
    """A document's availability date; an undated one available by design is available at the
    forecast date (``question_start``)."""
    return doc.available or (case.question_start if doc.available_by_design else None)


def load_selected(cases: list[Case], hooks: Hooks) -> dict[str, dict]:
    """case_id -> its row of stage corpus's selection (none when the dataset uses no corpus)."""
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


def gather(cases: list[Case], docs: dict[str, Doc], cfg: dict, hooks: Hooks,
           selected: dict[str, dict], known: dict[str, str]) -> tuple[dict, dict]:
    """(case_id -> [Candidate], metrics). ``known``: case_id -> the day the outcome became known."""
    window, max_chars = int(cfg["window_days"]), int(cfg["max_doc_chars"])
    roles = set(cfg["own_roles"])
    wanted = {c.case_id: [(r[0], r[1], float(r[2])) for r in (selected.get(c.case_id) or {}).get("docs") or [] if r[1]]
              for c in cases}
    index = corpus_index({i for rows in wanted.values() for i, _, _ in rows})
    texts = Texts(index)
    narrowed = hooks.judge_reads is not Hooks.judge_reads   # the dataset reads only some documents of a case

    picked: dict[str, list[Candidate]] = {}
    counts = Counter()
    bar = console.step_bar(len(cases), "the documents the judge reads", unit="case")
    try:
        for case in cases:
            bar.update(1)
            picked[case.case_id] = []
            if not case.t1:
                continue
            first, last = shift(case.t1, -window), hooks.latest_date(case, cfg, known[case.case_id])
            inside = lambda day: day is not None and first <= day <= last   # noqa: E731
            words = question_words(case)
            own = []
            for ref in case.docs:
                doc = docs.get(ref.doc_id)
                if doc is None or ref.role not in roles or not doc.text.strip():
                    continue
                day = day_of(doc, case)
                if day is None or day > last:
                    counts["own_outside_window"] += 1
                elif cue_count(f"{doc.title}\n{doc.text}") < cfg["min_cues"]:
                    counts["own_without_cues"] += 1
                elif not hooks.judge_reads(case, doc.title, doc.text):
                    counts["own_not_for_case"] += 1
                else:
                    own.append(Candidate(ref.doc_id, day, "own", ref.role, doc.title, excerpt(doc.text, words, max_chars)))
            own.sort(key=lambda c: (c.role == "supporting", c.date or ""), reverse=True)
            counts["own_over_cap"] += max(0, len(own) - int(cfg["max_own_docs"]))
            own = own[:cfg["max_own_docs"]]
            corpus = pick_corpus(wanted[case.case_id], index, inside, {c.doc_id for c in own}, known[case.case_id], cfg,
                                 (lambda i: hooks.judge_reads(case, *texts(i))) if narrowed else None, counts)   # noqa: B023
            for c in corpus:
                c.excerpt = excerpt(texts(c.doc_id)[1], words, max_chars)
            picked[case.case_id] = [c for c in own + corpus if c.excerpt]
            counts["own"] += len(own)
            counts["corpus"] += len(corpus)
    finally:
        bar.close()
        texts.close()
    def part(name: str, reasons: tuple[str, ...]) -> dict:
        return {"read": counts[name], **{r: counts[f"{name}_{r}"] for r in reasons}}

    return picked, {"selected_articles": len(index),
                    "own": part("own", ("outside_window", "without_cues", "not_for_case", "over_cap")),
                    "corpus": part("corpus", ("outside_window", "without_cues", "copies", "not_for_case"))}
