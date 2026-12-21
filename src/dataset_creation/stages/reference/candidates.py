"""Stage reference, step 1, candidates: the documents of a case that may state y_hat. No search.

A case's candidates come only from what it already has:
  - its own documents (the dataset's; ``own_roles``, never the outcome role), with text;
  - the forecast-news articles stage corpus selected for it (data_build/1_corpus/selected.jsonl).
Cases the dataset decides from its own data (``hooks.decide``: market prices) have none.

A document is a candidate when it is dated by the hook's latest date (default T1 - buffer_days) and,
for a selected article, not before T1 - window_days (an own document has no lower bound: the dataset
gave it to the case, and Dr-CiK's T1 can be years after its forecast date); undated ones only if
available by design; and its title or text has an
expectation word (``CUES``: expected, forecast, consensus, odds, favourite, poll, guidance, ...) at
least ``min_cues`` times. Per case: the own documents first (supporting before the others, newest
first, at most ``max_own_docs``), then up to ``max_corpus_docs`` selected articles by their BM25 score
from stage corpus: ``recent_share`` of them from the last ``recent_days`` before T1 (previews of the
event: where expectations are, and where T0 lands), the rest from the whole window, at most
``max_per_month`` per month (``pick_corpus``).

The LLM reads an excerpt of each (``excerpt``): the whole text up to ``max_doc_chars``, else the
paragraphs with the most expectation words and question words, in document order.

Also here (``case_dates``): the dates of every document of a case (own ones with text, and the
selected articles), from which step t0 counts the documents before and after a candidate T0.
"""

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from dataset_creation.schema import Case, Doc
from dataset_creation.stages.corpus.build import CORPUS_FILE, selected_for
from dataset_creation.stages.reference.hooks import Hooks, shift
from dataset_creation.pipeline import console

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
    score: float = 0.0             # BM25 score of stage corpus (selected articles)
    cues: int = 0
    title: str = ""
    excerpt: str = ""
    expectations: list[dict] = field(default_factory=list)   # filled by steps extract and verify

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["excerpt_chars"] = len(d.pop("excerpt"))
        return d


def cue_count(text: str) -> int:
    return len(CUES.findall(text))


def question_words(case: Case) -> set[str]:
    return {w for w in WORD.findall(case.question.lower()) if w not in STOP}


def excerpt(title: str, text: str, words: set[str], max_chars: int) -> str:
    """The text the LLM reads: all of it when short, else the best paragraphs in document order."""
    text = (text or "").strip()
    if len(text) <= max_chars:
        return text
    paras = [p.strip() for p in re.split(r"\n\s*\n|\n", text) if p.strip()]
    scored = sorted(range(len(paras)), key=lambda i: -(2 * cue_count(paras[i])
                                                        + len(words & set(WORD.findall(paras[i].lower())))
                                                        + (1 if i == 0 else 0)))
    keep, used = set(), 0
    for i in scored:
        if used + len(paras[i]) > max_chars and keep:
            continue
        keep.add(i)
        used += len(paras[i]) + 2
        if used >= max_chars:
            break
    out, last = [], -2
    for i in sorted(keep):
        if i != last + 1 and out:
            out.append("[...]")
        out.append(paras[i][:max_chars])
        last = i
    return "\n\n".join(out)


def _corpus_id(line: str) -> str | None:
    """The id of a corpus.jsonl row without parsing it (rows start with {"id": "...")."""
    if not line.startswith('{"id": "'):
        return None
    end = line.find('"', 8)
    return line[8:end] if end > 8 else None


def scan_corpus(ids: set[str], label: str, keep_text: bool):
    """Rows of corpus.jsonl whose id is in ``ids``: {id: (title, content)} if keep_text, else
    {id: (cue count, title)}. One pass over the file, with a bar over its size."""
    out: dict = {}
    if not ids:
        return out
    size = CORPUS_FILE.stat().st_size
    bar = console.step_bar(max(1, size // 2 ** 20), label, unit="MB")
    done_mb = 0
    with open(CORPUS_FILE, "rb") as f:
        read = 0
        for raw in f:
            read += len(raw)
            if read // 2 ** 20 > done_mb:
                bar.update(read // 2 ** 20 - done_mb)
                done_mb = read // 2 ** 20
            line = raw.decode("utf-8", "replace")
            i = _corpus_id(line)
            if i is None or i not in ids:
                continue
            row = json.loads(line)
            title, content = row.get("title") or "", row.get("content") or ""
            out[i] = (title, content) if keep_text else (cue_count(f"{title}\n{content}"), title)
    bar.close()
    return out


def pick_corpus(rows: list[tuple[str, str, float]], cues: dict, inside, skip: set[str], t1: str,
                cfg: dict) -> list[Candidate]:
    """The selected articles to read: ``recent_share`` of ``max_corpus_docs`` from the last
    ``recent_days`` before T1 (where expectations about the event are, and where T0 lands), the rest
    from the whole window, at most ``max_per_month`` a month; best BM25 score first in each."""
    ok, seen = [], set()
    for i, d, s in sorted(rows, key=lambda r: -r[2]):
        n, title = cues.get(i, (0, ""))
        key = re.sub(r"\W+", " ", title.lower()).strip()
        if not inside(d) or n < cfg["min_cues"] or i in skip or (key and key in seen):
            continue   # a syndicated copy (same title) is read once
        seen.add(key)
        ok.append((i, d, s))
    total = int(cfg["max_corpus_docs"])
    recent_from = shift(t1, -int(cfg["recent_days"]))
    out: list[Candidate] = []
    taken: set[str] = set()
    per_month: dict[str, int] = defaultdict(int)
    for i, d, s in [r for r in ok if r[1] >= recent_from][:round(total * float(cfg["recent_share"]))]:
        out.append(Candidate(i, d, "corpus", score=s, cues=cues[i][0]))
        taken.add(i)
        per_month[d[:7]] += 1
    for i, d, s in ok:
        if len(out) >= total:
            break
        if i in taken or per_month[d[:7]] >= cfg["max_per_month"]:
            continue
        per_month[d[:7]] += 1
        out.append(Candidate(i, d, "corpus", score=s, cues=cues[i][0]))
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
           selected: dict[str, dict]) -> tuple[dict, dict]:
    """(case_id -> [Candidate], metrics)."""
    window, max_chars = int(cfg["window_days"]), int(cfg["max_doc_chars"])
    roles = set(cfg["own_roles"])
    wanted = {c.case_id: [(r[0], r[1], float(r[2])) for r in (selected.get(c.case_id) or {}).get("docs") or [] if r[1]]
              for c in cases}

    all_ids = {i for rows in wanted.values() for i, _, _ in rows}
    cues = scan_corpus(all_ids, "expectation words in the selected articles", keep_text=False)

    picked: dict[str, list[Candidate]] = {}
    counts = Counter()
    for case in cases:
        if not case.t1:
            picked[case.case_id] = []
            continue
        first, last = shift(case.t1, -window), hooks.latest_date(case, cfg)
        inside = lambda day: day is not None and first <= day <= last   # noqa: E731
        own_inside = lambda day: day is not None and day <= last         # noqa: E731
        own = []
        for ref in case.docs:
            doc = docs.get(ref.doc_id)
            if doc is None or ref.role not in roles or not doc.text.strip():
                continue
            day = day_of(doc, case)
            if not own_inside(day):
                counts["own_outside_window"] += 1
                continue
            n = cue_count(f"{doc.title}\n{doc.text}")
            if n < cfg["min_cues"]:
                counts["own_without_cues"] += 1
                continue
            own.append(Candidate(ref.doc_id, day, "own", ref.role, cues=n, title=doc.title))
        own.sort(key=lambda c: (c.role == "supporting", c.date or ""), reverse=True)
        own = own[:cfg["max_own_docs"]]
        corpus = pick_corpus(wanted[case.case_id], cues, inside, {c.doc_id for c in own}, case.t1, cfg)
        picked[case.case_id] = own + corpus
        counts["own"] += len(own)
        counts["corpus"] += len(corpus)

    texts = scan_corpus({c.doc_id for cs in picked.values() for c in cs if c.source == "corpus"},
                        "text of the candidate articles", keep_text=True)
    for case in cases:
        words = question_words(case)
        for c in picked[case.case_id]:
            if c.source == "own":
                doc = docs[c.doc_id]
                c.excerpt = excerpt(doc.title, doc.text, words, max_chars)
            else:
                c.title, content = texts.get(c.doc_id, ("", ""))
                c.excerpt = excerpt(c.title, content, words, max_chars)
        picked[case.case_id] = [c for c in picked[case.case_id] if c.excerpt]
    return picked, {"own": counts["own"], "corpus": counts["corpus"],
                           "own_outside_window": counts["own_outside_window"],
                           "own_without_cues": counts["own_without_cues"],
                           "selected_articles_scanned": len(all_ids)}
