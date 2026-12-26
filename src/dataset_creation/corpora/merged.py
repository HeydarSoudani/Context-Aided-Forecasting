"""The merged corpus as every stage after corpus reads it: the files stage corpus leaves in
data_build/1_corpus/, and the text of the documents a judge reads.

    corpus.jsonl      the merged corpus, one row per document                     (stages/corpus/build.py)
    selected.jsonl    per case, the forecast-news documents selected for it       (stages/corpus/build.py)
    manifest.json     counts, inputs and the corpus's ``version``                 (stages/corpus/build.py)
    coverage.jsonl    one row per case of every dataset: {case_id, dataset, coverage}
    sample.jsonl      cases to read by hand, of every dataset

A stage after corpus, a dataset and an outside record read these through this module only, never through
the modules that build them.

``corpus_index`` and ``Texts`` read single documents: through an index made once per corpus version
(data_build/1_corpus/reference_index/<version>.jsonl: per document its place in corpus.jsonl, its
expectation words and its title), so a run reads only the articles it needs. A ``Candidate`` is a document
chosen for a case, with its ``excerpt``: the whole text when it is short, else the best paragraphs. Which
documents are chosen is each stage's own (reference: candidates.py; causes: prepare.py;
relevance: pool.py, through a BM25 search of the corpus, search.py).
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from dataset_creation.pipeline.paths import CORPUS_MANIFEST, MERGED_CORPUS
from dataset_creation.schema import Case
from utils import console
from utils.io import iter_jsonl, read_json, write_jsonl

CORPUS_FILE = MERGED_CORPUS / "corpus.jsonl"
SELECTED_FILE = MERGED_CORPUS / "selected.jsonl"
MANIFEST_FILE = CORPUS_MANIFEST
COVERAGE_FILE = MERGED_CORPUS / "coverage.jsonl"
SAMPLE_FILE = MERGED_CORPUS / "sample.jsonl"


def manifest() -> dict | None:
    """The corpus's manifest; None when it is not built."""
    return read_json(MANIFEST_FILE) if MANIFEST_FILE.is_file() else None


def version() -> str:
    """The version of the corpus; an error when it is not built."""
    found = (manifest() or {}).get("version")
    if not found or not CORPUS_FILE.is_file():
        raise FileNotFoundError(f"{CORPUS_FILE} or its manifest missing: run stage 'corpus' first")
    return found


def selected_for(prefix: str = "") -> dict[str, dict]:
    """case_id -> its row of selected.jsonl ({docs, top}) for the cases whose id starts with ``prefix``."""
    if not SELECTED_FILE.is_file():
        return {}
    return {r["case_id"]: r for r in iter_jsonl(SELECTED_FILE) if r["case_id"].startswith(prefix)}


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
COPY_SHARE = 0.8   # on the dev corpus, texts of one title share either more (wire copies) or less (weekly columns)


@dataclass
class Candidate:
    doc_id: str
    date: str | None
    source: str                    # own | corpus | annotation (Dr-CiK's evidence statements, stage causes)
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


def content_words(text: str) -> set[str]:
    """The words of a text that say what it is about."""
    return {w for w in WORD.findall(text.lower()) if w not in STOP}


def question_words(case: Case) -> set[str]:
    return content_words(case.question)


def title_key(title: str, doc_id: str) -> str:
    """The same for the copies of one article (a wire story in several papers); without a title, the id. Stage
    reference goes by it alone; the stages after it compare the texts too (``copy_groups``)."""
    return re.sub(r"\W+", " ", title.lower()).strip() or doc_id


def same_text(a: str, b: str) -> bool:
    """Are the texts of two documents with one title copies? At least ``COPY_SHARE`` of the words of the shorter are
    in the other. A column has one title every week ("Match report & highlights") and another text each time."""
    x, y = (set(WORD.findall((t or "").lower())) for t in (a, b))
    return len(x & y) >= COPY_SHARE * min(len(x), len(y))


def copy_groups(ids: Iterable[str], texts: Callable[[str], tuple[str, str]]) -> list[list[str]]:
    """The documents, those that are copies of one article together (one title, ``same_text``), in the order given."""
    out: list[list[str]] = []
    of_title: dict[str, list[list[str]]] = {}
    for i in ids:
        title, text = texts(i)
        groups = of_title.setdefault(title_key(title, i), [])
        group = next((g for g in groups if same_text(text, texts(g[0])[1])), None)
        if group is None:
            groups.append([i])
            out.append(groups[-1])
        else:
            group.append(i)
    return out


def excerpt(text: str, words: set[str], max_chars: int, cues=cue_count) -> str:
    """The text a judge reads: all of it when short, else the best paragraphs in document order: those with
    the most ``words`` and cues (``cues(paragraph)``; default: expectation words; None: ``words`` only)."""
    text = (text or "").strip()
    if len(text) <= max_chars:
        return text
    paras = [p.strip() for p in re.split(r"\n\s*\n|\n", text) if p.strip()]
    scored = sorted(range(len(paras)), key=lambda i: -(2 * (cues(paras[i]) if cues else 0)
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


def _index_file() -> Path:
    path = INDEX_DIR / f"{version()}.jsonl"
    if not path.is_file():
        _build_index(path)
    return path


def same_title(titles: set[str]) -> dict[str, Entry]:
    """id -> its ``Entry``, for the documents of the corpus with one of these titles (``title_key``)."""
    out = {}
    if titles:
        for i, offset, length, cues, title in iter_jsonl(_index_file()):
            if title_key(title, i) in titles:
                out[i] = Entry(offset, length, cues, title)
    return out


def corpus_index(ids: set[str]) -> dict[str, Entry]:
    """id -> its ``Entry``, for the documents of ``ids`` the corpus holds."""
    if not ids:
        return {}
    out = {}
    with open(_index_file(), encoding="utf-8") as f:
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

    def title(self, doc_id: str) -> str:
        """The title alone: from the index, without reading the document."""
        e = self.index.get(doc_id)
        return e.title if e else ""

    def close(self) -> None:
        if self.file is not None:
            self.file.close()
