"""The merged pool as every stage after pool reads it: the files stage pool leaves in
data_build/1_pool/, and the text of the documents a judge reads.

    pool.jsonl        the merged pool, one row per document                       (stages/pool/build.py)
    selected.jsonl    per case, the forecast-news documents selected for it       (stages/pool/build.py)
    manifest.json     counts, inputs, days and the pool's ``version``             (stages/pool/build.py)
    coverage.jsonl    one row per case of every dataset: {case_id, dataset, coverage}
    sample.jsonl      cases to read by hand, of every dataset

A stage after pool, a dataset and an outside record read these through this module only, never through
the modules that build them.

``pool_index`` and ``Texts`` read single documents: through an index made once per pool version
(data_build/1_pool/reference_index/<version>.jsonl: per document its place in pool.jsonl, its
expectation words and its title), so a run reads only the articles it needs. ``excerpt``: what a judge reads
of a document, the whole text when it is short, else the best paragraphs. The documents of a case between two days: pool.py; which of them are read is each stage's own (reference:
candidates.py; causes and relevance: prepare.py).
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

from dataset_creation.pipeline.paths import POOL_MANIFEST, POOL_ROOT
from dataset_creation.schema import Case
from utils import console
from utils.io import iter_jsonl, read_json, write_jsonl

POOL_FILE = POOL_ROOT / "pool.jsonl"
SELECTED_FILE = POOL_ROOT / "selected.jsonl"
MANIFEST_FILE = POOL_MANIFEST
COVERAGE_FILE = POOL_ROOT / "coverage.jsonl"
SAMPLE_FILE = POOL_ROOT / "sample.jsonl"


def manifest() -> dict | None:
    """The pool's manifest; None when it is not built."""
    return read_json(MANIFEST_FILE) if MANIFEST_FILE.is_file() else None


def version() -> str:
    """The version of the pool; an error when it is not built."""
    found = (manifest() or {}).get("version")
    if not found or not POOL_FILE.is_file():
        raise FileNotFoundError(f"{POOL_FILE} or its manifest missing: run stage 'pool' first")
    return found


def selected_for(prefix: str = "") -> dict[str, dict]:
    """case_id -> its row of selected.jsonl ({docs, top}) for the cases whose id starts with ``prefix``."""
    if not SELECTED_FILE.is_file():
        return {}
    return {r["case_id"]: r for r in iter_jsonl(SELECTED_FILE) if r["case_id"].startswith(prefix)}


INDEX_DIR = POOL_ROOT / "reference_index"   # the index of pool.jsonl, one file per pool version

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
COPY_SHARE = 0.8   # on the dev pool, texts of one title share either more (wire copies) or less (weekly columns)


@dataclass
class Entry:
    """A document of pool.jsonl in the index: where its row is, its expectation words, its title."""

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
    """The same for the copies of one article (a wire story in several papers); without a title, the id. The
    texts are compared too (corpora/pool.py)."""
    return re.sub(r"\W+", " ", title.lower()).strip() or doc_id


def same_text(a: str, b: str) -> bool:
    """Are the texts of two documents with one title copies? At least ``COPY_SHARE`` of the words of the shorter are
    in the other. A column has one title every week ("Match report & highlights") and another text each time."""
    x, y = (set(WORD.findall((t or "").lower())) for t in (a, b))
    return len(x & y) >= COPY_SHARE * min(len(x), len(y))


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
    """One pass over pool.jsonl: [id, offset, length, expectation words, title] per document."""
    bar = console.step_bar(max(1, POOL_FILE.stat().st_size // 2 ** 20), "index of the pool (once per pool version)", unit="MB")

    def rows():
        offset = done_mb = 0
        with open(POOL_FILE, "rb") as f:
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
        for old in set(INDEX_DIR.glob("*.jsonl")) - {path}:   # of a pool that is no more
            old.unlink(missing_ok=True)
    return path


def pool_index(ids: set[str]) -> dict[str, Entry]:
    """id -> its ``Entry``, for the documents of ``ids`` the pool holds."""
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
    """The text of a document of the index, read from its place in pool.jsonl."""

    def __init__(self, index: dict[str, Entry]):
        self.index, self.file = index, None

    def __call__(self, doc_id: str) -> str:
        return self.row(doc_id).get("content") or "" if doc_id in self.index else ""

    def row(self, doc_id: str) -> dict:
        """The whole row of a document of the index."""
        e = self.index[doc_id]
        if self.file is None:
            self.file = open(POOL_FILE, "rb")
        self.file.seek(e.offset)
        return json.loads(self.file.read(e.length))

    def close(self) -> None:
        if self.file is not None:
            self.file.close()
