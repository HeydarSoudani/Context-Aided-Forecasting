"""The merged corpus: one JSONL file for every dataset and external corpus, one row per document.

    data_build/corpus/corpus.jsonl     the corpus; whole documents, no chunking, no index
    data_build/corpus/selected.jsonl   per case: the forecast-news documents selected for it
                                       ({case_id, docs: [[doc_id, date, score], ...]})
    data_build/corpus/manifest.json    counts per part, duplicates, and the inputs it was built from

A row of corpus.jsonl:
    id                    "<part>/<local id>" (the ids the cases refer to)
    title, content        content = the whole text
    date                  availability date = max(published, crawled); null when undated
    url
    part                  the dataset, or "forecast_news"
    available_by_design   undated, but the dataset declares it available at forecast time (Dr-CiK)

Parts, in this order: each dataset's documents with text (``source/documents.jsonl``; documents
without text are counted, not written), then the forecast-news selection (``selection.py``).
Duplicates (same normalised URL, else same normalised text of at least 50 words): a forecast-news
article that duplicates an earlier document is dropped, and its selections point to the kept copy;
documents of the datasets that duplicate each other (in one dataset or across two) are all kept, since
the cases refer to each, and counted.

``build`` rewrites all three files from scratch; ``is_current`` says whether the inputs changed since.
Search over the corpus (an index) is built later, by the stages that retrieve.
"""

import hashlib
import logging
import re
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit

from utils.io import iter_jsonl, read_json, write_json, write_jsonl
from utils.paths import MERGED_CORPUS, DatasetPaths

log = logging.getLogger(__name__)

CORPUS_FILE = MERGED_CORPUS / "corpus.jsonl"
SELECTED_FILE = MERGED_CORPUS / "selected.jsonl"
MANIFEST_FILE = MERGED_CORPUS / "manifest.json"
KEYS = ("id", "title", "content", "date", "url", "part", "available_by_design")
_TRACKING = re.compile(r"^(utm_.*|fbclid|gclid|ref|cmpid|ncid|ocid|mc_cid|mc_eid)$", re.I)


def url_key(url: str) -> str | None:
    """Scheme, ``www.``, fragment, trailing slash and tracking parameters do not count."""
    try:
        parts = urlsplit((url or "").strip())
    except ValueError:
        return None
    host = parts.netloc.lower().removeprefix("www.")
    if not host:
        return None
    query = urlencode(sorted((k, v) for k, v in parse_qsl(parts.query) if not _TRACKING.match(k)))
    return f"{host}{parts.path.rstrip('/')}" + (f"?{query}" if query else "")


def text_key(text: str, min_words: int = 50) -> str | None:
    words = re.findall(r"\w+", (text or "").lower())
    return hashlib.sha1(" ".join(words).encode()).hexdigest() if len(words) >= min_words else None


def dataset_rows(dataset: str):
    """The corpus rows of one dataset's documents; documents without text are skipped."""
    from dataset_creation.schema import Doc

    for raw in iter_jsonl(DatasetPaths(dataset).docs_file("source")):
        doc = Doc(**raw)
        yield None if not doc.text.strip() else {
            "id": doc.doc_id, "title": doc.title, "content": doc.text, "date": doc.available,
            "url": doc.url, "part": dataset, "available_by_design": doc.available_by_design}


def _sig(path: Path) -> list:
    st = path.stat()
    return [int(st.st_mtime), st.st_size]


def inputs(external: list[str]) -> dict:
    """The files a build reads, with their modification time and size."""
    from dataset_creation import registry
    from dataset_creation.corpora import selection

    files = []
    for dataset in registry.DATASETS:
        p = DatasetPaths(dataset)
        files += [p.docs_file("source"), p.stage_file("source")]
    if "forecast_news" in external:
        files += sorted(selection.SELECTION_DIR.glob("*.jsonl")) + sorted(selection.SELECTION_DIR.glob("*.stats.json"))
    return {str(f): _sig(f) for f in files if f.is_file()}


def is_current(external: list[str], require_full_selection: bool = True) -> bool:
    """Built from the current inputs (and, if required, from a complete selection)."""
    if not (CORPUS_FILE.is_file() and SELECTED_FILE.is_file() and MANIFEST_FILE.is_file()):
        return False
    m = read_json(MANIFEST_FILE)
    if require_full_selection and not m.get("selection_complete", False):
        return False
    return m.get("external") == list(external) and m.get("inputs") == inputs(external)


def check_selection(config: Path, require_full: bool = True) -> tuple[list[str], bool]:
    """The forecast-news months to read, and whether they are all the months the cases need.

    Raises if one is missing or stale, unless not ``require_full``."""
    from dataset_creation.corpora import selection

    opts = selection.options(config)
    windows = selection.case_windows(config)
    months = selection.months_needed(windows)
    states = {m: selection.month_state(windows, m, opts) for m in months}
    bad = {m: s for m, s in states.items() if s != "done"}
    if bad and require_full:
        raise RuntimeError(
            f"forecast-news selection: {len(bad)} of {len(months)} months are not done for the current cases "
            f"({', '.join(f'{m} {s}' for m, s in sorted(bad.items())[:12])}{' ...' if len(bad) > 12 else ''}). "
            "Run scripts/experiments/run_select_forecast_news.sh (or `python -m dataset_creation.corpora.forecast_news "
            "select --todo`), or set corpus.require_full_selection=false for a pilot.")
    if bad:
        log.warning("forecast-news selection: using only the %d done months of %d (corpus.require_full_selection=false)",
                    len(months) - len(bad), len(months))
    return [m for m in months if states[m] == "done"], not bad


def build(external: list[str], config: Path, require_full_selection: bool = True) -> dict:
    """Write corpus.jsonl, selected.jsonl and manifest.json from scratch; returns the manifest."""
    from dataset_creation import registry
    from dataset_creation.corpora import selection

    months, complete = check_selection(config, require_full_selection) if "forecast_news" in external else ([], True)
    sig = inputs(external)   # before reading, so a file changed meanwhile makes the next run rebuild
    seen: dict[str, tuple[str, str | None]] = {}   # url / text key -> (kept id, its date)
    ids: set[str] = set()
    parts: dict[str, dict] = {}
    selected: dict[str, list] = {}
    dup = {"within_dataset_kept": 0, "cross_dataset_kept": 0, "forecast_news_dropped_url": 0, "forecast_news_dropped_text": 0,
           "forecast_news_dropped_id": 0}

    def part(name: str) -> dict:
        return parts.setdefault(name, {"documents": 0, "dated": 0, "available_by_design": 0, "date_min": None,
                                       "date_max": None, "skipped_no_text": 0})

    def count(name: str, row: dict) -> None:
        s = part(name)
        s["documents"] += 1
        s["available_by_design"] += row["available_by_design"]
        d = row["date"]
        if d:
            s["dated"] += 1
            s["date_min"] = min(s["date_min"] or d, d)
            s["date_max"] = max(s["date_max"] or d, d)

    def keys(row: dict) -> list[tuple[str, str]]:
        return [(kind, k) for kind, k in (("url", url_key(row["url"])), ("text", text_key(row["content"]))) if k]

    from utils.progress import StepBar, say

    def rows():
        say(f"[corpus] building {CORPUS_FILE}: {len(registry.DATASETS)} dataset parts, {len(months)} forecast-news months")
        for dataset in registry.DATASETS:
            for row in dataset_rows(dataset):
                if row is None:
                    part(dataset)["skipped_no_text"] += 1
                    continue
                ks = keys(row)
                earlier = {seen[f"{kind}:{k}"][0].split("/", 1)[0] for kind, k in ks if f"{kind}:{k}" in seen}
                if earlier:
                    dup["within_dataset_kept" if dataset in earlier else "cross_dataset_kept"] += 1
                for kind, k in ks:
                    seen.setdefault(f"{kind}:{k}", (row["id"], row["date"]))
                ids.add(row["id"])
                count(dataset, row)
                yield row
            s = part(dataset)
            say(f"[corpus] {dataset}: {s['documents']:,} documents, {s['skipped_no_text']:,} without text skipped")
        fn = {"selected": 0, "background": 0, "months": len(months)}
        bar = StepBar(len(months), "[corpus] forecast-news months", unit="month", report_every=0.1)
        for month in months:
            for raw in iter_jsonl(selection.month_file(month)):
                row = {k: raw[k] for k in KEYS}
                kept = None
                if row["id"] in ids:
                    kept, why = (row["id"], row["date"]), "id"
                else:
                    for kind, k in keys(row):
                        if f"{kind}:{k}" in seen:
                            kept, why = seen[f"{kind}:{k}"], kind
                            break
                for case_id, _, score in raw.get("selected_by", []):
                    target = kept or (row["id"], row["date"])
                    selected.setdefault(case_id, []).append([target[0], target[1], score])
                if kept:
                    dup[f"forecast_news_dropped_{why}"] += 1
                    continue
                for kind, k in keys(row):
                    seen.setdefault(f"{kind}:{k}", (row["id"], row["date"]))
                ids.add(row["id"])
                count("forecast_news", row)
                fn["background" if raw.get("background") else "selected"] += 1
                yield row
            bar.note = (f"{part('forecast_news')['documents']:,} documents, "
                        f"{sum(v for k, v in dup.items() if k.startswith('forecast_news'))} duplicates dropped")
            bar.update()
        bar.close()
        if months:
            part("forecast_news").update(fn)

    n = write_jsonl(CORPUS_FILE, rows())
    write_jsonl(SELECTED_FILE, ({"case_id": c, "docs": sorted({d[0]: d for d in docs}.values(), key=lambda d: (d[1] or "", d[0]))}
                                for c, docs in sorted(selected.items())))
    manifest = {"documents": n, "parts": parts, "duplicates": dup, "cases_with_selection": len(selected),
                "external": list(external), "selection_months": months, "selection_complete": complete, "inputs": sig}
    write_json(MANIFEST_FILE, manifest)
    log.info("corpus: %d documents -> %s", n, CORPUS_FILE)
    return manifest


def iter_corpus():
    """The rows of corpus.jsonl."""
    return iter_jsonl(CORPUS_FILE)


def selected_for(prefix: str = "") -> dict[str, list]:
    """case_id -> [[doc_id, date, score], ...] for the cases whose id starts with ``prefix``."""
    if not SELECTED_FILE.is_file():
        return {}
    return {r["case_id"]: r["docs"] for r in iter_jsonl(SELECTED_FILE) if r["case_id"].startswith(prefix)}
