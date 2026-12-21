"""Stage corpus, step 2, build: the merged corpus, one JSONL file for every dataset and external corpus, one row per document.

    data_build/1_corpus/corpus.jsonl     the corpus; whole documents, no chunking, no index
    data_build/1_corpus/selected.jsonl   per case: the forecast-news documents selected for it
                                         {case_id, docs: [[doc_id, date, score(, forecast-news id)], ...],
                                          top: [[doc_id, date, score, title], ...]}
                                         (the forecast-news id when the article was a duplicate and
                                         doc_id is the copy kept; top: the TOP best by score)
    data_build/1_corpus/manifest.json    counts per part, duplicates, overlap of the selections,
                                         the inputs it was built from, and the corpus's ``version``

A row of corpus.jsonl:
    id                    "<part>/<local id>" (the ids the cases refer to)
    title, content        content = the whole text
    date                  availability date = max(published, crawled), a publication date after the crawl
                          date ignored (schema.Doc.available); null when undated
    url
    part                  the dataset, or "forecast_news"
    available_by_design   undated, but the dataset declares it available at forecast time (Dr-CiK)

Parts, in this order: each dataset's documents with text (``0_source/<dataset>/documents.jsonl``; documents
without text are counted, not written), then the forecast-news selection (``select.py``).
Duplicates (same normalised URL, else same normalised text of at least 50 words): a forecast-news
article that duplicates an earlier document is dropped, and its selections point to the kept copy;
documents of the datasets that duplicate each other (in one dataset or across two) are all kept, since
the cases refer to each, and counted.

``build`` rewrites all three files from scratch; ``is_current`` says whether the inputs changed since.
Search over the corpus (an index) is built later, by the stages that retrieve.

Version and freeze. ``version`` is a hash of every row's id, date, url, title and content. The stages
after corpus record the version they worked on in their funnel (``pipeline/funnel.py``). Once one
has, the corpus is frozen: a build refuses to replace it, even when an input changed, unless
``corpus.rebuild`` is set (and then those stages are stale and have to run again).
"""

import hashlib
import heapq
from datetime import datetime, timezone
from pathlib import Path

from dataset_creation import registry
from dataset_creation.corpora.keys import text_key, url_key
from dataset_creation.pipeline import console
from dataset_creation.schema import Doc
from dataset_creation.stages.corpus import select as selection
from utils.io import file_signature, iter_jsonl, read_json, write_json, write_jsonl
from utils.paths import BUILD_ROOT, CORPUS_MANIFEST, MERGED_CORPUS, STAGES, DatasetPaths, stage_root

CORPUS_FILE = MERGED_CORPUS / "corpus.jsonl"
SELECTED_FILE = MERGED_CORPUS / "selected.jsonl"
MANIFEST_FILE = CORPUS_MANIFEST
KEYS = ("id", "title", "content", "date", "url", "part", "available_by_design")
TOP = 10   # best selected documents per case listed with their title (selected.jsonl "top")


def dataset_rows(dataset: str):
    """The corpus rows of one dataset's documents; documents without text are skipped."""
    for raw in iter_jsonl(DatasetPaths(dataset).docs_file("source")):
        doc = Doc(**raw)
        yield None if not doc.text.strip() else {
            "id": doc.doc_id, "title": doc.title, "content": doc.text, "date": doc.available,
            "url": doc.url, "part": dataset, "available_by_design": doc.available_by_design}


def inputs(external: list[str]) -> dict:
    """The files a build reads, with their modification time and size."""
    files = []
    for dataset in registry.DATASETS:
        p = DatasetPaths(dataset)
        files += [p.docs_file("source"), p.stage_file("source")]
    if "forecast_news" in external:
        files += sorted(selection.SELECTION_DIR.glob("*.jsonl")) + sorted(selection.SELECTION_DIR.glob("*.stats.json"))
    return {str(f): file_signature(f) for f in files if f.is_file()}


def is_current(external: list[str], require_full_selection: bool = True) -> bool:
    """Built from the current inputs (and, if required, from a complete selection)."""
    if not (CORPUS_FILE.is_file() and SELECTED_FILE.is_file() and MANIFEST_FILE.is_file()):
        return False
    m = read_json(MANIFEST_FILE)
    if require_full_selection and not m.get("selection_complete", False):
        return False
    return m.get("external") == list(external) and m.get("inputs") == inputs(external)


def users() -> dict[str, dict[str, str]]:
    """The stages after corpus that worked on the corpus: stage -> dataset -> the version they recorded
    (full runs only; a --limit run does not freeze the corpus)."""
    out: dict[str, dict[str, str]] = {}
    for stage in STAGES[STAGES.index("corpus") + 1:]:
        for f in sorted(stage_root(stage, BUILD_ROOT).glob("*/funnel.json")):
            v = read_json(f).get("corpus_version")
            if v:
                out.setdefault(stage, {})[f.parent.name] = v
    return out


def check_not_frozen() -> None:
    """Raises when a later stage has worked on the corpus (unless the config says rebuild)."""
    used = users()
    if used:
        who = "; ".join(f"{stage} ({', '.join(sorted(ds))})" for stage, ds in used.items())
        raise RuntimeError(
            f"the corpus (version {read_json(MANIFEST_FILE).get('version') if MANIFEST_FILE.is_file() else '?'}) "
            f"is frozen: stages after corpus have worked on it: {who}. Its inputs changed, but it is not rebuilt. "
            "Set corpus.rebuild: true to rebuild it; those stages then have to run again.")


def check_selection(config: Path, require_full: bool = True) -> tuple[list[str], bool]:
    """The forecast-news months to read, and whether they are all the months the cases need.

    Raises if one is missing or stale, unless not ``require_full``."""
    opts = selection.options(config)
    windows = selection.case_windows(config)
    months = selection.months_needed(windows)
    states = {m: selection.month_state(windows, m, opts) for m in months}
    bad = {m: s for m, s in states.items() if s != "done"}
    if bad and require_full:
        raise RuntimeError(
            f"forecast-news selection: {len(bad)} of {len(months)} months are not done for the current cases "
            f"({', '.join(f'{m} {s}' for m, s in sorted(bad.items())[:12])}{' ...' if len(bad) > 12 else ''}). "
            "Step select of this stage selects them; or set corpus.require_full_selection=false for a pilot.")
    if bad:
        console.say(f"    WARNING: using only the {len(months) - len(bad)} done months of {len(months)} "
                    "(corpus.require_full_selection=false)")
    return [m for m in months if states[m] == "done"], not bad


def build(external: list[str], config: Path, require_full_selection: bool = True) -> dict:
    """Write corpus.jsonl, selected.jsonl and manifest.json from scratch; returns the manifest."""
    months, complete = check_selection(config, require_full_selection) if "forecast_news" in external else ([], True)
    sig = inputs(external)   # before reading, so a file changed meanwhile makes the next run rebuild
    digest = hashlib.sha1()
    top: dict[str, list] = {}   # case_id -> heap of its TOP best (score, doc_id, date, title)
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

    def hashed(row: dict) -> dict:
        digest.update("\x1f".join(str(row[k] or "") for k in ("id", "date", "url", "title", "content")).encode())
        digest.update(b"\x1e")
        return row

    def rows():
        console.detail(f"{len(registry.DATASETS)} dataset parts, {len(months)} forecast-news months -> {CORPUS_FILE}")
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
                yield hashed(row)
            s = part(dataset)
            console.detail(f"{dataset}: {s['documents']:,} documents, {s['skipped_no_text']:,} without text skipped")
        fn = {"selected": 0, "background": 0, "months": len(months)}
        bar = console.step_bar(len(months), "forecast-news months", unit="month")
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
                    selected.setdefault(case_id, []).append(
                        [target[0], target[1], score] + ([row["id"]] if target[0] != row["id"] else []))
                    best = top.setdefault(case_id, [])
                    item = (score, target[0], target[1], row["title"])
                    if len(best) < TOP:
                        heapq.heappush(best, item)
                    elif item > best[0]:
                        heapq.heapreplace(best, item)
                if kept:
                    dup[f"forecast_news_dropped_{why}"] += 1
                    continue
                for kind, k in keys(row):
                    seen.setdefault(f"{kind}:{k}", (row["id"], row["date"]))
                ids.add(row["id"])
                count("forecast_news", row)
                fn["background" if raw.get("background") else "selected"] += 1
                yield hashed(row)
            bar.note = (f"{part('forecast_news')['documents']:,} documents, "
                        f"{sum(v for k, v in dup.items() if k.startswith('forecast_news'))} duplicates dropped")
            bar.update()
        bar.close()
        if months:
            part("forecast_news").update(fn)

    n = write_jsonl(CORPUS_FILE, rows())
    per_case = {c: sorted({d[0]: d for d in docs}.values(), key=lambda d: (d[1] or "", d[0])) for c, docs in selected.items()}
    write_jsonl(SELECTED_FILE, ({"case_id": c, "docs": docs,
                                 "top": [[i, d, s, t] for s, i, d, t in sorted(top.get(c, []), reverse=True)]}
                                for c, docs in sorted(per_case.items())))
    pairs = sum(len(d) for d in per_case.values())
    distinct = len({d[0] for docs in per_case.values() for d in docs})
    manifest = {"version": digest.hexdigest()[:12], "built": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "documents": n, "parts": parts, "duplicates": dup, "cases_with_selection": len(selected),
                # how much the cases share their selections: (case, document) pairs over distinct documents
                "selection_overlap": {"case_document_pairs": pairs, "distinct_documents": distinct,
                                      "cases_per_document": round(pairs / distinct, 2) if distinct else None},
                "external": list(external), "selection_months": months, "selection_complete": complete, "inputs": sig}
    write_json(MANIFEST_FILE, manifest)
    return manifest


def selected_for(prefix: str = "") -> dict[str, dict]:
    """case_id -> its row of selected.jsonl ({docs, top}) for the cases whose id starts with ``prefix``."""
    if not SELECTED_FILE.is_file():
        return {}
    return {r["case_id"]: r for r in iter_jsonl(SELECTED_FILE) if r["case_id"].startswith(prefix)}
