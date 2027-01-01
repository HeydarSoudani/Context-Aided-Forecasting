"""The corpus of a case, whole, from its row of release.jsonl. The row names the days and what of them is left out; the articles are read from
the store (shared/pool/store.py), where each is saved once for all cases, and the case's own documents from documents.jsonl of the stage:

    own = own_documents(paths)                         # DatasetPaths of the dataset
    for row in iter_jsonl(paths.stage_file("release")):
        for document in corpus(row, own): ...          # as an article is stored: id, title, content, date, url, ...
"""

from collections.abc import Iterator

from dataset_creation.pipeline.paths import DatasetPaths
from dataset_creation.shared.pool import store
from dataset_creation.windows import days_between
from utils.io import iter_jsonl


def own_documents(paths: DatasetPaths) -> dict[str, dict]:
    """doc_id -> the dataset's own document, of all corpora of the dataset."""
    return {d["id"]: d for d in iter_jsonl(paths.docs_file("release"))}


def corpus(row: dict, own: dict[str, dict]) -> Iterator[dict]:
    """Every document of the case's corpus: its own, then the articles by day. None of a case without a corpus (``judge_failed``). Raises when
    the store has another number of articles for its days than when the stage ran."""
    if "info" not in row:
        return
    left_out, counts = set(row.get("left_out", ())), {day: store.n_articles(day) for day in (days_between(*row["days"]) if "days" in row else ())}
    n = sum(counts.values()) - len(left_out)
    if n != row["info"]["articles"]:
        raise RuntimeError(f"{row['case_id']}: {n:,} articles in the store, {row['info']['articles']:,} when stage release ran: run it again")
    yield from (own[i] for i in row.get("own", ()))
    for day in (d for d, k in counts.items() if k):
        yield from (article for article in iter_jsonl(store.text_file(day)) if article["id"] not in left_out)
