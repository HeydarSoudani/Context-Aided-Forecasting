"""The right publication date of the articles the release dates wrongly, from a list checked by hand
(experiments/configs/article_dates_worldreasoner.yaml). An article dated too early would count as known
before T0 while it tells what came after."""

import yaml

from dataset_creation.schema import Case, Doc
from utils.paths import CONFIG_DIR

FILE = CONFIG_DIR / "article_dates_worldreasoner.yaml"


def correct(cases: list[Case], docs: list[Doc]) -> None:
    """Put the right dates in, once: a document that no longer has the release's date is left as it is.
    An event moves with its article when the release gave it that article's wrong date and no other
    article supports it."""
    rows = {r["article"]: r for r in yaml.safe_load(FILE.read_text(encoding="utf-8")) or []}
    for doc in docs:
        r = rows.get(doc.doc_id)
        if r and doc.published == r["released"]:
            doc.published = r["published"]
            doc.meta["published_in_release"] = r["released"]
    for case in cases:
        for e in (case.intermediate or {}).get("events") or []:
            r = rows.get(e["doc_ids"][0]) if len(e.get("doc_ids") or []) == 1 else None
            if r and e["occurred"] == r["released"]:
                e["occurred"] = r["published"]
                e["occurred_in_release"] = r["released"]
