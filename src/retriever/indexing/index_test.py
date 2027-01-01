"""Checks a finished BM25 index: is an article found by its own title? No LLM.

    python src/retriever/indexing/index_test.py                                  # the index of data_build/, and the articles it was made of
    python src/retriever/indexing/index_test.py --index <folder> --articles <folder>

It takes random articles of random days, searches for the title of each on its day, and looks at which rank the article is. It should be the first
or close to it, because its title is part of its indexed text. One with the same title counts too: many articles are
published several times. It first compares the number of documents in the index with what its manifest says.

This says that indexing and searching work, not that a search finds what is relevant to a question.
Articles: the files *.jsonl below the folder, one per day, named after it, with an id, a title and a date per row (*.lookup.jsonl are left out).
"""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from retriever import create_retriever  # noqa: E402
from retriever.indexing import bm25_index  # noqa: E402
from utils.io import iter_jsonl  # noqa: E402
from utils.paths import BUILD_ROOT  # noqa: E402

KS = (1, 3, 10, 100)
PASS_K, PASS = 10, 0.95   # so many of the articles must be among the first PASS_K
MIN_WORDS = 4             # a shorter title ("Morning briefing") says too little


def same(title: str) -> str:
    return " ".join(title.lower().split())


def day_files(folder: Path) -> dict[str, Path]:
    return {p.stem: p for p in sorted(folder.rglob("*.jsonl")) if not p.name.endswith(".lookup.jsonl")}


def rank_of(article: dict, hits: list[tuple[str, float]], titles: dict[str, str]) -> int | None:
    """The rank of the article, or of one with its title; None when neither is among the hits."""
    wanted = same(article["title"])
    return next((n for n, (i, _) in enumerate(hits, 1) if i == article["id"] or titles.get(i) == wanted), None)


def check(index: Path, files: dict[str, Path], n_days: int, per_day: int, seed: int = 0) -> list[tuple[dict, int | None]]:
    """(article, its rank) of the articles drawn."""
    rng, retriever, out = random.Random(seed), create_retriever("bm25", index), []
    try:
        for day in sorted(rng.sample(sorted(files), min(n_days, len(files)))):
            rows = [{k: row[k] for k in ("id", "title", "date")} for row in iter_jsonl(files[day]) if row["title"]]
            titles = {row["id"]: same(row["title"]) for row in rows}
            usable = [row for row in rows if len(row["title"].split()) >= MIN_WORDS]
            for article in rng.sample(usable, min(per_day, len(usable))):
                out.append((article, rank_of(article, retriever.search(article["title"], [article["date"]], max(KS)), titles)))
    finally:
        retriever.cleanup()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", type=Path, default=BUILD_ROOT / "1_corpus/search_index", help="the folder of the index (default: %(default)s)")
    ap.add_argument("--articles", type=Path, default=BUILD_ROOT / "1_corpus/news", help="the folder of the articles (default: %(default)s)")
    ap.add_argument("--days", type=int, default=40, help="so many days (default: %(default)s)")
    ap.add_argument("--per-day", type=int, default=5, help="so many articles of each (default: %(default)s)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    m = bm25_index.manifest(args.index)
    if not m["days"]:
        sys.exit(f"no index in {args.index}")
    size, files = bm25_index.size(args.index), day_files(args.articles)
    indexed = {d: p for d, p in files.items() if d in m["days"]}
    print(f"index: {size:,} documents, {m['documents']:,} by its manifest; {len(indexed):,} of the {len(files):,} days of the articles are in it")
    found = check(args.index, indexed, args.days, args.per_day, args.seed)
    if not found:
        sys.exit(f"no article to look for in {args.articles}")
    at = {k: sum(r is not None and r <= k for _, r in found) / len(found) for k in KS}
    print(f"{len(found)} articles searched by their title on their day: " + ", ".join(f"{share:.1%} in the first {k}" for k, share in at.items()))
    for article, rank in found:
        if rank is None or rank > PASS_K:
            print(f"  {'not found' if rank is None else f'rank {rank}'}: {article['date']} {article['title']!r} [{article['id']}]")
    ok = size == m["documents"] and at[PASS_K] >= PASS
    print("PASS" if ok else f"FAIL: {PASS:.0%} must be in the first {PASS_K}, and the two numbers of documents the same")
    sys.exit(not ok)


if __name__ == "__main__":
    main()
