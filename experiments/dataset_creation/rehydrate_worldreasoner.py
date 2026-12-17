"""Fetch the article text the WorldReasoner release does not ship, and keep what its hashes verify.

    python experiments/dataset_creation/rehydrate_worldreasoner.py --role supporting
    python experiments/dataset_creation/rehydrate_worldreasoner.py --role all --workers 4
    python experiments/dataset_creation/rehydrate_worldreasoner.py --role supporting --retry
    python experiments/dataset_creation/rehydrate_worldreasoner.py --markets
    python experiments/dataset_creation/rehydrate_worldreasoner.py --report

Reads the articles of the cases in data_build/worldreasoner/source/ (run stage source first)
and writes data_raw/worldreasoner/rehydrated/{articles,log}.jsonl. Resumable: an article
already tried is skipped; --retry tries the unrecovered ones again. Afterwards, rerun stage
source so the recovered texts enter documents.jsonl.
--markets fetches instead the wording of the 88 Polymarket questions (markets.jsonl), which
the release withholds; rerun stage source afterwards to bring those cases back.
See src/dataset_creation/datasets/worldreasoner/rehydrate.py.
"""

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))  # works without _activate.sh

from dataset_creation.datasets.worldreasoner import rehydrate  # noqa: E402
from utils.io import iter_jsonl  # noqa: E402
from utils.paths import DatasetPaths  # noqa: E402


def article_ids(role: str) -> list[str]:
    paths, ids = DatasetPaths("worldreasoner"), []
    cases = list(iter_jsonl(paths.stage_file("source")))
    cases += [row["case"] for row in iter_jsonl(paths.stage_dir("source") / "removed.jsonl")]  # still corpus material
    for case in cases:
        ids += [r["doc_id"].split("/", 1)[1] for r in case["docs"] if role == "all" or r["role"] == role]
    return list(dict.fromkeys(ids))


def polymarket_question_ids() -> list[str]:
    paths = DatasetPaths("worldreasoner")
    cases = list(iter_jsonl(paths.stage_file("source")))
    cases += [row["case"] for row in iter_jsonl(paths.stage_dir("source") / "removed.jsonl")]
    return [c["meta"]["qid"] for c in cases if c["meta"].get("origin") == "polymarket"]


def report(ids: list[str]) -> dict:
    done = rehydrate.last_verdicts()
    mine = [done[a] for a in ids if a in done]
    cov = sorted(e["char_coverage_pct"] for e in mine if e["verdict"] in rehydrate.RECOVERED)
    return {"articles": len(ids), "tried": len(mine), "verdicts": dict(Counter(e["verdict"] for e in mine).most_common()),
            "recovered": len(cov), "median_coverage_pct_of_recovered": cov[len(cov) // 2] if cov else None,
            "recovered_with_full_coverage": sum(c >= 99.9 for c in cov)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--role", default="supporting", choices=["supporting", "unlabelled", "all"], help="which documents of the cases to rehydrate")
    ap.add_argument("--limit", type=int, default=None, help="at most N articles (debugging)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--interval", type=float, default=0.7, help="seconds between two requests to the Wayback Machine")
    ap.add_argument("--max-captures", type=int, default=4, help="Wayback captures tried per article")
    ap.add_argument("--no-live", action="store_true", help="do not try the live page")
    ap.add_argument("--retry", action="store_true", help="try again the articles not recovered so far")
    ap.add_argument("--markets", action="store_true", help="fetch the wording of the Polymarket questions instead of articles")
    ap.add_argument("--report", action="store_true", help="print the state of the rehydration and exit")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    if args.markets:
        qids = polymarket_question_ids()[:args.limit]
        print(json.dumps({"polymarket_questions": len(qids), **rehydrate.fetch_markets(qids)}, indent=2))
        return
    ids = article_ids(args.role)[:args.limit]
    if not args.report:
        rehydrate.run(ids, workers=args.workers, interval=args.interval, retry=args.retry,
                      max_captures=args.max_captures, live=not args.no_live)
    print(json.dumps(report(ids), indent=2))


if __name__ == "__main__":
    main()
