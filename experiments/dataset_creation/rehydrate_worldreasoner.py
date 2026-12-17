"""Fetch the article text the WorldReasoner release does not ship, and keep what its hashes verify.

    python experiments/dataset_creation/rehydrate_worldreasoner.py --role all --forecast-news
    python experiments/dataset_creation/rehydrate_worldreasoner.py --role supporting
    python experiments/dataset_creation/rehydrate_worldreasoner.py --role supporting --retry --passes 3
    python experiments/dataset_creation/rehydrate_worldreasoner.py --role unlabelled --sample 200   # pilot
    python experiments/dataset_creation/rehydrate_worldreasoner.py --markets
    python experiments/dataset_creation/rehydrate_worldreasoner.py --role all --report

Reads the articles of the cases in data_build/worldreasoner/source/ (run stage source first)
and writes data_raw/worldreasoner/rehydrated/{articles,log}.jsonl. Resumable, and attempts add
up: an attempt starts from the spans already verified and only adds.
  --forecast-news   look the articles up in our forecast-news download (no network)
  (default)         first pass: the articles never tried on the web (Wayback, then the live page)
  --retry           retry passes over the failed and the partly recovered (< --partial-below %)
                    articles, with the extended search; --passes N repeats until a pass gains nothing
Afterwards, rerun stage source so the recovered texts enter documents.jsonl.
--markets fetches instead the wording of the 88 Polymarket questions (markets.jsonl), which
the release withholds; rerun stage source afterwards to bring those cases back.
See src/dataset_creation/datasets/worldreasoner/rehydrate.py.
"""

import argparse
import json
import logging
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))  # works without _activate.sh

from dataset_creation.datasets.worldreasoner import rehydrate  # noqa: E402
from utils.io import iter_jsonl  # noqa: E402
from utils.paths import DatasetPaths  # noqa: E402
from utils.progress import say  # noqa: E402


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
            "recovered": len(cov), "recovered_pct": round(100 * len(cov) / len(ids), 1) if ids else None,
            "median_coverage_pct_of_recovered": cov[len(cov) // 2] if cov else None,
            "recovered_coverage": {"100": sum(c >= 99.9 for c in cov), "90-100": sum(90 <= c < 99.9 for c in cov),
                                   "50-90": sum(50 <= c < 90 for c in cov), "<50": sum(c < 50 for c in cov)},
            "last_source": dict(Counter(e.get("source", "web") for e in mine))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--role", default="supporting", choices=["supporting", "unlabelled", "all"], help="which documents of the cases to rehydrate")
    ap.add_argument("--limit", type=int, default=None, help="at most N articles, in case order (debugging)")
    ap.add_argument("--sample", type=int, default=None, help="N random articles of the role (seed 0; pilot)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--interval", type=float, default=0.7, help="seconds between two requests to the Wayback Machine, across workers")
    ap.add_argument("--max-captures", type=int, default=None, help="Wayback captures tried per article (default 4; 12 on a retry)")
    ap.add_argument("--no-live", action="store_true", help="do not try the live page")
    ap.add_argument("--forecast-news", action="store_true", help="look the articles up in the forecast-news download instead (no network)")
    ap.add_argument("--retry", action="store_true", help="retry the failed and partly recovered articles, with the extended search")
    ap.add_argument("--passes", type=int, default=1, help="with --retry: up to N passes, stopping when one gains nothing")
    ap.add_argument("--partial-below", type=float, default=90.0, help="with --retry: also redo articles recovered under this %% of the text")
    ap.add_argument("--max-attempts", type=int, default=4, help="with --retry: web attempts per article at most")
    ap.add_argument("--markets", action="store_true", help="fetch the wording of the Polymarket questions instead of articles")
    ap.add_argument("--report", action="store_true", help="print the state of the rehydration and exit")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    if args.markets:
        qids = polymarket_question_ids()[:args.limit]
        print(json.dumps({"polymarket_questions": len(qids), **rehydrate.fetch_markets(qids)}, indent=2))
        return
    ids = article_ids(args.role)
    if args.sample is not None:
        ids = random.Random(0).sample(ids, min(args.sample, len(ids)))
    ids = ids[:args.limit]
    if args.report:
        print(json.dumps(report(ids), indent=2))
        return
    if args.forecast_news:
        print(json.dumps({"forecast_news": rehydrate.from_forecast_news(ids)}))
    else:
        captures = args.max_captures or (12 if args.retry else 4)
        for n in range(1, (args.passes if args.retry else 1) + 1):
            result = rehydrate.run(ids, workers=args.workers, interval=args.interval, retry=args.retry,
                                   max_captures=captures, live=not args.no_live, partial_below=args.partial_below,
                                   max_attempts=args.max_attempts,
                                   label=f"rehydrate {args.role}/{f'retry {n}' if args.retry else 'first pass'}")
            print(json.dumps({"pass": n, **result}))
            if not result["todo"] or (args.retry and not result["improved"]):
                break
    r = report(ids)
    say(f"[rehydrate {args.role}] now: {r['recovered']}/{r['articles']} articles recovered ({r['recovered_pct']}%), "
        f"coverage {r['recovered_coverage']}")
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
