"""The outside records of what people expected (dataset_creation/external/expectations/): fetch them, and match markets to questions.

    python experiments/dataset_creation/market_matches.py fetch                             # what is missing (needs internet)
    python experiments/dataset_creation/market_matches.py propose --dataset openforesight   # look for new matches (needs internet)
    python experiments/dataset_creation/market_matches.py review --dataset openforesight    # the matches, to confirm by hand

The matches are in experiments/configs/market_matches/<dataset>.yaml. ``fetch`` is also step expectations of stage source.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))  # works without _activate.sh

from dataset_creation import registry  # noqa: E402
from dataset_creation.external.expectations import matches  # noqa: E402
from dataset_creation.pipeline.paths import DatasetPaths  # noqa: E402
from dataset_creation.schema import Case  # noqa: E402
from utils.io import iter_jsonl  # noqa: E402


def cases_of(dataset: str) -> list[Case]:
    return [Case.from_dict(r) for r in iter_jsonl(DatasetPaths(dataset).stage_file("source"))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["fetch", "propose", "review"])
    ap.add_argument("--dataset", choices=registry.DATASETS)
    args = ap.parse_args()
    if args.what == "fetch":
        from dataset_creation.stages.source import external   # the pipeline's own step

        print(external.run_expectations({d: cases_of(d) for d in registry.DATASETS}, print)[1])
        return
    if not args.dataset:
        ap.error(f"{args.what} needs --dataset")
    if args.what == "propose":
        searched, added = matches.propose(args.dataset, cases_of(args.dataset), print)
        print(f"{searched} questions searched, {added} matches added to {matches.path(args.dataset)}: confirm them there")
        return
    for r in matches.load(args.dataset).values():
        print(f"[{ {True: 'yes', False: 'no', None: '?'}[r['confirmed']]}] {r['question']}\n      T1 {r['t1']}, answer {r['answer']}\n"
              f"      market: {r['title']} (closed {r['closed']}, won: {r['won']}; options {r['options']})"
              + (f"\n      note: {r['note']}" if r.get("note") else ""))


if __name__ == "__main__":
    main()
