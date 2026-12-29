"""Match prediction markets to the questions of a dataset, by hand; no step of the stage. Needs src/ on the path
(source scripts/_activate.sh, or PYTHONPATH=src) and the cases of stage questions.

    python -m dataset_creation.stages.questions.match_markets fetch                             # what is missing (needs internet)
    python -m dataset_creation.stages.questions.match_markets propose --dataset openforesight   # look for new matches (needs internet)
    python -m dataset_creation.stages.questions.match_markets review --dataset openforesight    # the matches, to confirm by hand
    python -m dataset_creation.stages.questions.match_markets accept --dataset openforesight    # confirmed: null becomes what is suggested

The matches are in src/dataset_creation/annotations/reference/market_matches/<dataset>.yaml. Stage reference takes y_hat from
the confirmed ones. ``fetch`` is step expectations of the stage alone: the prices of new matches, without a run of the whole stage.
"""

import argparse

from dataset_creation import registry
from dataset_creation.external.expectations import matches
from dataset_creation.pipeline.paths import DatasetPaths
from dataset_creation.schema import Case
from dataset_creation.stages.questions import external
from utils.io import iter_jsonl


def cases_of(dataset: str) -> list[Case]:
    return [Case.from_dict(r) for r in iter_jsonl(DatasetPaths(dataset).stage_file("questions"))]


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m dataset_creation.stages.questions.match_markets", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["fetch", "propose", "review", "accept"])
    ap.add_argument("--dataset", choices=registry.DATASETS)
    args = ap.parse_args()
    if args.what == "fetch":
        print(external.run_expectations({d: cases_of(d) for d in registry.SOURCES["existing_datasets"]}, print)[1])
        return
    if not args.dataset:
        ap.error(f"{args.what} needs --dataset")
    if args.what == "propose":
        searched, added = matches.propose(args.dataset, cases_of(args.dataset), print)
        print(f"{searched} questions searched, {added} matches added to {matches.path(args.dataset)}: confirm them there")
        return
    if args.what == "accept":
        yes, no = matches.accept(args.dataset)
        print(f"{yes} matches confirmed, {no} rejected, as suggested, in {matches.path(args.dataset)}")
        return
    for r in matches.load(args.dataset).values():
        print(f"[{ {True: 'yes', False: 'no', None: '?'}[r['confirmed']]}] {r['question']}\n      T1 {r['t1']}, answer {r['answer']}\n"
              f"      market: {r['title']} (closed {r['closed']}, won: {r['won']}; options {r['options']})"
              + (f"\n      suggested: {'yes' if r['suggested'] else 'no'}, {r['why']}" if r.get("suggested") is not None else "")
              + (f"\n      note: {r['note']}" if r.get("note") else ""))


if __name__ == "__main__":
    main()
