"""See the package's docstring."""

import argparse

from dataset_creation import registry
from dataset_creation.expectations import fetch as fetching, matches
from dataset_creation.schema import Case
from utils.io import iter_jsonl
from utils.paths import DatasetPaths


def cases_of(dataset: str) -> list[Case]:
    return [Case.from_dict(r) for r in iter_jsonl(DatasetPaths(dataset).stage_file("source"))]


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m dataset_creation.expectations", description="Outside records of what was expected.")
    ap.add_argument("what", choices=["fetch", "propose", "review"])
    ap.add_argument("--dataset", choices=registry.DATASETS)
    args = ap.parse_args()
    if args.what == "fetch":
        print(fetching.run({d: cases_of(d) for d in registry.DATASETS}, print))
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
