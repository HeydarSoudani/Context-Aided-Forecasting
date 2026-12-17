"""Build the Task-1 / Task-2 version of a source dataset.

    python experiments/dataset_creation/build_dataset.py --dataset openforesight --stage source
    python experiments/dataset_creation/build_dataset.py --dataset openforesight --stage reference --limit 50
    python experiments/dataset_creation/build_dataset.py --dataset all --stage corpus
    python experiments/dataset_creation/build_dataset.py --dataset openforesight --report

Stages (in order): source, corpus, reference, causes, relevance, filter, export.
--stage takes one stage, 'all', or a range 'from:to' (either end may be empty).
Each stage reads data_build/<dataset>/<previous>/cases.jsonl and writes <stage>/cases.jsonl,
a sample to <stage>/sample.jsonl, and its counts and metrics to data_build/<dataset>/funnel.json.
--report prints the funnel and runs nothing. See experiments/dataset_creation/README.md.
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))  # works without _activate.sh

from dataset_creation import registry  # noqa: E402
from dataset_creation.pipeline import runner  # noqa: E402
from dataset_creation.pipeline.funnel import format_report  # noqa: E402
from utils.paths import CONFIG_DIR, DatasetPaths  # noqa: E402
from utils.yaml_config import load_config  # noqa: E402


def parse_overrides(pairs: list[str]) -> dict:
    """``a.b=1`` -> {"a": {"b": 1}}; values are parsed as YAML."""
    out: dict = {}
    for pair in pairs:
        if "=" not in pair:
            raise SystemExit(f"--set {pair!r}: expected key=value")
        key, value = pair.split("=", 1)
        node = out
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(value)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=[*registry.DATASETS, "all"], help="a source dataset, or 'all' for each of them in turn")
    ap.add_argument("--stage", default="all", help="a stage (source, corpus, reference, causes, relevance, filter, export), 'all', or 'from:to'")
    ap.add_argument("--config", type=Path, default=CONFIG_DIR / "build_dataset.yaml")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE", help="override a config value, e.g. --set relevance.buffer_days=3 (repeatable)")
    ap.add_argument("--limit", type=int, default=None, help="at most N cases per stage (debugging)")
    ap.add_argument("--report", action="store_true", help="print the funnel of the dataset and exit")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    datasets = registry.DATASETS if args.dataset == "all" else (args.dataset,)
    if args.report:
        print("\n\n".join(format_report(DatasetPaths(d)) for d in datasets))
        return
    stages = runner.resolve_stages(args.stage)
    overrides = parse_overrides(args.overrides)
    for dataset in datasets:
        runner.run(dataset, stages, load_config(args.config, dataset, overrides), limit=args.limit,
                   config=args.config)


if __name__ == "__main__":
    main()
