"""Build the Task-1 / Task-2 version of one source dataset.

    python experiments/dataset_creation/build_dataset.py --dataset openforesight --stage source
    python experiments/dataset_creation/build_dataset.py --dataset openforesight --stage source:prepare
    python experiments/dataset_creation/build_dataset.py --dataset openforesight --stage all --limit 20

Stages (in order): source, prepare, reference, corpus, causes, relevance, leakage, export.
--stage takes one stage, 'all', or a range 'from:to' (either end may be empty).
Each stage reads data_raw/<dataset>/build/<previous>.jsonl and writes <stage>.jsonl;
counts go to build/funnel.json. See experiments/dataset_creation/README.md.
"""

import argparse
import logging
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))  # works without _activate.sh

from dataset_creation import registry  # noqa: E402
from dataset_creation.pipeline import runner  # noqa: E402
from utils.paths import CONFIG_DIR  # noqa: E402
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
    ap.add_argument("--dataset", required=True, choices=registry.DATASETS)
    ap.add_argument("--stage", default="all", help="a stage, 'all', or 'from:to'")
    ap.add_argument("--config", type=Path, default=CONFIG_DIR / "build_dataset.yaml")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config value, e.g. --set corpus.buffer_days=3 (repeatable)")
    ap.add_argument("--limit", type=int, default=None, help="at most N cases per stage (debugging)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    cfg = load_config(args.config, args.dataset, parse_overrides(args.overrides))
    runner.run(args.dataset, runner.resolve_stages(args.stage), cfg, limit=args.limit)


if __name__ == "__main__":
    main()
