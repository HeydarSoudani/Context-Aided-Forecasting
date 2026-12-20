"""Build the Task-1 / Task-2 version of a source dataset.

    python experiments/dataset_creation/build_dataset.py --dataset openforesight --stage source
    python experiments/dataset_creation/build_dataset.py --dataset openforesight --stage reference --limit 50
    python experiments/dataset_creation/build_dataset.py --dataset all --stage corpus

Stages (in order): source, corpus, reference, causes, relevance, filter, export.
--stage takes one stage, 'all', or a range 'from:to' (either end may be empty).
Each stage reads data_build/<dataset>/<previous>/cases.jsonl and writes <stage>/cases.jsonl,
a sample to <stage>/sample.jsonl, and its counts and metrics to data_build/<dataset>/funnel.json.
See experiments/dataset_creation/README.md.
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))  # works without _activate.sh

from dataset_creation import registry  # noqa: E402
from dataset_creation.pipeline import runner  # noqa: E402
from utils.paths import CONFIG_DIR  # noqa: E402
from utils.yaml_config import load_config  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # ── Stage ───────────────────────────────────────────────────────────────
    ap.add_argument("--stage", default="all", help="a stage (source, corpus, reference, causes, relevance, filter, export), 'all', or 'from:to'")
    ap.add_argument("--config", type=Path, default=CONFIG_DIR / "build_dataset.yaml")
    # ── Data -───────────────────────────────────────────────────────────────
    ap.add_argument("--dataset", required=True, choices=[*registry.DATASETS, "all"], help="a source dataset, or 'all' for each of them in turn")
    # ── Shared ──────────────────────────────────────────────────────────────
    ap.add_argument("--limit", type=int, default=None, help="at most N cases per stage (debugging)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    datasets = registry.DATASETS if args.dataset == "all" else (args.dataset,)
    stages = runner.resolve_stages(args.stage)
    for dataset in datasets:
        runner.run(dataset, stages, load_config(args.config, dataset), limit=args.limit, config=args.config)


if __name__ == "__main__":
    main()


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

#   Stage source
#   Output, in data_build/<dataset>/:
#     source/cases.jsonl        the valid cases, one Case per line
#     source/removed.jsonl      the removed cases, each with its reason
#     source/documents.jsonl    the documents of all loaded cases, each once
#     source/sample.jsonl       50 cases to read by hand
#     funnel.json               the "source" entry: counts, removals, metrics, config
#   Also: the release downloaded into data_raw/<dataset>/; for worldreasoner the fetched
#   article text in data_raw/worldreasoner/rehydrated/ (articles.jsonl, log.jsonl, markets.jsonl)

#   python experiments/dataset_creation/build_dataset.py --stage source --dataset all --quiet
#   python experiments/dataset_creation/build_dataset.py --stage source --dataset openforesight --limit 50

