"""Build the Task-1 / Task-2 versions of the source datasets.

    python experiments/dataset_creation/build_dataset.py --stage source
    python experiments/dataset_creation/build_dataset.py --stage corpus
    python experiments/dataset_creation/build_dataset.py --stage reference --dataset reform --limit 50
    python experiments/dataset_creation/build_dataset.py --status

Stages (in order): source, corpus, reference, causes, relevance, filter, export.
--stage takes one stage, 'all', or a range 'from:to' (either end may be empty).

source and corpus run on all datasets at once (the forecast-news download and the merged corpus
are shared), each as a fixed sequence of numbered steps; --dataset is for the later stages.
data_build/ has one folder per stage, numbered in run order (0_source, 1_corpus, 2_reference, ...).
Every stage writes there, per dataset, data_build/<n>_<stage>/<dataset>/cases.jsonl, a sample to
read by hand (sample.jsonl), and its counts, metrics and config (funnel.json); stage corpus, which
changes no case, writes these once for all datasets at data_build/1_corpus/. A --limit run
writes the same files under data_build/_limit/ and leaves the real output alone.
See experiments/dataset_creation/README.md.
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))  # works without _activate.sh

from dataset_creation import registry, status  # noqa: E402
from dataset_creation.pipeline import console, runner  # noqa: E402
from utils.paths import CONFIG_DIR  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # ── Stage ───────────────────────────────────────────────────────────────
    ap.add_argument("--stage", default="all", help="a stage (source, corpus, reference, causes, relevance, filter, export), 'all', or 'from:to'")
    ap.add_argument("--status", action="store_true", help="print how far every stage and step is, and run nothing")
    ap.add_argument("--config", type=Path, default=CONFIG_DIR / "build_dataset.yaml")
    # ── Data -───────────────────────────────────────────────────────────────
    ap.add_argument("--dataset", choices=[*registry.DATASETS, "all"], help="for the stages after corpus: a source dataset, or 'all' (source and corpus always take all)")
    # ── Shared ──────────────────────────────────────────────────────────────
    ap.add_argument("--limit", type=int, default=None, help="at most N cases per dataset and stage (debugging); written to data_build/_limit/")
    ap.add_argument("--quiet", action="store_true", help="only the step and result lines and the closing table")
    args = ap.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    console.configure(args.quiet)
    stages = runner.resolve_stages(args.stage)
    if args.status:
        status.show(stages, args.config)
        return
    per_dataset = [s for s in stages if s not in registry.SHARED]
    if per_dataset and not args.dataset:
        ap.error(f"--dataset is required for stage {per_dataset[0]} (a dataset, or 'all')")
    if args.dataset and not per_dataset:
        ap.error(f"stage {' and '.join(stages)} always run{'s' if len(stages) == 1 else ''} on all datasets: drop --dataset")
    datasets = registry.DATASETS if args.dataset == "all" else (args.dataset,) if args.dataset else ()
    if runner.run(stages, datasets, args.config, limit=args.limit):
        sys.exit(1)


if __name__ == "__main__":
    main()


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

#   Stage source (all datasets; needs internet: on Snellius, bash scripts/experiments/run_build_dataset_cpu.sh)
#   Steps: 1 download, 2 load, 3 forecast-news, 4 complete, 5 check, 6 write
#   Output, in data_build/0_source/<dataset>/:
#     cases.jsonl        the valid cases, one Case per line
#     removed.jsonl      the removed cases, each with its reason
#     documents.jsonl    the documents of all loaded cases, each once
#     sample.jsonl       50 cases to read by hand
#     funnel.json        counts, removals, metrics, and the config the stage ran with
#   Also: the releases in data_raw/<dataset>/, the forecast-news days in data_raw/corpora/forecast-news/,
#   and what step complete recovered in data_raw/<dataset>/recovered/ (worldreasoner, reform)

#   python experiments/dataset_creation/build_dataset.py --stage source
#   python experiments/dataset_creation/build_dataset.py --stage source --quiet
#   python experiments/dataset_creation/build_dataset.py --stage source --limit 50

#   Stage corpus (all datasets; no internet needed)
#   Steps: 1 select, 2 build, 3 coverage
#   Output, all in data_build/1_corpus/: corpus.jsonl, selected.jsonl, manifest.json, selection/,
#   own_in_forecast_news/, and for every dataset at once coverage.jsonl, funnel.json, sample.jsonl.
#   No cases.jsonl: stage reference reads the cases of stage source

#   python experiments/dataset_creation/build_dataset.py --stage corpus

#   How far everything is, without running anything
#   python experiments/dataset_creation/build_dataset.py --status
