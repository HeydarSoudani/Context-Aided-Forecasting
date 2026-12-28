"""Build the Task-1 / Task-2 versions of the source datasets.

    python experiments/dataset_creation/build_dataset.py --stage source
    python experiments/dataset_creation/build_dataset.py --stage corpus
    python experiments/dataset_creation/build_dataset.py --stage reference --dataset worldreasoner --limit 50 --llm-backend none
    python experiments/dataset_creation/build_dataset.py --stage reference --dataset worldreasoner --llm-backend vllm
    python experiments/dataset_creation/build_dataset.py --status

--stage takes one stage, 'all', or a range 'from:to' (either end may be empty). --help lists the stages
in order; the one list of them is dataset_creation/registry.py.

source and corpus run on all datasets at once (the forecast-news download and the merged corpus
are shared), each as a fixed sequence of numbered steps; --dataset is for the later stages.
data_build/ has one folder per stage, numbered in run order (0_source, 1_corpus, 2_reference, ...).
Every stage writes there, per dataset, in data_build/<n>_<stage>/<dataset>/: what it decided per case
(source: the cases, cases.jsonl; a later stage: one row per case, <stage>.jsonl, never the case again), a
sample to read by hand (sample.jsonl; stage reference: one file per case, cases/), and its counts and config (funnel.json); stage corpus,
which changes no case, writes these once for all datasets at data_build/1_corpus/. With --limit N a
stage after corpus takes the next N cases it has not done yet and adds them to its files.
See experiments/dataset_creation/README.md.
"""

import argparse
import logging
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))  # works without _activate.sh

from dataset_creation import registry  # noqa: E402
from dataset_creation.pipeline import runner  # noqa: E402
from utils import console  # noqa: E402
from utils.paths import CONFIG_DIR  # noqa: E402


# The model of --llm-model when it is not given: the same one under each backend's name for it.
DEFAULT_LLM_MODEL = {"api": "openrouter/qwen/qwen3.8-27b", "vllm": "Qwen/Qwen3.8-27B-FP8"}


def main() -> None:
    ap = build_parser()
    args = ap.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    console.configure(args.quiet)
    stages = runner.resolve_stages(args.stage)
    if args.status:
        runner.show_status(stages, args.config)
        return
    per_dataset = [s for s in stages if s not in registry.SHARED]
    if args.dataset != "all" and not per_dataset:
        ap.error(f"stage {' and '.join(stages)} always run{'s' if len(stages) == 1 else ''} on all datasets: drop --dataset")
    datasets = registry.DATASETS if args.dataset == "all" else (args.dataset,)
    if args.limit is not None:
        shared = [s for s in stages if s in registry.SHARED]
        if shared:
            ap.error(f"stage {' and '.join(shared)} always take{'s' if len(shared) == 1 else ''} every case: --limit is for the stages after corpus")
        if args.limit < 0:
            ap.error(f"--limit {args.limit}: must be 0 or more")
    if args.llm_workers < 0:
        ap.error(f"--llm-workers {args.llm_workers}: must be 0 (auto) or more")
    if args.max_causes < 1 or args.max_developments < 0:
        ap.error("--max-causes must be 1 or more, --max-developments 0 or more")
    for flag in ("reference_window_days", "causes_window_days", "relevance_window_days"):
        if getattr(args, flag) < 1:
            ap.error(f"--{flag.replace('_', '-')} must be 1 or more")
    backend = None if args.llm_backend == "none" else args.llm_backend
    # the run's llm.model, llm.backend and llm.workers: the config does not set them
    llm = {"backend": backend, "model": args.llm_model or DEFAULT_LLM_MODEL.get(backend), "workers": args.llm_workers}
    # the values of the stages' own flags: the config does not set them either
    overrides = {"llm": llm,
                 "reference": {"window_days": args.reference_window_days},
                 "causes": {"max_causes": args.max_causes, "max_developments": args.max_developments, "post_days": args.causes_window_days},
                 "relevance": {"window_days": args.relevance_window_days}}
    if runner.run(stages, datasets, args.config, limit=args.limit, overrides=overrides):
        sys.exit(1)


def build_parser() -> argparse.ArgumentParser:
    """The command line: the flags of the run, then those of each stage."""
    stages = "\n".join(f"  {name:<10} {what}" for name, what in registry.STAGE_INFO.items())
    ap = argparse.ArgumentParser(description=__doc__, epilog=f"stages:\n{stages}", formatter_class=argparse.RawDescriptionHelpFormatter)
    # ── Stage ───────────────────────────────────────────────────────────────
    ap.add_argument("--stage", default="all", help=f"{', '.join(registry.STAGES)}, 'all', or a range 'from:to'")
    ap.add_argument("--status", action="store_true", help="show how far every stage is; run nothing")
    ap.add_argument("--config", type=Path, default=CONFIG_DIR / "build_dataset.yaml", help="the config file")
    # ── Shared ──────────────────────────────────────────────────────────────
    ap.add_argument("--llm-backend", default="api", choices=["api", "vllm", "none"], help="api: a hosted model (litellm); vllm: served on this node's GPUs; none: rules only, no LLM")
    ap.add_argument("--llm-model", default=None, help=f"default: {DEFAULT_LLM_MODEL['api']} (api), {DEFAULT_LLM_MODEL['vllm']} (vllm)")
    ap.add_argument("--llm-workers", default=0, type=int, help="LLM calls at once; 0 = auto (vllm: max_num_seqs x copies; api: 16)")
    ap.add_argument("--limit", type=int, default=None, help="for the stages after corpus: the next N cases not done yet, added to the stage's files (default: all that are left; 0: only rewrite the files)")
    ap.add_argument("--quiet", action="store_true", help="no detail lines: steps, their counts and progress bars only")
    # ── Reference ───────────────────────────────────────────────────────────
    ap.add_argument("--dataset", default="all", choices=[*registry.DATASETS, "all"], help="for the stages after corpus (source and corpus take all)")
    ap.add_argument("--reference-window-days", type=int, default=365, help="stage reference: look for expectations in the selected articles of the last so many days before T1")
    # ── Causes ──────────────────────────────────────────────────────────────
    ap.add_argument("--max-causes", type=int, default=3, help="stage causes: at most this many causes per case, and per passage read")
    ap.add_argument("--max-developments", type=int, default=2, help="stage causes: at most this many developments per cause (0: none)")
    ap.add_argument("--causes-window-days", type=int, default=30, help="stage causes: read the selected articles of up to so many days after the outcome was known")
    # ── Relevance ───────────────────────────────────────────────────────────
    ap.add_argument("--relevance-window-days", type=int, default=90, help="stage relevance: judge the documents of the last so many days before T0 (one LLM call per document and target)")
    return ap


if __name__ == "__main__":
    main()


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

#   python experiments/dataset_creation/build_dataset.py --stage source
#   python experiments/dataset_creation/build_dataset.py --stage corpus

#   python experiments/dataset_creation/build_dataset.py --stage reference --dataset worldreasoner --limit 1
#   python experiments/dataset_creation/build_dataset.py --stage reference --dataset openforesight --limit 1
#   python experiments/dataset_creation/build_dataset.py --stage reference --dataset reform --limit 1
#   python experiments/dataset_creation/build_dataset.py --stage reference --dataset drcik --limit 1
#   python experiments/dataset_creation/build_dataset.py --stage reference --dataset all --limit 0 --quiet
