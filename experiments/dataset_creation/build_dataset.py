"""Build the Task-1 / Task-2 versions of the source datasets.

    python experiments/dataset_creation/build_dataset.py --stage questions                                          # the existing datasets
    python experiments/dataset_creation/build_dataset.py --stage questions --source polymarket --limit 50   # 50 new questions
    python experiments/dataset_creation/build_dataset.py --stage articles
    python experiments/dataset_creation/build_dataset.py --stage reference --dataset worldreasoner --limit 50 --llm-backend none
    python experiments/dataset_creation/build_dataset.py --stage reference --dataset worldreasoner --llm-backend vllm
    python experiments/dataset_creation/build_dataset.py --status

--stage takes one stage, 'all', or a range 'from:to' (either end may be empty). --help lists the stages
in order; the one list of them is dataset_creation/registry.py.

questions retrieves and filters the questions of one source (--source); articles takes the cases of every source
that questions has run for: run it again after questions. Both work on several datasets at once (the forecast-news download
and the merged pool are shared), each as a fixed sequence of numbered steps; --dataset is for the later stages.
data_build/ has one folder per stage, numbered in run order (0_questions, 1_articles, 2_reference, ...).
--days-before and --days-after say which days of a case every stage reads (dataset_creation/windows.py). The stages
after articles can read fewer than the pool was built with, never more. The corpus of a case is made last, by stage
corpus: the documents stage relevance judged.
Every stage writes there, per dataset, in data_build/<n>_<stage>/<dataset>/: what it decided per case
(questions: the cases, cases.jsonl; a later stage: one row per case, <stage>.jsonl, never the case again), a
sample to read by hand (sample.jsonl; stage reference: one file per case, cases/), and its counts and config (funnel.json); stage articles,
which changes no case, writes these once for all datasets at data_build/1_articles/. With --limit N questions
draws N new questions from Polymarket, and a stage after articles takes the next N cases it has not done yet and adds them to its files.
See experiments/dataset_creation/README.md.
"""

import argparse
import logging
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))  # works without _activate.sh

from dataset_creation import registry, windows  # noqa: E402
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
    try:
        stages = runner.resolve_stages(args.stage)
    except ValueError as e:
        ap.error(f"--stage: {e}")
    if min(args.days_before, args.days_after) < 1:
        ap.error("--days-before and --days-after must be 1 or more")
    days = windows.Days(args.days_before, args.days_after)
    if args.status:
        runner.show_status(stages, args.config, days.overrides())
        return
    per_dataset = [s for s in stages if s not in registry.SHARED]
    if args.dataset != "all" and not per_dataset:
        ap.error(f"stage {' and '.join(stages)} always run{'s' if len(stages) == 1 else ''} on several datasets: drop --dataset")
    datasets = None if args.dataset == "all" else (args.dataset,)
    drawing = args.source == "polymarket"
    if args.source and "questions" not in stages:
        ap.error("--source is for stage questions")
    if drawing and stages != ["questions"]:   # its --limit counts new questions, that of the later stages cases
        ap.error("--source polymarket runs stage questions alone: run the stages after it on their own")
    if drawing and args.limit is None:
        ap.error("--source polymarket needs --limit: how many new questions")
    if args.limit is not None and not drawing:
        shared = [s for s in stages if s in registry.SHARED]
        if shared:
            ap.error(f"stage {' and '.join(shared)} always take{'s' if len(shared) == 1 else ''} every case: --limit is for the stages after articles, and for --source polymarket")
        if "human" in stages:   # its first sample would be drawn from these few cases, and kept
            ap.error("--limit is not for stage human, nor for a range with it: run the stages before it first. How much people check: --human-cases, --human-pairs and --human-articles")
    if (args.limit or 0) < 0:
        ap.error(f"--limit {args.limit}: must be 0 or more")
    if args.llm_workers < 0:
        ap.error(f"--llm-workers {args.llm_workers}: must be 0 (auto) or more")
    if args.max_causes < 1 or args.max_developments < 0:
        ap.error("--max-causes must be 1 or more, --max-developments 0 or more")
    if min(args.human_cases or 0, args.human_pairs or 0, args.human_articles or 0) < 0:
        ap.error("--human-cases, --human-pairs and --human-articles must be 0 or more")
    backend = None if args.llm_backend == "none" else args.llm_backend
    # the run's llm.model, llm.backend and llm.workers: the config does not set them
    llm = {"backend": backend, "model": args.llm_model or DEFAULT_LLM_MODEL.get(backend), "workers": args.llm_workers}
    # the values of the other flags: the config does not set them either
    overrides = {"llm": llm, **days.overrides()}
    overrides["causes"] |= {"max_causes": args.max_causes, "max_developments": args.max_developments}
    overrides["human"] = {"cases": args.human_cases, "pairs": args.human_pairs, "articles": args.human_articles}
    if runner.run(stages, datasets, args.config, limit=args.limit, overrides=overrides,
                  source=args.source or "existing_datasets"):
        sys.exit(1)


def build_parser() -> argparse.ArgumentParser:
    """The command line: the flags of the run, then those of each stage."""
    stages = "\n".join(f"  {name:<10} {what}" for name, what in registry.STAGE_INFO.items())
    ap = argparse.ArgumentParser(description=__doc__, epilog=f"stages:\n{stages}", formatter_class=argparse.RawDescriptionHelpFormatter)
    # ── Stage ───────────────────────────────────────────────────────────────
    ap.add_argument("--stage", default="all", help="questions, articles, reference, causes, relevance, corpus, human (in run order); 'all'; or a range 'from:to', e.g. reference:relevance")
    ap.add_argument("--status", action="store_true", help="show how far every stage is; run nothing")
    ap.add_argument("--config", type=Path, default=CONFIG_DIR / "build_dataset.yaml", help="the config file")
    # ── Shared ──────────────────────────────────────────────────────────────
    ap.add_argument("--llm-backend", default="api", choices=["api", "vllm", "none"], help="api: a hosted model (litellm); vllm: served on this node's GPUs; none: rules only, no LLM")
    ap.add_argument("--llm-model", default=None, help=f"default: {DEFAULT_LLM_MODEL['api']} (api), {DEFAULT_LLM_MODEL['vllm']} (vllm)")
    ap.add_argument("--llm-workers", default=0, type=int, help="LLM calls at once; 0 = auto (vllm: max_num_seqs x copies; api: 16)")
    ap.add_argument("--limit", type=int, default=None, help="stage questions with --source polymarket: N new questions. The stages after articles, except human: the next N cases not done yet, added to the stage's files (default: all that are left; 0: only rewrite the files)")
    ap.add_argument("--quiet", action="store_true", help="no detail lines: steps, their counts and progress bars only")
    ap.add_argument("--days-before", type=int, default=windows.BEFORE, help="read the documents of so many days before: T1 (stage reference, which takes no T0 before that) or T0 (stage relevance: one LLM call per document and target; what it judges is the corpus of the case). Stages questions and articles take twice as many before T1")
    ap.add_argument("--days-after", type=int, default=windows.AFTER, help="stage causes: read the selected articles of up to so many days after the outcome was known")
    # ── Questions ───────────────────────────────────────────────────────────
    ap.add_argument("--source", default=None, choices=list(registry.SOURCES), help="stage questions: the existing datasets, whole (default), or Polymarket, --limit N new questions at a time")
    # ── Reference ───────────────────────────────────────────────────────────
    ap.add_argument("--dataset", default="all", choices=[*registry.DATASETS, "all"], help="for the stages after articles (questions and articles take several; all: those with cases)")
    # ── Causes ──────────────────────────────────────────────────────────────
    ap.add_argument("--max-causes", type=int, default=3, help="stage causes: at most this many causes per case, and per passage read")
    ap.add_argument("--max-developments", type=int, default=2, help="stage causes: at most this many developments per cause (0: none)")
    # ── Human ───────────────────────────────────────────────────────────────
    ap.add_argument("--human-cases", type=int, default=None, help="stage human: people check so many cases per dataset (first run: all with a cause). For the three: a larger number later adds to the sample; without one the sample stays as it is")
    ap.add_argument("--human-pairs", type=int, default=None, help="stage human: ... so many pairs of a target and a document from before T0 per dataset, as many of each grade (first run: 40)")
    ap.add_argument("--human-articles", type=int, default=None, help="stage human: ... so many documents from after the outcome per dataset, as many of each grade (first run: 10)")
    return ap


if __name__ == "__main__":
    main()


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

#   python experiments/dataset_creation/build_dataset.py --stage questions
#   python experiments/dataset_creation/build_dataset.py --stage questions --source polymarket --limit 50   # then stage articles again
#   python experiments/dataset_creation/build_dataset.py --stage articles --days-before 120 --days-after 30

#   python experiments/dataset_creation/build_dataset.py --stage reference --dataset worldreasoner --limit 1
#   python experiments/dataset_creation/build_dataset.py --stage reference --dataset openforesight --limit 1
#   python experiments/dataset_creation/build_dataset.py --stage reference --dataset reform --limit 1
#   python experiments/dataset_creation/build_dataset.py --stage reference --dataset drcik --limit 1
#   python experiments/dataset_creation/build_dataset.py --stage reference --dataset all --limit 0 --quiet

#   python experiments/dataset_creation/build_dataset.py --stage human --human-pairs 40 --human-articles 10   # draws the sample; larger numbers add to it
#   python experiments/dataset_creation/build_dataset.py --stage human                                         # keeps the sample, writes the report
#   python -m dataset_creation.stages.human                                                      # the page people answer on
