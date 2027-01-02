"""Build the Task-1 / Task-2 versions of the source datasets.

    python experiments/dataset_creation/build_dataset.py --stage questions                                          # the existing datasets
    python experiments/dataset_creation/build_dataset.py --stage questions --source polymarket --limit 50   # 50 new questions
    python experiments/dataset_creation/build_dataset.py --stage corpus --step collect
    python experiments/dataset_creation/build_dataset.py --stage corpus --step index
    python experiments/dataset_creation/build_dataset.py --stage reference --dataset polymarket
    python experiments/dataset_creation/build_dataset.py --stage reference --dataset worldreasoner --limit 10
    python experiments/dataset_creation/build_dataset.py --status

--stage takes one stage, 'all', or a range 'from:to' (either end may be empty). --help lists the stages
in order; the one list of them is dataset_creation/registry.py.

questions retrieves and checks the questions of one source (--source), with the prices and forecasts that say what was expected;
corpus has two steps, run one after the other, or one alone with --step: collect downloads and stores the news of the days around the outcome of
every question, and the missing text of the datasets' own documents; index adds the stored days to the search index (Java 21, no internet).
Run both again after new questions: they add their days. Questions and collect need internet; both stages work on several datasets at
once; --dataset is for the later stages;
reference keeps those whose y_hat and T0 are certain, by rule from these dated records; for a case no rule covers, an LLM looks for y_hat in the news (--llm-backend none: it waits for one);
causes, relevance: why the outcome came about, and which documents from before T0 report it; release says which documents from before its T0 are the corpus of each case.
data_build/ has one folder per stage, numbered in run order (0_questions, 1_corpus, 2_reference, ...).
--days-before and --days-after say which days of a case every stage reads (dataset_creation/windows.py). The stages
after corpus can read fewer days than that stage ran with, never more. Of the usable articles of these days
an LLM judges the best --top-k for a query (BM25), and the case's own documents; --search-space-reduction no: every article, and
stage corpus builds no index.
Every stage writes there, per dataset, in data_build/<n>_<stage>/<dataset>/: what it decided per case
(questions: the cases, cases.jsonl; a later stage: one row per case, never the case again: the kept ones in <stage>.jsonl, from reference on
the others in excluded.jsonl and pending.jsonl), what an LLM said (reference, causes, relevance: judge.jsonl), and its counts and config (funnel.json); what stage corpus
stores for all datasets, the articles (news/) and their search index (search_index/), is at data_build/1_corpus/. With --limit N questions
draws N new questions from Polymarket, and a stage per dataset takes the next N cases it has not done yet and adds them to its files.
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
    if args.step and (len(stages) > 1 or args.step not in registry.STAGE_STEPS.get(stages[0], ())):
        ap.error(f"--step {args.step} is for " + " and ".join(f"--stage {s}" for s, steps in registry.STAGE_STEPS.items() if args.step in steps) + ", on its own")
    if args.step == "index" and args.search_space_reduction == "no":
        ap.error("--search-space-reduction no needs no index: drop --step index")
    drawing = args.source == "polymarket"
    if args.source and "questions" not in stages:
        ap.error("--source is for stage questions")
    if drawing and stages != ["questions"]:   # its --limit counts new questions, that of the later stages cases
        ap.error("--source polymarket runs stage questions alone: run the stages after it on their own")
    if drawing and args.limit is None:
        ap.error("--source polymarket needs --limit: how many new questions")
    if args.limit is not None and not drawing:
        if "questions" in stages or stages == ["corpus"]:   # in a range it is for the stages after corpus
            ap.error(f"stage {'questions' if 'questions' in stages else 'corpus'} always takes every case: --limit is for the stages per dataset, and for --source polymarket")
        if "human" in stages:   # its first sample would be drawn from these few cases, and kept
            ap.error("--limit is not for stage human, nor for a range with it: run the stages before it first. How much people check: --human-cases, --human-pairs and --human-articles")
    if (args.limit or 0) < 0:
        ap.error(f"--limit {args.limit}: must be 0 or more")
    if args.top_k < 1:
        ap.error(f"--top-k {args.top_k}: must be 1 or more")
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
    overrides = {"llm": llm, "search": {"use": args.search_space_reduction == "yes", "top_k": args.top_k}, **days.overrides()}
    overrides["causes"] = {**overrides["causes"], "max_causes": args.max_causes, "max_developments": args.max_developments}
    overrides["human"] = {"cases": args.human_cases, "pairs": args.human_pairs, "articles": args.human_articles}
    if runner.run(stages, datasets, args.config, limit=args.limit, overrides=overrides,
                  source=args.source or "existing_datasets", step=args.step):
        sys.exit(1)


def build_parser() -> argparse.ArgumentParser:
    """The command line: the flags of the run, then those of each stage."""
    stages = "\n".join(f"  {name:<10} {what}" for name, what in registry.STAGE_INFO.items())
    ap = argparse.ArgumentParser(description=__doc__, epilog=f"stages:\n{stages}", formatter_class=argparse.RawDescriptionHelpFormatter)
    # ── Stage ───────────────────────────────────────────────────────────────
    ap.add_argument("--stage", default="all", help="questions, corpus, reference, causes, relevance, release, human (in run order); 'all'; or a range 'from:to', e.g. reference:causes")
    ap.add_argument("--status", action="store_true", help="show how far every stage is; run nothing")
    ap.add_argument("--config", type=Path, default=CONFIG_DIR / "build_dataset.yaml", help="the config file")
    # ── Shared ──────────────────────────────────────────────────────────────
    ap.add_argument("--llm-backend", default="none", choices=["api", "vllm", "none"], help="api: a hosted model (litellm); vllm: served on this node's GPUs; none: no LLM is called (stage reference: rules only; it still prepares what the LLM will read, and those cases wait)")
    ap.add_argument("--llm-model", default=None, help=f"default: {DEFAULT_LLM_MODEL['api']} (api), {DEFAULT_LLM_MODEL['vllm']} (vllm)")
    ap.add_argument("--llm-workers", default=0, type=int, help="LLM calls at once; 0 = auto (vllm: max_num_seqs x copies; api: 16)")
    ap.add_argument("--limit", type=int, default=None, help="stage questions with --source polymarket: N new questions. The stages per dataset, except human: the next N cases not done yet (stage reference with an LLM: those that wait for it first, those with failed calls last), added to the stage's files (default: all that are left; 0: only rewrite the files)")
    ap.add_argument("--quiet", action="store_true", help="no detail lines: steps, their counts and progress bars only")
    ap.add_argument("--days-before", type=int, default=30, help="how long before: T0 is at most so many days before the outcome was known (stage reference), and the corpus of a case is every usable article of so many days before T0 (about 2,500 a day in 2025 and 2026, more before). Stage corpus, which comes before there is a T0, downloads twice as many days before the outcome (default: %(default)s)")
    ap.add_argument("--days-after", type=int, default=30, help="stages corpus and causes: the articles on the outcome, up to so many days after it was known (default: %(default)s)")
    ap.add_argument("--search-space-reduction", default="yes", choices=["yes", "no"], help="the stages reference, causes and relevance. yes: an LLM judges a case's own documents and the best --top-k articles of its days for a query (BM25; stage corpus builds the index, --step index). no: it judges every article of its days, 60,000 and more (default: %(default)s). Dr-CiK has no news: always every document")
    ap.add_argument("--top-k", type=int, default=500, help="with --search-space-reduction yes: so many articles per query: one query per case, in stage relevance one per target. A larger number later also adds LLM calls for the cases done before (default: %(default)s)")
    # ── Questions ───────────────────────────────────────────────────────────
    ap.add_argument("--source", default=None, choices=list(registry.SOURCES), help="stage questions: the existing datasets, whole (default), or Polymarket, --limit N new questions at a time")
    # ── Corpus ──────────────────────────────────────────────────────────────
    ap.add_argument("--step", default=None, choices=[s for steps in registry.STAGE_STEPS.values() for s in steps], help="stage corpus, one of its two steps alone. collect: the news and the texts (internet); index: adds every stored day to the search index (Java 21; --days-before and --days-after have no effect). Default: both")
    # ── Reference and the stages after it ───────────────────────────────────
    ap.add_argument("--dataset", default="all", choices=[*registry.DATASETS, "all"], help="for the stages per dataset (questions and corpus take several; all: those with cases)")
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

#   python experiments/dataset_creation/build_dataset.py --stage questions --source existing_datasets
#   python experiments/dataset_creation/build_dataset.py --stage questions --source polymarket --limit 100   # then the stages corpus and reference again

#   python experiments/dataset_creation/build_dataset.py --stage corpus --step collect   # news and texts of all cases; internet
#   python experiments/dataset_creation/build_dataset.py --stage corpus --step index     # their search index; Java 21

#   python experiments/dataset_creation/build_dataset.py --stage reference --dataset polymarket    --llm-backend none   # rules decide every case
#   python experiments/dataset_creation/build_dataset.py --stage reference --dataset forecast_dojo --llm-backend none   # rules decide every case
#   python experiments/dataset_creation/build_dataset.py --stage reference --dataset reform        --llm-backend none   # rules, the others wait for the LLM
#   python experiments/dataset_creation/build_dataset.py --stage reference --dataset worldreasoner --llm-backend none   # rules, the others wait for the LLM
#   python experiments/dataset_creation/build_dataset.py --stage reference --dataset all           --llm-backend none
#   ----
#   python experiments/dataset_creation/build_dataset.py --stage reference --dataset drcik         --llm-backend api --limit 1  # every case waits for the LLM
#   python experiments/dataset_creation/build_dataset.py --stage reference --dataset openforesight --llm-backend api --limit 1  # every case waits for the LLM
#   python experiments/dataset_creation/build_dataset.py --stage reference --dataset reform        --llm-backend api --limit 1 
#   python experiments/dataset_creation/build_dataset.py --stage reference --dataset worldreasoner --llm-backend api --limit 1 


#   python experiments/dataset_creation/build_dataset.py --stage human --human-pairs 40 --human-articles 10   # draws the sample; larger numbers add to it
#   python experiments/dataset_creation/build_dataset.py --stage human                                         # keeps the sample, writes the report
#   python -m dataset_creation.stages.human                                                      # the page people answer on
