"""Build the Task-1 / Task-2 versions of the source datasets.

    python experiments/dataset_creation/build_dataset.py --stage source
    python experiments/dataset_creation/build_dataset.py --stage corpus
    python experiments/dataset_creation/build_dataset.py --stage reference --dataset worldreasoner --limit 50
    python experiments/dataset_creation/build_dataset.py --stage reference --dataset worldreasoner --backend vllm
    python experiments/dataset_creation/build_dataset.py --status

--stage takes one stage, 'all', or a range 'from:to' (either end may be empty). --help lists the stages
in order; the one list of them is dataset_creation/registry.py.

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

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))  # works without _activate.sh

from dataset_creation import registry  # noqa: E402
from dataset_creation.pipeline import runner, status  # noqa: E402
from utils import console  # noqa: E402
from utils.paths import CONFIG_DIR  # noqa: E402


LLM_FLAGS = ("model", "backend", "workers")   # the reference flags that override llm.<key>


def _config_llm(argv: list[str]) -> dict:
    """defaults.llm of the --config given (or the default one): the defaults of the LLM flags."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, default=CONFIG_DIR / "build_dataset.yaml")
    path = pre.parse_known_args(argv)[0].config
    try:
        with open(path, encoding="utf-8") as f:
            return ((yaml.safe_load(f) or {}).get("defaults") or {}).get("llm") or {}
    except OSError:
        return {}   # a missing --config is reported by the run itself


def main() -> None:
    llm_cfg = _config_llm(sys.argv[1:])
    stages = "\n".join(f"  {name:<10} {what}" for name, what in registry.STAGE_INFO.items())
    ap = argparse.ArgumentParser(description=__doc__, epilog=f"stages:\n{stages}", formatter_class=argparse.RawDescriptionHelpFormatter)
    # ── Stage ───────────────────────────────────────────────────────────────
    ap.add_argument("--stage", default="all", help=f"a stage ({', '.join(registry.STAGES)}), 'all', or 'from:to'")
    ap.add_argument("--status", action="store_true", help="print how far every stage and step is, and run nothing")
    ap.add_argument("--config", type=Path, default=CONFIG_DIR / "build_dataset.yaml")
    # ── Reference ───────────────────────────────────────────────────────────
    ap.add_argument("--dataset", default="all", choices=[*registry.DATASETS, "all"], help="for the stages after corpus: a source dataset, or 'all' (source and corpus always take all); each has its own setup in the config (default: %(default)s)")
    ap.add_argument("--model", default=llm_cfg.get("model"), help="the LLM (overrides llm.model): vllm -> a Hugging Face id, e.g. Qwen/Qwen3.8-27B-FP8; api -> litellm's name, e.g. openrouter/<vendor>/<model>, anthropic/<model> ; needs --backend (default: %(default)s)")
    ap.add_argument("--backend", default="api", choices=["api", "vllm"], help="turns on the LLM part of a stage (reference: the judge, on the cases the rules leave open). vllm: serve the model on this node's GPUs (or at llm.api_base); api: a hosted model through litellm (overrides llm.backend; default: %(default)s, None = rules only, no LLM)")
    # ── Shared ──────────────────────────────────────────────────────────────
    ap.add_argument("--workers", default=llm_cfg.get("workers"), type=int, help="LLM calls at once (overrides llm.workers; default: %(default)s)")
    ap.add_argument("--limit", type=int, default=None, help="the first N cases per dataset and stage, the same ones for the rules and the judge (debugging); written to data_build/_limit/")
    ap.add_argument("--quiet", action="store_true", help="only the step and result lines and the closing table")
    args = ap.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    console.configure(args.quiet)
    stages = runner.resolve_stages(args.stage)
    if args.status:
        status.show(stages, args.config)
        return
    per_dataset = [s for s in stages if s not in registry.SHARED]
    if args.dataset != "all" and not per_dataset:
        ap.error(f"stage {' and '.join(stages)} always run{'s' if len(stages) == 1 else ''} on all datasets: drop --dataset")
    datasets = registry.DATASETS if args.dataset == "all" else (args.dataset,)
    # only the flags given (a value other than the config's), so that datasets.<name>.llm still applies
    llm = {k: getattr(args, k) for k in LLM_FLAGS if getattr(args, k) != llm_cfg.get(k)}
    if "model" in llm and not args.backend:
        ap.error("--model needs --backend (api or vllm): without it no LLM is called")
    if runner.run(stages, datasets, args.config, limit=args.limit, overrides={"llm": llm} if llm else None):
        sys.exit(1)


if __name__ == "__main__":
    main()


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

#   python experiments/dataset_creation/build_dataset.py --stage source
#   python experiments/dataset_creation/build_dataset.py --stage corpus
#   python experiments/dataset_creation/build_dataset.py --stage reference --dataset worldreasoner --limit 20
#   python experiments/dataset_creation/build_dataset.py --stage reference --dataset worldreasoner --limit 120 --backend vllm
#   python experiments/dataset_creation/build_dataset.py --stage reference --dataset reform --model openrouter/<vendor>/<model> --backend api --workers 16
