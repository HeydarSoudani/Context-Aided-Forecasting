#!/bin/bash
#SBATCH --job-name=run_build_dataset
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=script_logging/%x_%j.out

# The only launcher of build_dataset.py. Run it directly (not through sbatch), from any folder: outside a
# job it submits itself, named after the run; inside a job (interactive node) it runs in place. Set STAGE
# (and DATASET for the stages after corpus) below or in the environment:
#
#   STAGE=source bash scripts/experiments/run_build_dataset.sh                       # all datasets; needs internet
#   STAGE=corpus bash scripts/experiments/run_build_dataset.sh                       # all datasets
#   STAGE=reference DATASET=reform bash scripts/experiments/run_build_dataset.sh      # LLM on a GPU (vLLM)
#   STAGE=reference DATASET=all LIMIT=20 bash scripts/experiments/run_build_dataset.sh
#   STAGE=reference DATASET=reform BACKEND=api MODEL=openrouter/<vendor>/<model> bash scripts/experiments/run_build_dataset.sh
#
# Partition. The stages without an LLM (source, corpus, export) run on staging: it has internet (stage
# source needs it) and it is the CPU partition this account can submit to. The LLM stages (reference,
# causes, relevance, filter) run on gpu_h100 with GPUS GPUs and serve the model there with vLLM (from
# DRA_Uncertainty's vLLM venv, CAF_VLLM_PYTHON); with BACKEND=api they call a hosted model from staging.
# Time, CPUs and memory follow from the stage (override PARTITION, TIME, CPUS, MEM, GPUS the same way):
#   source   26 h   16 CPUs  32 GB   downloads, and fetches what the releases withhold. The fetching stops
#                                    30 minutes before the job's time limit (or after source.max_hours of
#                                    the config), so the stage's files are always written; it is
#                                    resumable: a run that stopped there is simply run again
#   corpus    4 h   32 CPUs  84 GB   corpus.workers months of forecast-news in memory at once
#   LLM      12 h   16 CPUs  90 GB   + GPUS GPUs (default 1 H100) with vLLM; with BACKEND=api: no GPU, staging
#   export    2 h    8 CPUs  16 GB
# A run that includes source and corpus (STAGE=all, source:corpus) gets the larger of each.
#
# Progress: script_logging/build_<stage>_<jobid>.out (the vLLM server's log: script_logging/vllm_<jobid>.log).
# How far everything is, at any time, from a login node:
#   python experiments/dataset_creation/build_dataset.py --status

SCRIPT=$(realpath "$0")
[[ -f scripts/_activate.sh ]] || cd "$(dirname "$SCRIPT")/../.." || exit 1

STAGE=${STAGE-source}                      # source | corpus | reference | causes | relevance | filter | export | all | from:to
DATASET=${DATASET-}                        # for the stages after corpus: openforesight | reform | worldreasoner | drcik | all
LIMIT=${LIMIT-}                            # empty = all cases; else at most N per dataset and stage, written to data_build/_limit/
QUIET=${QUIET-}                            # 1 = only the step and result lines and the closing table
CONFIG=${CONFIG-}                          # empty = experiments/configs/build_dataset.yaml; else another config file
MODEL=${MODEL-}                            # empty = llm.model of the config; else --model
BACKEND=${BACKEND-}                        # empty = from the model (config); vllm | api: --backend
WORKERS=${WORKERS-}                        # LLM calls at once: --workers

# ── resources by stage ────────────────────────────────────────────────────────
LLM_STAGE=0
case "$STAGE" in
    source)                     D_TIME=26:00:00 D_CPUS=16 D_MEM=32G ;;
    corpus)                     D_TIME=04:00:00 D_CPUS=32 D_MEM=84G ;;
    all|source:*|:*)            D_TIME=30:00:00 D_CPUS=32 D_MEM=84G ;;
    corpus:*)                   D_TIME=16:00:00 D_CPUS=32 D_MEM=84G ;;
    export)                     D_TIME=02:00:00 D_CPUS=8  D_MEM=16G ;;
    *)                          D_TIME=12:00:00 D_CPUS=16 D_MEM=90G LLM_STAGE=1 ;;
esac
if [[ "$LLM_STAGE" == 1 && "$BACKEND" != api ]]; then D_PARTITION=gpu_h100 D_GPUS=1; else D_PARTITION=staging D_GPUS=0; fi
PARTITION=${PARTITION-$D_PARTITION}
GPUS=${GPUS-$D_GPUS}
TIME=${TIME-$D_TIME}
CPUS=${CPUS-$D_CPUS}
MEM=${MEM-$D_MEM}

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    mkdir -p script_logging
    exec sbatch --job-name="build_${STAGE//:/-}${DATASET:+_$DATASET}" --partition="$PARTITION" --time="$TIME" \
        --cpus-per-task="$CPUS" --mem="$MEM" $([[ "$GPUS" -gt 0 ]] && echo "--gpus-per-node=$GPUS") \
        --export="ALL,STAGE=$STAGE,DATASET=$DATASET,LIMIT=$LIMIT,QUIET=$QUIET,CONFIG=$CONFIG,MODEL=$MODEL,BACKEND=$BACKEND,WORKERS=$WORKERS" "$SCRIPT"
fi
if [[ "${SLURM_JOB_NAME:-}" == run_build_dataset ]]; then
    echo "run it directly (bash $0), not through sbatch" >&2; exit 1
fi

source scripts/_activate.sh
if [[ "${GPUS:-0}" -gt 0 ]] || nvidia-smi -L >/dev/null 2>&1; then
    module load CUDA/12.8.0 2>/dev/null
    # vLLM is not in this project's venv: the server runs with DRA_Uncertainty's (src/llm/server.py)
    export CAF_VLLM_PYTHON="${CAF_VLLM_PYTHON:-/projects/0/prjs0834/heydars/DRA_training/venvs/dra313_vllm034/bin/python}"
    export HF_HOME="${HF_HOME:-/projects/0/prjs0834/heydars/.cache/huggingface}"
    export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-/projects/0/prjs0834/heydars/.cache/vllm}"
    export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/projects/0/prjs0834/heydars/.cache/triton}"
fi
mkdir -p script_logging
echo "== $(date '+%F %T') job ${SLURM_JOB_ID} on $(hostname): stage $STAGE${DATASET:+, dataset $DATASET}, ${SLURM_CPUS_PER_TASK:-?} CPUs$([[ "${GPUS:-0}" -gt 0 ]] && echo ", $GPUS GPUs")"

python experiments/dataset_creation/build_dataset.py --stage "$STAGE" \
    ${DATASET:+--dataset "$DATASET"} ${LIMIT:+--limit "$LIMIT"} ${QUIET:+--quiet} ${CONFIG:+--config "$CONFIG"} \
    ${MODEL:+--model "$MODEL"} ${BACKEND:+--backend "$BACKEND"} ${WORKERS:+--workers "$WORKERS"}
