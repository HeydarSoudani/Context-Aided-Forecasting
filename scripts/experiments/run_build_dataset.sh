#!/bin/bash
#SBATCH --job-name=run_build_dataset
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=script_logging/%x_%j.out

# The only launcher of build_dataset.py. Run it directly (not through sbatch), from any folder: outside a
# job it submits itself, named after the run; inside a job (interactive node) it runs in place. Set STAGE
# (and DATASET for the stages per dataset) below or in the environment:
#
#   STAGE=questions bash scripts/experiments/run_build_dataset.sh                       # the existing datasets; needs internet
#   STAGE=questions SOURCE=polymarket LIMIT=50 bash scripts/experiments/run_build_dataset.sh   # 50 new questions; needs internet
#   STAGE=corpus STEP=collect bash scripts/experiments/run_build_dataset.sh          # all datasets; after questions, and again after new ones; needs internet
#   STAGE=corpus STEP=index bash scripts/experiments/run_build_dataset.sh            # the search index, after every collect; needs Java 21, no internet. Without STEP: both
#   STAGE=reference bash scripts/experiments/run_build_dataset.sh                                      # rules only; the other cases wait for the LLM
#   STAGE=reference DATASET=worldreasoner BACKEND=vllm bash scripts/experiments/run_build_dataset.sh   # + the LLM for the waiting cases, on a GPU
#   STAGE=reference DATASET=reform BACKEND=api MODEL=openrouter/qwen/qwen3.8-27b bash scripts/experiments/run_build_dataset.sh
#
# Stage corpus brings the news, the texts and the search index of every later stage, and needs internet: GPU nodes have none, and a case without its news is not read.
#
# Partition. Everything that calls no LLM runs on staging: it has internet (stages questions and corpus need it) and it
# is the CPU partition this account can submit to. BACKEND turns on the LLM part of the stages reference,
# causes and relevance: with vllm they run on gpu_h100 with GPUS GPUs and serve the model there
# (from DRA_Uncertainty's vLLM venv, CAF_VLLM_PYTHON), with api they call a hosted model from staging.
# Time, CPUs and memory follow from the stage (override PARTITION, TIME, CPUS, MEM, GPUS the same way):
#   questions 10 h   8 CPUs  32 GB   the releases, and the prices and forecasts that say what was expected
#   corpus   26 h   32 CPUs  84 GB   downloads the news, fetches the text the releases withhold (step texts), then reads news.workers
#                                    days of forecast-news at once. The fetching stops 6 hours before the job's time
#                                    limit (corpus.reserve_minutes, or after corpus.max_hours of the config), so the articles are always
#                                    stored, and indexed without STEP; it is resumable: a run that stopped there is simply run again
#   corpus, STEP=index  2 h   8 CPUs  16 GB   only adds the stored days to the search index
#   LLM      12 h   16 CPUs  90 GB   + GPUS GPUs (default 1 H100) with BACKEND=vllm; with BACKEND=api: no GPU.
#                                    With GPUS=2 or more the server runs one copy per GPU and the calls at
#                                    once grow with them (--llm-workers 0 = auto)
#   reference without BACKEND: 14 h, 32 CPUs, 84 GB (it fetches what stage corpus missed: reference.texts of the config), of a
#                                    dataset that is a market itself (polymarket, forecast_dojo): 2 h, 8 CPUs, 16 GB
#   release, human   2 h    8 CPUs  16 GB
# A run that includes questions and corpus (STAGE=all, questions:corpus) gets the larger of each. With BACKEND=vllm a range
# with questions or corpus beside an LLM stage is not submitted: they would hold the GPU. Run the stages one at a time.
#
# Progress: script_logging/build_<stage>_<jobid>.out (the vLLM server's log: script_logging/vllm_<jobid>.log).
# How far everything is, at any time, from a login node:
#   python experiments/dataset_creation/build_dataset.py --status

SCRIPT=$(realpath "$0")
[[ -f scripts/_activate.sh ]] || cd "$(dirname "$SCRIPT")/../.." || exit 1

STAGE=${STAGE-questions}                   # questions | corpus | reference | causes | relevance | release | human | all | from:to
STEP=${STEP-}                              # stage corpus: collect | index; empty = both
DATASET=${DATASET-}                        # for the stages per dataset: openforesight | reform | worldreasoner | drcik | forecast_dojo | polymarket | all
SOURCE=${SOURCE-}                          # stage questions: empty = existing_datasets; polymarket (needs LIMIT: how many new questions)
LIMIT=${LIMIT-}                            # questions from polymarket: new questions. The stages per dataset: empty = all cases left; else the next N not done yet, added to the stage's files
QUIET=${QUIET-}                            # 1 = only the step and result lines and the closing table
CONFIG=${CONFIG-}                          # empty = experiments/configs/build_dataset.yaml; else another config file
MODEL=${MODEL-}                            # empty = the backend's default model (build_dataset.py); else --llm-model
BACKEND=${BACKEND-}                        # empty = rules only, no LLM (--llm-backend none); vllm | api
WORKERS=${WORKERS-}                        # LLM calls at once: --llm-workers (empty = 0 = auto)
MAX_CAUSES=${MAX_CAUSES-}                  # stage causes: --max-causes (empty = the default of build_dataset.py)
MAX_DEVELOPMENTS=${MAX_DEVELOPMENTS-}      # stage causes: --max-developments (the same)
DAYS_BEFORE=${DAYS_BEFORE-}                # every stage: --days-before (the same); the stages after corpus: not more than stage corpus ran with
DAYS_AFTER=${DAYS_AFTER-}                  # every stage: --days-after (the same)
SEARCH_SPACE_REDUCTION=${SEARCH_SPACE_REDUCTION-}   # corpus and the LLM stages: --search-space-reduction yes | no (the same). Stage corpus builds the index, unless it is no
TOP_K=${TOP_K-}                            # LLM stages: --top-k (the same)
HUMAN_CASES=${HUMAN_CASES-}                # stage human: --human-cases, --human-pairs, --human-articles (the same). The page people answer on
HUMAN_PAIRS=${HUMAN_PAIRS-}                #   (python -m dataset_creation.stages.human) is for your own computer, not for the cluster
HUMAN_ARTICLES=${HUMAN_ARTICLES-}

# ── resources by stage ────────────────────────────────────────────────────────
LLM_STAGE=0
case "$STAGE" in
    questions)                  D_TIME=10:00:00 D_CPUS=8  D_MEM=32G ;;
    corpus)                     D_TIME=26:00:00 D_CPUS=32 D_MEM=84G ;;
    all|questions:*|:*)         D_TIME=36:00:00 D_CPUS=32 D_MEM=84G ;;
    corpus:*)                   D_TIME=36:00:00 D_CPUS=32 D_MEM=84G ;;
    release|human|release:*)    D_TIME=02:00:00 D_CPUS=8  D_MEM=16G ;;
    *)                          D_TIME=12:00:00 D_CPUS=16 D_MEM=90G LLM_STAGE=1 ;;
esac
if [[ "$STAGE" == questions && "$SOURCE" == polymarket ]]; then D_TIME=08:00:00; fi
if [[ -n "$STEP" && "$STAGE" != corpus ]]; then echo "STEP is for STAGE=corpus" >&2; exit 1; fi
if [[ "$STEP" == index ]]; then D_TIME=02:00:00 D_CPUS=8 D_MEM=16G; fi
if [[ "$LLM_STAGE" == 1 && -z "$BACKEND" ]]; then
    if [[ "$DATASET" == polymarket || "$DATASET" == forecast_dojo ]]; then D_TIME=02:00:00 D_CPUS=8 D_MEM=16G; else D_TIME=14:00:00 D_CPUS=32 D_MEM=84G; fi
fi
if [[ -n "$MODEL" && -z "$BACKEND" ]]; then echo "MODEL needs BACKEND (vllm or api): an empty BACKEND calls no LLM" >&2; exit 1; fi
# does the range STAGE (one stage, all, from:to) include causes or relevance? They do not run without an LLM
ORDER=(questions corpus reference causes relevance release human)
FROM=${STAGE%%:*} TO=${STAGE##*:}
if [[ "$STAGE" == all ]]; then FROM="" TO=""; fi
INSIDE=0 NEEDS_LLM=0 HAS_SHARED=0 HAS_LLM=0
for s in "${ORDER[@]}"; do
    if [[ "$s" == "${FROM:-questions}" ]]; then INSIDE=1; fi
    if [[ "$INSIDE" == 1 && ( "$s" == causes || "$s" == relevance ) ]]; then NEEDS_LLM=1; fi
    if [[ "$INSIDE" == 1 && ( "$s" == questions || "$s" == corpus ) ]]; then HAS_SHARED=1; fi
    if [[ "$INSIDE" == 1 && ( "$s" == reference || "$s" == causes || "$s" == relevance ) ]]; then HAS_LLM=1; fi
    if [[ "$s" == "${TO:-human}" ]]; then INSIDE=0; fi
done
if [[ -z "$BACKEND" && "$NEEDS_LLM" == 1 ]]; then
    echo "STAGE=$STAGE needs BACKEND (vllm or api): the stages causes and relevance do not run without an LLM" >&2; exit 1
fi
if [[ -z "${SLURM_JOB_ID:-}" && "$BACKEND" == vllm && "$HAS_SHARED" == 1 && "$HAS_LLM" == 1 ]]; then
    echo "STAGE=$STAGE with BACKEND=vllm would hold a GPU while questions and corpus run: run the stages one at a time (questions, corpus, reference, ...)" >&2; exit 1
fi
if [[ "$LLM_STAGE" == 1 && "$BACKEND" == vllm ]]; then D_PARTITION=gpu_h100 D_GPUS=1; else D_PARTITION=staging D_GPUS=0; fi
PARTITION=${PARTITION-$D_PARTITION}
GPUS=${GPUS-$D_GPUS}
TIME=${TIME-$D_TIME}
CPUS=${CPUS-$D_CPUS}
MEM=${MEM-$D_MEM}

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    mkdir -p script_logging
    exec sbatch --job-name="build_${STAGE//:/-}${STEP:+_$STEP}${DATASET:+_$DATASET}${SOURCE:+_$SOURCE}" --partition="$PARTITION" --time="$TIME" \
        --cpus-per-task="$CPUS" --mem="$MEM" $([[ "$GPUS" -gt 0 ]] && echo "--gpus-per-node=$GPUS") \
        --export="ALL,STAGE=$STAGE,STEP=$STEP,DATASET=$DATASET,SOURCE=$SOURCE,LIMIT=$LIMIT,QUIET=$QUIET,CONFIG=$CONFIG,MODEL=$MODEL,BACKEND=$BACKEND,WORKERS=$WORKERS,MAX_CAUSES=$MAX_CAUSES,MAX_DEVELOPMENTS=$MAX_DEVELOPMENTS,DAYS_BEFORE=$DAYS_BEFORE,DAYS_AFTER=$DAYS_AFTER,SEARCH_SPACE_REDUCTION=$SEARCH_SPACE_REDUCTION,TOP_K=$TOP_K,HUMAN_CASES=$HUMAN_CASES,HUMAN_PAIRS=$HUMAN_PAIRS,HUMAN_ARTICLES=$HUMAN_ARTICLES" "$SCRIPT"
fi
if [[ "${SLURM_JOB_NAME:-}" == run_build_dataset ]]; then
    echo "run it directly (bash $0), not through sbatch" >&2; exit 1
fi

source scripts/_activate.sh
if [[ "${GPUS:-0}" -gt 0 ]] || nvidia-smi -L >/dev/null 2>&1; then
    module load CUDA/12.8.0 2>/dev/null
    # vLLM is not in this project's venv: the server runs with DRA_Uncertainty's (src/generator/vllm_server/process.py)
    export CAF_VLLM_PYTHON="${CAF_VLLM_PYTHON:-/projects/0/prjs0834/heydars/DRA_training/venvs/dra313_vllm034/bin/python}"
    export HF_HOME="${HF_HOME:-/projects/0/prjs0834/heydars/.cache/huggingface}"
    export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-/projects/0/prjs0834/heydars/.cache/vllm}"
    export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/projects/0/prjs0834/heydars/.cache/triton}"
fi
mkdir -p script_logging
echo "== $(date '+%F %T') job ${SLURM_JOB_ID} on $(hostname): stage $STAGE${STEP:+, step $STEP}${DATASET:+, dataset $DATASET}, ${SLURM_CPUS_PER_TASK:-?} CPUs$([[ "${GPUS:-0}" -gt 0 ]] && echo ", $GPUS GPUs")"

python experiments/dataset_creation/build_dataset.py --stage "$STAGE" ${STEP:+--step "$STEP"} \
    ${DATASET:+--dataset "$DATASET"} ${SOURCE:+--source "$SOURCE"} ${LIMIT:+--limit "$LIMIT"} ${QUIET:+--quiet} ${CONFIG:+--config "$CONFIG"} \
    --llm-backend "${BACKEND:-none}" ${MODEL:+--llm-model "$MODEL"} ${WORKERS:+--llm-workers "$WORKERS"} \
    ${MAX_CAUSES:+--max-causes "$MAX_CAUSES"} ${MAX_DEVELOPMENTS:+--max-developments "$MAX_DEVELOPMENTS"} \
    ${DAYS_BEFORE:+--days-before "$DAYS_BEFORE"} ${DAYS_AFTER:+--days-after "$DAYS_AFTER"} \
    ${SEARCH_SPACE_REDUCTION:+--search-space-reduction "$SEARCH_SPACE_REDUCTION"} ${TOP_K:+--top-k "$TOP_K"} \
    ${HUMAN_CASES:+--human-cases "$HUMAN_CASES"} ${HUMAN_PAIRS:+--human-pairs "$HUMAN_PAIRS"} ${HUMAN_ARTICLES:+--human-articles "$HUMAN_ARTICLES"}
