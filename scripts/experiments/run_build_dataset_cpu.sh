#!/bin/bash
#SBATCH --job-name=run_build_dataset
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=script_logging/%x_%j.out

# The only launcher of build_dataset.py (CPU; every LLM call goes to OpenRouter). Run it directly (not
# through sbatch), from any folder: outside a job it submits itself, named after the run; inside a job
# (interactive node) it runs in place. Set STAGE (and DATASET for the stages after corpus) below or in
# the environment:
#
#   STAGE=source bash scripts/experiments/run_build_dataset_cpu.sh                    # all datasets; needs internet
#   STAGE=corpus bash scripts/experiments/run_build_dataset_cpu.sh                    # all datasets
#   STAGE=reference DATASET=reform bash scripts/experiments/run_build_dataset_cpu.sh
#
# Everything runs on the staging partition: it has internet (stage source needs it) and it is the CPU
# partition this account can submit to. Time, CPUs and memory follow from the stage (override PARTITION,
# TIME, CPUS or MEM the same way):
#   source   26 h   16 CPUs  32 GB   downloads, and fetches what the releases withhold. The fetching stops
#                                    30 minutes before the job's time limit (or after source.max_hours of
#                                    the config), so the stage's files are always written; it is
#                                    resumable: a run that stopped there is simply run again
#   corpus    4 h   32 CPUs  84 GB   corpus.workers months of forecast-news in memory at once
#   later    12 h   16 CPUs  32 GB
# A run that includes source and corpus (STAGE=all, source:corpus) gets the larger of each.
#
# Progress: script_logging/build_<stage>_<jobid>.out. How far everything is, at any time, from a login node:
#   python experiments/dataset_creation/build_dataset.py --status

SCRIPT=$(realpath "$0")
[[ -f scripts/_activate.sh ]] || cd "$(dirname "$SCRIPT")/../.." || exit 1

STAGE=${STAGE-source}                      # source | corpus | reference | causes | relevance | filter | export | all | from:to
DATASET=${DATASET-}                        # for the stages after corpus: openforesight | reform | worldreasoner | drcik | all
LIMIT=${LIMIT-}                            # empty = all cases; else at most N per dataset and stage, written to data_build/_limit/
QUIET=${QUIET-}                            # 1 = only the step and result lines and the closing table
CONFIG=${CONFIG-}                          # empty = experiments/configs/build_dataset.yaml; else another config file

# ── resources by stage ────────────────────────────────────────────────────────
case "$STAGE" in
    source)                     D_TIME=26:00:00 D_CPUS=16 D_MEM=32G ;;
    corpus)                     D_TIME=04:00:00 D_CPUS=32 D_MEM=84G ;;
    all|source:*|:*)            D_TIME=30:00:00 D_CPUS=32 D_MEM=84G ;;
    corpus:*)                   D_TIME=16:00:00 D_CPUS=32 D_MEM=84G ;;
    *)                          D_TIME=12:00:00 D_CPUS=16 D_MEM=32G ;;
esac
PARTITION=${PARTITION-staging}
TIME=${TIME-$D_TIME}
CPUS=${CPUS-$D_CPUS}
MEM=${MEM-$D_MEM}

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    mkdir -p script_logging
    exec sbatch --job-name="build_${STAGE//:/-}${DATASET:+_$DATASET}" --partition="$PARTITION" --time="$TIME" \
        --cpus-per-task="$CPUS" --mem="$MEM" \
        --export="ALL,STAGE=$STAGE,DATASET=$DATASET,LIMIT=$LIMIT,QUIET=$QUIET,CONFIG=$CONFIG" "$SCRIPT"
fi
if [[ "${SLURM_JOB_NAME:-}" == run_build_dataset ]]; then
    echo "run it directly (bash $0), not through sbatch" >&2; exit 1
fi

source scripts/_activate.sh
mkdir -p script_logging
echo "== $(date '+%F %T') job ${SLURM_JOB_ID} on $(hostname): stage $STAGE${DATASET:+, dataset $DATASET}, ${SLURM_CPUS_PER_TASK:-?} CPUs"

python experiments/dataset_creation/build_dataset.py --stage "$STAGE" \
    ${DATASET:+--dataset "$DATASET"} ${LIMIT:+--limit "$LIMIT"} ${QUIET:+--quiet} ${CONFIG:+--config "$CONFIG"}
