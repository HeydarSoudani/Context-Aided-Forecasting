#!/bin/bash
#SBATCH --job-name=run_build_dataset
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=rome
#SBATCH --cpus-per-task=16
#SBATCH --mem=32GB
#SBATCH --time=12:00:00
#SBATCH --output=script_logging/%x_%j.out

# build_dataset on CPU (every LLM call goes to OpenRouter). Run it directly (not through sbatch), from any
# folder: outside a job it submits itself, named after the run; inside a job (interactive node) it runs in place.
#
# Stage source downloads the releases and, for worldreasoner, fetches the text the release withholds
# (resumable; config datasets.worldreasoner.source.complete, max_hours 24). That needs internet and
# time: DATASET=worldreasoner STAGE=source PARTITION=staging TIME=26:00:00. Its progress is in
# script_logging/build_worldreasoner_source_<jobid>.out; the overall state at any time, from a login node:
#   python -m dataset_creation.datasets.worldreasoner.rehydrate --report
# For reform, stage source recovers the text of the documents named by URL only (config
# datasets.reform.source.complete, max_hours 4): DATASET=reform STAGE=source PARTITION=staging TIME=05:00:00;
# state: python -m dataset_creation.datasets.reform.recover --report

SCRIPT=$(realpath "$0")
[[ -f scripts/_activate.sh ]] || cd "$(dirname "$SCRIPT")/../.." || exit 1

DATASET=${DATASET-openforesight}             # openforesight | reform | worldreasoner | drcik | all
STAGE=${STAGE-all}                         # source | corpus | reference | causes | relevance | filter | export | all | from:to
LIMIT=${LIMIT-}                            # empty = all cases; else at most N per stage
CONFIG=${CONFIG-}                           # empty = experiments/configs/build_dataset.yaml; else another config file
PARTITION=${PARTITION-rome}                    # rome; staging for anything that downloads or fetches (stage source)
TIME=${TIME-12:00:00}                     # the job's time limit

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    mkdir -p script_logging
    exec sbatch --job-name="build_${DATASET}_${STAGE//:/-}" --partition="$PARTITION" --time="$TIME" \
        --export="ALL,DATASET=$DATASET,STAGE=$STAGE,LIMIT=$LIMIT,CONFIG=$CONFIG" "$SCRIPT" "$@"
fi
if [[ "${SLURM_JOB_NAME:-}" == run_build_dataset ]]; then
    echo "run it directly (bash $0), not through sbatch" >&2; exit 1
fi

source scripts/_activate.sh
mkdir -p script_logging

python experiments/dataset_creation/build_dataset.py \
    --dataset "$DATASET" --stage "$STAGE" ${LIMIT:+--limit "$LIMIT"} ${CONFIG:+--config "$CONFIG"}
