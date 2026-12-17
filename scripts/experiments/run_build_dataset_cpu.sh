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

SCRIPT=$(realpath "$0")
[[ -f scripts/_activate.sh ]] || cd "$(dirname "$SCRIPT")/../.." || exit 1

DATASET=openforesight             # openforesight | reform | worldreasoner | drcik | all
STAGE=all                         # source | corpus | reference | causes | relevance | filter | export | all | from:to
LIMIT=                            # empty = all cases; else at most N per stage
SETS=()                           # config overrides, e.g. (relevance.buffer_days=3 llm.temperature=0)

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    mkdir -p script_logging
    exec sbatch --job-name="build_${DATASET}_${STAGE//:/-}" "$SCRIPT" "$@"
fi
if [[ "${SLURM_JOB_NAME:-}" == run_build_dataset ]]; then
    echo "run it directly (bash $0), not through sbatch" >&2; exit 1
fi

source scripts/_activate.sh
mkdir -p script_logging

SET_FLAGS=()
for s in "${SETS[@]}"; do SET_FLAGS+=(--set "$s"); done

python experiments/dataset_creation/build_dataset.py \
    --dataset "$DATASET" --stage "$STAGE" ${LIMIT:+--limit "$LIMIT"} "${SET_FLAGS[@]}"
