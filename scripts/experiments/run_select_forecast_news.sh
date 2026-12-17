#!/bin/bash
#SBATCH --job-name=run_select_forecast_news
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=staging
#SBATCH --cpus-per-task=4
#SBATCH --mem=28GB
#SBATCH --time=01:00:00
#SBATCH --output=script_logging/%x_%A_%a.out

# The forecast-news selection (topic + time + English; src/dataset_creation/corpora/selection.py):
# one Slurm array task per month. Run it directly (not through sbatch), from any folder:
#   - outside a job it lists the months to run (not done yet, or MONTHS), prints them with their
#     size, and submits an array over exactly that list: task i always runs the i-th month of it;
#   - in an array task it selects its month;
#   - on an interactive node (no array) it selects MONTHS, or every month not done.
# Needs stage source of every dataset first. Afterwards, once the WorldReasoner rehydration has
# finished too: build_dataset.py --dataset all --stage corpus.
# Resources: reading, language ID and the BM25 index use one CPU; the pilot month (88k articles)
# peaked at ~2 GB and took 1 min, the largest (581k) should stay under ~15 GB and ~10 min.
#
# Progress: each task's script_logging/run_select_forecast_news_<jobid>_<task>.out has timed steps
# (reading days, language ID, BM25 index, scoring cases) with elapsed<remaining. The whole array, at
# any time: python -m dataset_creation.corpora.forecast_news months   (and squeue -u $USER)

SCRIPT=$(realpath "$0")
[[ -f scripts/_activate.sh ]] || cd "$(dirname "$SCRIPT")/../.." || exit 1

MONTHS=()                         # e.g. (2025-03 2025-04) to run only these; empty = every month not done
FORCE=                            # 1 = redo months already done
PARALLEL=10                       # array tasks running at once

FN="python -m dataset_creation.corpora.forecast_news"

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    set -euo pipefail
    source scripts/_activate.sh >/dev/null
    mkdir -p script_logging
    if (( ${#MONTHS[@]} )); then
        TODO=("${MONTHS[@]}")
    else
        mapfile -t TODO < <($FN months --pending ${FORCE:+--force})
    fi
    if (( ${#TODO[@]} == 0 )); then
        echo "every month is done for the current cases; nothing to submit (FORCE=1 to redo)"
        $FN months | tail -2
        exit 0
    fi
    echo "months to run (${#TODO[@]}):"
    $FN months | grep -E "^  ($(IFS='|'; echo "${TODO[*]}")) " || true
    $FN months | tail -2
    echo "submitting array 0-$(( ${#TODO[@]} - 1 ))%$PARALLEL"
    exec sbatch --array="0-$(( ${#TODO[@]} - 1 ))%$PARALLEL" \
        --export=ALL,SELECT_MONTHS="${TODO[*]}",SELECT_FORCE="$FORCE" "$SCRIPT" "$@"
fi
if [[ "${SLURM_JOB_NAME:-}" == run_select_forecast_news && -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    echo "run it directly (bash $0), not through sbatch" >&2; exit 1
fi

set -euo pipefail
source scripts/_activate.sh
echo "== $(date '+%F %T') job ${SLURM_JOB_ID} task ${SLURM_ARRAY_TASK_ID:-none} on $(hostname), ${SLURM_CPUS_PER_TASK:-?} CPUs"

if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    read -r -a LIST <<<"${SELECT_MONTHS:?submitted without SELECT_MONTHS: run this script directly, not sbatch}"
    MONTH=${LIST[$SLURM_ARRAY_TASK_ID]}
    echo "== month $MONTH ($(( SLURM_ARRAY_TASK_ID + 1 ))/${#LIST[@]} of this array)"
    $FN select --month "$MONTH" ${SELECT_FORCE:+--force}
elif (( ${#MONTHS[@]} )); then
    $FN select $(printf -- '--month %s ' "${MONTHS[@]}") ${FORCE:+--force}
else
    $FN select --todo ${FORCE:+--force}
fi
