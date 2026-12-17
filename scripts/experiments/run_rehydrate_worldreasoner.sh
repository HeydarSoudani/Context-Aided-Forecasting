#!/bin/bash
#SBATCH --job-name=run_rehydrate_worldreasoner
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=staging
#SBATCH --cpus-per-task=4
#SBATCH --mem=28GB
#SBATCH --time=36:00:00
#SBATCH --output=script_logging/%x_%j.out

# Fetch the WorldReasoner text the release withholds, then rerun stage source so it enters
# data_build/worldreasoner/source/. Needs internet: runs on `staging` (compute nodes have none).
# Run it directly (not through sbatch), from any folder: outside a job it submits itself;
# inside a job (interactive node: scripts/run_interactive_node_cpu.sh) it runs in place.
#
# Steps (each is resumable and only adds verified text: rerunning the script after a
# time-out continues where it stopped):
#   0. if MARKETS: the wording of the 88 Polymarket questions (done 17 Dec 2026)
#   1. forecast-news: the articles found by URL in our forecast-news download (no network, ~3 min)
#   2. supporting articles (the dataset's gold): first pass, then retry passes
#   3. the pool (unlabelled, ~10k articles, ~3 s each with 4 workers: ~9 h): first pass, then retries
#   4. stage source, so the texts enter documents.jsonl; the report
# Retry passes redo the articles that failed (lookup_failed, no_capture, mismatch) or recovered
# under PARTIAL_BELOW % of their text, with the extended search (more captures spread over the
# archive's history, URL variants, more patience); they stop when a pass gains nothing, or after PASSES.
# Only text changes, so the forecast-news selection stays valid; step 0 changes the cases.
# PILOT=N: only a first pass over N random pool articles, and its report.
#
# Progress: tail -f script_logging/rehydrate_worldreasoner_<jobid>.out  (one line per article, with
# elapsed<remaining and rate; a line per stuck worker after 5 quiet minutes). Overall state at any
# time, from a login node: python experiments/dataset_creation/rehydrate_worldreasoner.py --role all --report

SCRIPT=$(realpath "$0")
[[ -f scripts/_activate.sh ]] || cd "$(dirname "$SCRIPT")/../.." || exit 1

PILOT=                            # e.g. 200: first pass over 200 random pool articles only
WORKERS=4                         # parallel fetches
INTERVAL=0.7                      # seconds between two Wayback requests, across all workers
PASSES=3                          # retry passes per role at most
PARTIAL_BELOW=90                  # retry articles recovered under this % of their text
MARKETS=                          # 1 = fetch the Polymarket questions first (already done)

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    mkdir -p script_logging
    exec sbatch --job-name="rehydrate_worldreasoner${PILOT:+_pilot$PILOT}" "$SCRIPT" "$@"
fi
if [[ "${SLURM_JOB_NAME:-}" == run_rehydrate_worldreasoner ]]; then
    echo "run it directly (bash $0), not through sbatch" >&2; exit 1
fi

set -euo pipefail
source scripts/_activate.sh
mkdir -p script_logging

START=$SECONDS
NSTEP=0
step() {   # step <title>: a header with the time, and the duration of the step before
    (( NSTEP )) && echo "== step $NSTEP took $(( (SECONDS - STEP_START) / 60 )) min"
    NSTEP=$((NSTEP + 1)); STEP_START=$SECONDS
    echo; echo "== $(date '+%F %T') step $NSTEP: $*"
}
echo "== job ${SLURM_JOB_ID} on $(hostname): PILOT=${PILOT:-no} WORKERS=$WORKERS INTERVAL=$INTERVAL PASSES=$PASSES PARTIAL_BELOW=$PARTIAL_BELOW"

REHYDRATE=experiments/dataset_creation/rehydrate_worldreasoner.py
BUILD=experiments/dataset_creation/build_dataset.py
COMMON=(--workers "$WORKERS" --interval "$INTERVAL")
RETRY=(--retry --passes "$PASSES" --partial-below "$PARTIAL_BELOW")

if [[ -n "$PILOT" ]]; then
    step "pilot: first pass over $PILOT random pool articles"
    python "$REHYDRATE" --role unlabelled --sample "$PILOT" "${COMMON[@]}"
    echo "== pilot done in $(( (SECONDS - START) / 60 )) min"
    exit 0
fi

if [[ -n "$MARKETS" ]]; then
    step "Polymarket questions, then stage source"
    python "$REHYDRATE" --markets
    python "$BUILD" --dataset worldreasoner --stage source
fi

step "lookup in the forecast-news download (no network)"
python "$REHYDRATE" --role all --forecast-news

for ROLE in supporting unlabelled; do
    step "$ROLE articles: first pass"
    python "$REHYDRATE" --role "$ROLE" "${COMMON[@]}"
    step "$ROLE articles: retry passes (up to $PASSES)"
    python "$REHYDRATE" --role "$ROLE" "${COMMON[@]}" "${RETRY[@]}"
done

step "stage source (the texts enter documents.jsonl), report"
python "$BUILD" --dataset worldreasoner --stage source
python "$REHYDRATE" --role all --report
echo "== job done in $(( (SECONDS - START) / 60 )) min"
