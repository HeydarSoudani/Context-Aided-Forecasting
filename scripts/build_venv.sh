#!/bin/bash
# (Re)create the project venv from requirements.txt.
#   bash scripts/build_venv.sh            # at $CAF_VENV, default <repo>/.venv
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CAF_VENV="${CAF_VENV:-${REPO_ROOT}/.venv}"

if type module >/dev/null 2>&1; then          # Snellius: build from the module Python
    module purge; module load 2025; module load Python/3.13.5-GCCcore-14.3.0
fi
python3 -m venv "$CAF_VENV"
"$CAF_VENV/bin/pip" install --upgrade pip
"$CAF_VENV/bin/pip" install -r "$REPO_ROOT/requirements.txt"
# Only its Java library is used (src/retriever/java.py): without what it depends on, PyTorch among them.
# Java 21 itself: on Snellius a module (scripts/_activate.sh); on a Mac: brew install openjdk@21
"$CAF_VENV/bin/pip" install --no-deps pyserini==2.5.0
echo "venv ready at $CAF_VENV: source scripts/_activate.sh"
