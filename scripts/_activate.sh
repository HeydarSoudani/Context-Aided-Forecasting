# shellcheck shell=bash
# ──────────────────────────────────────────────────────────────────────────────
# The runtime environment, for interactive shells and the Slurm wrappers alike.
#
#   source scripts/_activate.sh
#
# On Snellius (the `module` command exists) it loads the Python module stack; it
# then activates the project venv (scripts/build_venv.sh) and puts src/ on
# PYTHONPATH (the project is not pip-installed; `pip install -e .` works too).
# ──────────────────────────────────────────────────────────────────────────────

# zsh has no BASH_SOURCE; there $0 is the sourced file
_CAF_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"
export CAF_VENV="${CAF_VENV:-${_CAF_REPO_ROOT}/.venv}"

# ── Snellius modules (skipped on a laptop) ────────────────────────────────────
if ! type module >/dev/null 2>&1; then
    for _init in /etc/profile.d/lmod.sh /usr/share/lmod/lmod/init/bash; do
        [ -f "$_init" ] && source "$_init" && break
    done
fi
if type module >/dev/null 2>&1; then
    conda deactivate 2>/dev/null || true
    module purge 2>/dev/null
    module load 2025
    module load Python/3.13.5-GCCcore-14.3.0
    module load Java/21.0.7            # the search index (src/retriever/java.py)
fi

# ── Project venv ──────────────────────────────────────────────────────────────
if [ -f "$CAF_VENV/bin/activate" ]; then
    source "$CAF_VENV/bin/activate"
else
    echo "[_activate] WARNING: venv not found at $CAF_VENV — run scripts/build_venv.sh first" >&2
fi

# ── Project packages and env vars ─────────────────────────────────────────────
export PYTHONPATH="${_CAF_REPO_ROOT}/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
# Data roots: a value set before sourcing wins; else .env; else the defaults of src/utils/paths.py.

echo "[_activate] ready: $(command -v python) ($(python --version 2>&1))"
