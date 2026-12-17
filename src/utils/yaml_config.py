"""YAML configs: a ``defaults`` section, deep-merged with the section of one dataset.

    defaults:   {llm: {...}, relevance: {...}}
    datasets:
      openforesight: {splits: [...], relevance: {buffer_days: 3}}

Precedence (lowest -> highest): defaults < datasets.<name> < explicit overrides.
"""

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def deep_merge(base: dict, override: dict) -> dict:
    out = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = deepcopy(value)
    return out


def load_config(path: Path, dataset: str, overrides: dict[str, Any] | None = None) -> dict:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    datasets = raw.get("datasets") or {}
    if dataset not in datasets:
        raise KeyError(f"{path}: no section datasets.{dataset} (have {sorted(datasets)})")
    cfg = deep_merge(raw.get("defaults") or {}, datasets[dataset] or {})
    return deep_merge(cfg, overrides or {})
