"""Helpers shared by the dataset loaders (dates and JSON-encoded values: utils/normalize.py)."""

import hashlib
import html
import re
from pathlib import Path


def short_hash(text: str, n: int = 12) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:n]


def strip_html(text: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", text or ""))).strip()


def yes_no(value) -> str:
    """Booleans as the answer strings "Yes" / "No"; anything else as a string."""
    if isinstance(value, bool):
        return "Yes" if value else "No"
    return "" if value is None else str(value).strip()


def download_splits(repo: str, folder: Path, files: list[str]) -> str:
    """The files of a Hugging Face dataset (one per split) that are not in ``folder`` yet; returns the line to print."""
    from huggingface_hub import hf_hub_download

    todo = [f for f in files if not (folder / f).is_file()]
    for f in todo:
        hf_hub_download(repo, f, repo_type="dataset", local_dir=folder)
    return f"downloaded {len(todo)} splits from {repo}" if todo else f"release present ({len(files)} splits)"


def require(path: Path, hint: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: {hint}")
    return path
