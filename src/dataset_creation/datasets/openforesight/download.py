"""Stage source, step download: the parquet file of each OpenForesight split in the config."""

from pathlib import Path

from dataset_creation.datasets.openforesight import HF_REPO, RAW


def split_file(split: str) -> Path:
    return RAW / "data" / f"{split}-00000-of-00001.parquet"


def splits(cfg: dict) -> list[str]:
    """The splits of the config; without any, the ones already downloaded."""
    names = cfg.get("splits")
    if names:
        return list(names)
    return sorted(p.name.split("-")[0] for p in (RAW / "data").glob("*-00000-of-00001.parquet"))


def download(cfg: dict) -> str:
    from huggingface_hub import hf_hub_download

    todo = [s for s in splits(cfg) if not split_file(s).is_file()]
    for split in todo:
        hf_hub_download(HF_REPO, f"data/{split}-00000-of-00001.parquet", repo_type="dataset", local_dir=RAW)
    return f"downloaded {len(todo)} splits from {HF_REPO}" if todo else f"release present ({len(splits(cfg))} splits)"
