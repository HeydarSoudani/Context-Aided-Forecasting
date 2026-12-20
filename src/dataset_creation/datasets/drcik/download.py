"""Stage source, step download: the Dr-CiK release from HF."""

import tarfile
from pathlib import Path

from dataset_creation.datasets.common import require
from dataset_creation.datasets.drcik import HF_REPO, RAW


def download(cfg: dict) -> str:
    """The two small files, then the archive, unpacked."""
    if (RAW / "Dr-CiK_public" / "tasks").is_dir() and all((RAW / n).is_file() for n in ("LICENSE", "task_source_map.csv")):
        return "release present"
    from huggingface_hub import hf_hub_download

    for name in ("LICENSE", "task_source_map.csv"):
        if not (RAW / name).is_file():
            hf_hub_download(HF_REPO, name, repo_type="dataset", local_dir=RAW)
    if not (RAW / "Dr-CiK_public" / "tasks").is_dir():
        archive = hf_hub_download(HF_REPO, "Dr-CiK_public.tar.gz", repo_type="dataset", local_dir=RAW)
        with tarfile.open(archive) as t:
            t.extractall(RAW, filter="data")
        Path(archive).unlink()
    require(RAW / "Dr-CiK_public" / "tasks", f"{HF_REPO} has changed its layout")
    return f"downloaded {HF_REPO}"
