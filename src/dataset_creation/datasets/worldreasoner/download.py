"""Stage source, step download: the WorldReasoner release from its gated HF repo."""

from dataset_creation.datasets.common import require
from dataset_creation.datasets.worldreasoner import INFO, RAW


def download(cfg: dict) -> str:
    """Accept the terms on huggingface.co and log in first (``hf auth login``)."""
    if (RAW / "benchmark" / "questions.json").is_file():
        return "release present"
    from huggingface_hub import snapshot_download

    try:
        snapshot_download(INFO["hf_repo"], repo_type="dataset", local_dir=RAW)
    except Exception as e:
        raise RuntimeError(f"could not download {INFO['hf_repo']} ({type(e).__name__}: {e}). It is gated: accept "
                           "its terms on huggingface.co and log in with `hf auth login`, or place the release "
                           "in data_raw/worldreasoner/") from e
    require(RAW / "benchmark" / "questions.json", f"{INFO['hf_repo']} has changed its layout")
    return f"downloaded {INFO['hf_repo']}"
