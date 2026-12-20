"""Stage source, step download: ReFoRM has no public download we know of; it is placed by hand."""

from dataset_creation.datasets.common import require
from dataset_creation.datasets.reform import RAW


def download(cfg: dict) -> str:
    require(RAW / "questions", "the ReFoRM release has no automatic download: place its data/ folder "
                               "(questions/, dags/, evidence/, memory_bank/) and LICENSE in data_raw/reform/")
    return "release present (placed by hand)"
