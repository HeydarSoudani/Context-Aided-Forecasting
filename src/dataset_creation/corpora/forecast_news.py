"""forecast-news (HF shash42/forecast-news, Apache-2.0): FutureSim's corpus. NOT IMPLEMENTED.

31.9M CC-News articles, 2016-08-26 .. 2026-09-30, daily partitions, about 159 GiB.
Too large to copy: the part will read the partitions a date range needs
(``corpus.forecast_news`` in the config). Not downloaded yet.
"""

from typing import Iterable

from dataset_creation.schema import Doc

HF_REPO = "shash42/forecast-news"
INFO = {"hf_repo": HF_REPO, "license": "Apache-2.0"}


def download(cfg: dict) -> None:
    raise NotImplementedError("forecast_news.download is not implemented yet")


def documents(cfg: dict) -> Iterable[Doc]:
    raise NotImplementedError("forecast_news.documents is not implemented yet")
