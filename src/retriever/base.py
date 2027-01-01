"""The interface every retriever implements."""

from abc import ABC, abstractmethod
from collections.abc import Collection
from datetime import date


class BaseRetriever(ABC):
    """One index behind a uniform search."""

    name: str

    def search(self, query: str, days: Collection[str], k: int) -> list[tuple[str, float]]:
        """(id, score) of the ``k`` best documents of these days ("2026-03-14"), best first; fewer when fewer match.

        The days have no default: a search that forgets them fails, instead of returning what was published later."""
        if days is None or isinstance(days, str):
            raise TypeError(f"days: {days!r}, a list of days is needed")
        for day in days:
            date.fromisoformat(day)   # a day written in another way would silently match nothing
        return self._search(query, days, k) if days and k > 0 else []

    @abstractmethod
    def _search(self, query: str, days: Collection[str], k: int) -> list[tuple[str, float]]: ...

    def cleanup(self) -> None:
        pass
