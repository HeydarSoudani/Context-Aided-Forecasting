"""The days a case's documents may have: two numbers, the same for every stage (--days-before and --days-after
of build_dataset.py), each counted from a day of the case. ``known`` is the day the outcome became known (stage
reference), T0 the day of the forecast.

The documents of a case are one group, chosen by date only (shared/pool/documents.py): its own and every usable article from
known - 2 x before to known + after (``Days.group``). Each stage reads all of those of its days:

    reference   known - before      ..  known - buffer_days    where the judge looks for y_hat; T0 is not before it
    causes      known               ..  known + after          why the outcome came about; the only one that may read what reports it
    relevance   T0 - before         ..  T0 - buffer_days       the corpus of the case

T0 is at most ``before`` days before the outcome was known (stage reference: ``t0_too_early``), so the corpus begins at most
2 x ``before`` days before it. Each stage downloads the forecast-news days it needs: reference those of the cases it asks an LLM
about, articles those of causes and relevance for the cases with a T0. The manifest of stage articles records the two numbers; ``check``
compares those of a later stage with them.
"""

from dataclasses import dataclass
from datetime import date, timedelta

from utils.normalize import shift

BEFORE, AFTER = 30, 30   # the defaults of the two flags. About 2,500 usable articles a day are in forecast-news

#: The number that decides what a stage after articles reads.
READS = {"causes": "days_after", "relevance": "days_before"}


@dataclass(frozen=True)
class Days:
    before: int = BEFORE
    after: int = AFTER

    @classmethod
    def of(cls, section: dict) -> "Days":
        """From a section of the config that has both (``overrides``)."""
        return cls(int(section["days_before"]), int(section["days_after"]))

    def as_dict(self) -> dict:
        return {"days_before": self.before, "days_after": self.after}

    def overrides(self) -> dict:
        """The sections of the config that need them: the command line sets them, the config file does not."""
        both = self.as_dict()
        return {"articles": both, "reference": both, "causes": both, "relevance": {"days_before": self.before}}

    def group(self, known: str) -> tuple[str, str]:
        """The days of all documents of a case: no stage reads an article of another day."""
        return shift(known, -2 * self.before), shift(known, self.after)

    def after_outcome(self, known: str) -> tuple[str, str]:
        """The days stage causes reads."""
        return known, shift(known, self.after)


def days_between(first: str, last: str) -> list[str]:
    """Every day from ``first`` to ``last`` (both count)."""
    a, b = date.fromisoformat(first), date.fromisoformat(last)
    return [(a + timedelta(n)).isoformat() for n in range((b - a).days + 1)]


def before_known(known: str, days_before: int, buffer_days: int) -> tuple[str, str]:
    """The days stage reference reads (both count)."""
    return shift(known, -int(days_before)), shift(known, -int(buffer_days))


def before_t0(t0: str, days_before: int, buffer_days: int) -> tuple[str, str]:
    """The first and the last day of the corpus of a case (both count)."""
    return shift(t0, -int(days_before)), shift(t0, -int(buffer_days))


def check(stage: str, section: dict, built: dict | None) -> str:
    """Are the articles of the days the stage wants to read here? Raises when it wants more days than stage articles ran with;
    returns a warning when it wants fewer (a small test), else "". ``built``: ``days`` of the manifest of stage articles."""
    name = READS.get(stage)
    if name is None:
        return ""
    if not built:
        raise RuntimeError("stage articles does not say which days it ran with: run stage articles again")
    wanted, have = int(section[name]), int(built[name])
    flag = f"--{name.replace('_', '-')}"
    if wanted > have:
        raise RuntimeError(f"stage {stage}: {flag} {wanted}, but stage articles ran with {have}: run stage articles with "
                           f"{flag} {wanted} first, or this stage with {flag} {have}")
    return f"{flag} {wanted} is less than the {have} stage articles ran with" if wanted < have else ""
