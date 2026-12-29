"""The days a case's documents may have: two numbers, the same for every stage (--days-before and --days-after
of build_dataset.py), each counted from a day of the case. ``known`` is the day the outcome became known (stage
reference), T0 the day of the forecast.

    reference   known - before      ..  shortly before known    where the judge looks for y_hat (--judge); T0 is not before it
    articles    T0 - before         ..  T0 - buffer_days  the corpus of the case: every article of these days
                known               ..  known + after     what stage causes reads, chosen by topic
    causes      known               ..  known + after     (annotated events: T0 - before .. T0)
    relevance   T0 - before         ..  T0 - buffer_days  the same days as the corpus

T0 is at most ``before`` days before the outcome was known (stage reference: ``t0_too_early``). Each stage downloads the
forecast-news days it reads: articles those of the cases with a T0, reference those of its judge. The pool records its two numbers (manifest.json, ``days``); ``check``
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

    def after_outcome(self, known: str) -> tuple[str, str]:
        """The days stage causes reads."""
        return known, shift(known, self.after)


def days_between(first: str, last: str) -> list[str]:
    """Every day from ``first`` to ``last`` (both count)."""
    a, b = date.fromisoformat(first), date.fromisoformat(last)
    return [(a + timedelta(n)).isoformat() for n in range((b - a).days + 1)]


def before_t0(t0: str, days_before: int, buffer_days: int) -> tuple[str, str]:
    """The first and the last day of the corpus of a case (both count)."""
    return shift(t0, -int(days_before)), shift(t0, -int(buffer_days))


def check(stage: str, section: dict, built: dict | None) -> str:
    """Does the pool hold what the stage wants to read? Raises when it wants more days than the pool was built with;
    returns a warning when it wants fewer (a small test), else "". ``built``: ``days`` of the pool's manifest."""
    name = READS.get(stage)
    if name is None:
        return ""
    if not built:
        raise RuntimeError("the pool does not say which days it was built with: run stage articles again")
    wanted, have = int(section[name]), int(built[name])
    flag = f"--{name.replace('_', '-')}"
    if wanted > have:
        raise RuntimeError(f"stage {stage}: {flag} {wanted}, but the pool was built with {have}: run stage articles with "
                           f"{flag} {wanted} first, or this stage with {flag} {have}")
    return f"{flag} {wanted} is less than the {have} the pool was built with" if wanted < have else ""
