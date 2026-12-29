"""The days a case's documents may have: two numbers, the same for every stage (--days-before and --days-after
of build_dataset.py), each counted from a day of the case.

    articles    T1 - 2 x before  ..  T1 + after                       what stage articles selects, before T0 is known
    reference   T1 - before      ..  shortly before the outcome       where y_hat is looked for; T0 is not before it
    causes      outcome known    ..  outcome known + after            (annotated events: T0 - before .. T0)
    relevance   T0 - before      ..  T0 - buffer_days                 what is judged, and so the corpus of the case

T0 is at most ``before`` days before T1 (stage reference: ``t0_too_early``), so the pool reaches ``before`` days
back from every T0. The pool records its two numbers (manifest.json, ``days``); ``check`` compares a later stage's.
"""

from dataclasses import dataclass

from utils.normalize import shift

BEFORE, AFTER = 120, 30   # the defaults of the two flags. 120: back to the report of the quarter before, not to older ones

#: The number that decides what a stage after articles reads.
READS = {"reference": "days_before", "causes": "days_after", "relevance": "days_before"}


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

    def pool(self, t1: str) -> tuple[str, str]:
        """The first and the last day of the articles stage articles selects for a case."""
        return shift(t1, -2 * self.before), shift(t1, self.after)


def selects(articles: dict, meta: dict) -> bool:
    """Does stage articles select forecast-news articles for a case? ``articles``: its section of the config; ``meta``: the case's.

    ``skip_never_wrong`` leaves out the cases whose dataset says that there was no clear wrong expectation
    (``meta.never_wrong``): they cannot be Task 2 cases. This looks at the outcome, but only to say which cases get
    articles; which articles a case gets never depends on it."""
    return bool(articles.get("select", True)) and not (articles.get("skip_never_wrong") and meta.get("never_wrong"))


def before_t0(t0: str, days_before: int, buffer_days: int) -> tuple[str, str]:
    """The first and the last day of the documents stage relevance judges for a case (both count): the corpus of the case."""
    return shift(t0, -int(days_before)), shift(t0, -int(buffer_days))


def check(stage: str, section: dict, built: dict | None) -> str:
    """Does the pool hold what the stage wants to read? Raises when it wants more days than the pool was built with;
    returns a warning when it wants fewer (a small test), else "". ``built``: ``days`` of the pool's manifest."""
    name = READS.get(stage)
    if name is None:
        return ""
    if not built:
        raise RuntimeError("the pool was built before --days-before and --days-after: run stage articles again")
    wanted, have = int(section[name]), int(built[name])
    flag = f"--{name.replace('_', '-')}"
    if wanted > have:
        raise RuntimeError(f"stage {stage}: {flag} {wanted}, but the pool was built with {have}: run stage articles with "
                           f"{flag} {wanted} first, or this stage with {flag} {have}")
    return f"{flag} {wanted} is less than the {have} the pool was built with" if wanted < have else ""
