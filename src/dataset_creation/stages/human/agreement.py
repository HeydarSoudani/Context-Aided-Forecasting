"""How far answers agree: the statistics of the report. Plain functions on lists of labels.

    kappa       Cohen (1960), two raters; ``weights="quadratic"`` for grades: a 0 against a 3 counts more than a 2
    alpha       Krippendorff's, any number of raters, answers may be missing; ``ordinal`` for grades
    ac1         Gwet (2008), any number of raters: not misled when nearly all the answers are the same, as kappa is
    wilson      95% of a share, for one of 0% or 100%: there the bootstrap has no width, however few the answers
    interval    95% bootstrap over groups (cases: the answers about one case are not independent)
"""

import random
from collections import Counter
from typing import Callable, Hashable, Sequence


def kappa(pairs: Sequence[tuple[Hashable, Hashable]], categories: Sequence[Hashable], weights: str | None = None) -> float | None:
    """None without pairs, or when both raters gave one and the same label to all (chance explains everything)."""
    n, k = len(pairs), len(categories)
    if not n:
        return None
    at = {c: i for i, c in enumerate(categories)}

    def cost(a, b) -> float:
        return ((at[a] - at[b]) / (k - 1)) ** 2 if weights == "quadratic" else float(a != b)
    left, right = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    observed = sum(cost(a, b) for a, b in pairs) / n
    chance = sum(cost(a, b) * left[a] * right[b] for a in left for b in right) / n ** 2
    return 1 - observed / chance if chance else None


def alpha(units: Sequence[Sequence[Hashable]], categories: Sequence[Hashable], ordinal: bool = False) -> float | None:
    """``units``: the labels each item got. Those with fewer than two are left out."""
    units = [u for u in units if len(u) > 1]
    totals = Counter(x for u in units for x in u)
    n = sum(totals.values())
    if not n:
        return None
    order = list(categories)

    def cost(a, b) -> float:
        if a == b or not ordinal:
            return float(a != b)
        i, j = sorted((order.index(a), order.index(b)))
        return (sum(totals[c] for c in order[i:j + 1]) - (totals[a] + totals[b]) / 2) ** 2
    observed = sum(sum(cost(a, b) for i, a in enumerate(u) for j, b in enumerate(u) if i != j) / (len(u) - 1) for u in units) / n
    chance = sum(cost(a, b) * totals[a] * totals[b] for a in totals for b in totals) / (n * (n - 1))
    return 1 - observed / chance if chance else None


def ac1(units: Sequence[Sequence[Hashable]], categories: Sequence[Hashable]) -> float | None:
    units = [u for u in units if len(u) > 1]
    if not units:
        return None
    counts = [Counter(u) for u in units]
    observed = sum(sum(m * (m - 1) for m in c.values()) / (c.total() * (c.total() - 1)) for c in counts) / len(units)
    share = [sum(c[x] / c.total() for c in counts) / len(units) for x in categories]
    chance = sum(p * (1 - p) for p in share) / (len(categories) - 1)
    return (observed - chance) / (1 - chance)


def interval(groups: Sequence[Sequence], measure: Callable[[list], float | None], times: int = 1000, seed: int = 0,
             part: Callable[[Sequence], Hashable] = lambda group: None) -> tuple[float, float] | None:
    """The 95% interval of ``measure`` of the rows of all groups, drawing whole groups; None with fewer than two groups.
    ``part``: of which part of the whole a group is (its dataset). As many are drawn of each part as it has, so that none is
    missing from a draw; None when a part has fewer than two."""
    parts = {}
    for g in groups:
        parts.setdefault(part(g), []).append(g)
    if min(map(len, parts.values()), default=0) < 2:
        return None
    rng, values = random.Random(seed), []
    for _ in range(times):
        v = measure([x for own in parts.values() for g in rng.choices(own, k=len(own)) for x in g])
        if v is not None:
            values.append(v)
    values.sort()
    return (values[int(.025 * len(values))], values[min(len(values) - 1, int(.975 * len(values)))]) if values else None


def wilson(yes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    middle, half = yes + z * z / 2, z * (yes * (n - yes) / n + z * z / 4) ** .5
    return max(0.0, (middle - half) / (n + z * z)), min(1.0, (middle + half) / (n + z * z))
