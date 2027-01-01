"""Stage causes for ReFoRM: the miss worded with its figures. The release asks for a range ("below recent
range") or a threshold, and no article speaks of those: a judge who is asked for the reason a change fell into
a range finds none. So the question is what the figure was, y is the figure with the limit it kept to, and
y_hat the limit it was expected to keep to. The figures are the release's own (resolution, thresholds).

The articles are searched for with that question too, without the figures: they name no article. Of revenue with plain words: no
article writes "quarterly year-over-year revenue-growth acceleration".
"""

import re

from dataset_creation.schema import Case
from dataset_creation.stages.causes.contract import Miss, default_miss


def _side(option: str, limits) -> str | None:
    """An answer of the release as a limit of the figure."""
    if isinstance(limits, dict) and {"lower", "upper"} <= set(limits):
        low, high = f"{limits['lower']:.3g}", f"{limits['upper']:.3g}"
        return {"below recent range": f"below {low}", "within recent range": f"between {low} and {high}",
                "above recent range": f"above {high}"}.get(option.lower())
    if isinstance(limits, (int, float)):
        return {"yes": f"at least {limits:.3g}", "no": f"less than {limits:.3g}"}.get(option.lower())
    return None


def _asked(case: Case) -> str | None:
    """The figure the question is about."""
    m = re.match(r"As of [\d-]+, (?:which range )?will (.+?) (?:fall into|be at least .+?)\?", case.question)
    return m and m.group(1)


def search_query(case: Case, miss: Miss) -> str:
    asked = _asked(case)
    if not asked:
        return case.question
    return f"{case.meta['finance']['entity']} quarterly revenue results" if "revenue" in asked else f"What was {asked}?"


def miss(case: Case) -> Miss:
    base, limits = default_miss(case), case.intermediate.get("thresholds")
    asked = _asked(case)
    said = re.search(r"The snapshotted target(?:-quarter)? (.+?); it resolved", (case.intermediate.get("resolution") or {}).get("reasoning") or "")
    happened, expected = (_side(v, limits) for v in (case.meta["reference"]["y"], case.reference.value))
    if not (asked and said and happened and expected):
        return base
    plainly = " In plain words: how fast did its revenue grow, and why?" if "revenue" in asked else ""
    return Miss(f"What was {asked}?{plainly}", f"the {said.group(1)} ({happened})",
                expected, base.expected_from)
