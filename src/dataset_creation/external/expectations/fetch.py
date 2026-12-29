"""Everything the rules of stage reference need from outside, fetched once (stage questions, step
expectations). Resumable: what is there is skipped. A source that does not answer is counted under
``failed`` and asked again by the next run; the cases it concerns stay open meanwhile."""

from dataset_creation.external.expectations import kalshi, matches, official, polymarket
from dataset_creation.schema import Case


def run(cases: dict[str, list[Case]], needed: dict[str, set], say) -> dict:
    """``cases``: dataset -> its cases, for their market matches. ``needed``: the other records, as the
    datasets ask for them: {"kalshi": (series, month) pairs, "steo": months} (stages/questions/external.py)."""
    matched = []
    for dataset, own in cases.items():
        ids = {c.case_id for c in own}
        matched += [m for m in matches.load(dataset).values() if m["confirmed"] is not False and m["case"] in ids]
    out = {"polymarket": polymarket.fetch(matched, say) if matched else {}}
    out["kalshi"] = kalshi.fetch(needed["kalshi"], say) if needed.get("kalshi") else {}
    out["official"] = official.fetch(needed["steo"], say) if needed.get("steo") else {}
    out["finished"] = not any(part.get("failed") for part in out.values())
    return out
