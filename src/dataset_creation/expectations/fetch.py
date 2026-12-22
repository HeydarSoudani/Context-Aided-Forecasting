"""Everything the rules of stage reference need from outside, fetched once (stage source, step
expectations). Resumable: what is there is skipped. A source that does not answer is counted under
``failed`` and asked again by the next run; the cases it concerns stay open meanwhile."""

from dataset_creation import registry
from dataset_creation.expectations import kalshi, matches, official, polymarket
from dataset_creation.schema import Case


def run(cases: dict[str, list[Case]], say) -> dict:
    """``cases``: dataset -> its cases. Which Kalshi months and EIA issues: ``datasets/<name>/reference.py``,
    ``expectations_needed(case)`` -> {"kalshi": (series, month) pairs, "steo": months}."""
    months: dict[str, set] = {"kalshi": set(), "steo": set()}
    matched = []
    for dataset, own in cases.items():
        ids = {c.case_id for c in own}
        matched += [m for m in matches.load(dataset).values() if m["confirmed"] is not False and m["case"] in ids]
        needed = getattr(registry.step(dataset, "reference"), "expectations_needed", None)
        for case in own if needed else ():
            for source, keys in needed(case).items():
                months[source].update(keys)
    out = {"polymarket": polymarket.fetch(matched, say) if matched else {}}
    out["kalshi"] = kalshi.fetch(months["kalshi"], say) if months["kalshi"] else {}
    out["official"] = official.fetch(months["steo"], say) if months["steo"] else {}
    out["finished"] = not any(part.get("failed") for part in out.values())
    return out
