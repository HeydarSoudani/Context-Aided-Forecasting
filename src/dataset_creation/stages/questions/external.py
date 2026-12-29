"""Stage questions, step expectations: what people expected, from outside records, once for all datasets.

The prices of the markets matched to a case (src/dataset_creation/annotations/reference/market_matches/<dataset>.yaml) and the official
forecasts and monthly markets a dataset asks for (``expectations_needed`` of its reference module),
into data_raw/expectations/ (``dataset_creation/external/expectations``). The rules of stage reference read them
from there. Resumable: what is there is skipped. An outside service that fails does not stop the
stage: the cases it concerns stay open in stage reference, and the next run asks again.
"""

from dataset_creation.external.expectations import fetch
from dataset_creation.schema import Case
from dataset_creation.stages.reference.contract import Hooks


def needed(cases: dict[str, list[Case]]) -> dict[str, set]:
    """What the datasets ask for: {"kalshi": (series, month) pairs, "steo": months}."""
    out: dict[str, set] = {"kalshi": set(), "steo": set()}
    for dataset, own in cases.items():
        hooks = Hooks.of(dataset)
        for case in own:
            for source, keys in hooks.expectations_needed(case).items():
                out[source].update(keys)
    return out


def run_expectations(cases: dict[str, list[Case]], say) -> tuple[dict, str]:
    """(the step's metrics, the line to print)."""
    try:
        found = fetch.run(cases, needed(cases), say)
        text = "; ".join(f"{k} {v}" for k, v in found.items() if isinstance(v, dict) and v) or "nothing needed"
        return found, text + ("" if found["finished"] else "; NOT finished: run again")
    except Exception as e:   # an outside service must not stop the stage; the cases concerned stay open
        found = {"error": f"{type(e).__name__}: {e}", "finished": False}
        return found, f"failed ({found['error']}); run again"
