"""Stage questions, step complete, for WorldReasoner: the wording of its 88 Polymarket questions and the daily prices of their
outcomes (``polymarket.py``), into data_raw/worldreasoner/recovered/. Resumable: what is there is not asked again. The text of its
articles is fetched by stage articles (``texts.py``).
"""

from collections import Counter

from dataset_creation.datasets.worldreasoner import polymarket
from dataset_creation.external.recovery.passes import Budget
from dataset_creation.schema import Case, Doc
from utils import console
from utils.web import Online

DEFAULTS = {"enabled": True}   # false: fetch nothing; what was recovered before is still applied
WAYBACK = False                # nothing is asked of the Wayback Machine


def fetch(cases: list[Case], docs: list[Doc], opts: dict, budget: Budget, online: Online) -> dict:
    wanted = [c.meta["qid"] for c in cases if c.meta.get("origin") == "polymarket"]
    if not online.any:
        return {"finished": not set(wanted) - set(polymarket.markets())}
    out = {"markets": polymarket.fetch(wanted)}
    console.detail(f"Polymarket questions: {out['markets']}")
    out["prices"] = polymarket.fetch_prices(wanted)
    console.detail(f"Polymarket prices (one per outcome): {out['prices']}")
    out["finished"] = not out["markets"].get("failed") and not out["prices"].get("failed")
    return out


def apply(cases: list[Case], docs: list[Doc]) -> None:
    polymarket.apply(cases)


def report(cases: list[Case], docs: list[Doc], opts: dict) -> dict:
    return {"polymarket_questions": sum(c.meta.get("hydrated_from") == "polymarket" for c in cases),
            "polymarket_with_prices": sum(bool((c.meta.get("market") or {}).get("prices")) for c in cases),
            "polymarket_resolved": dict(Counter(((c.meta.get("market") or {}).get("resolved") or {}).get("how")
                                                for c in cases if c.meta.get("hydrated_from") == "polymarket")),
            "polymarket_answer_from_market": sum("answer" in c.derived for c in cases),
            "polymarket_t1_from_market": sum("t1" in c.derived for c in cases)}


def summary(metrics: dict) -> str:
    return (f"{metrics['polymarket_questions']} Polymarket questions worded, {metrics['polymarket_with_prices']} with daily prices, "
            f"{metrics['polymarket_answer_from_market']} answers and {metrics['polymarket_t1_from_market']} T1s taken from the market")
