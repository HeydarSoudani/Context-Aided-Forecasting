"""Stage questions for Polymarket: the events (``retrieve``), the draw (``draw``), and the drawn ones in our format (``load``)."""

from dataset_creation.datasets.common import series_key
from dataset_creation.datasets.polymarket import draw as drawing
from dataset_creation.datasets.polymarket import events
from dataset_creation.schema import Case, Doc
from utils.normalize import day


def retrieve(cfg: dict, say) -> tuple[list[dict], dict]:
    first, last = map(day, cfg["period"])
    return events.retrieve((first, last), say)


def draw(found: list[dict], limit: int, taken: set[str], cfg: dict, say) -> dict:
    return drawing.draw(found, limit, taken, cfg["reference"], say)


def load(cfg: dict) -> tuple[list[Case], list[Doc]]:
    cases = []
    for row in drawing.drawn():
        event, prices = row["event"], row["prices"]
        binary = [o["label"] for o in event["outcomes"]] == ["Yes", "No"] and event["one_market"]
        cases.append(Case(
            case_id=f"polymarket/events/{event['id']}",
            dataset="polymarket",
            split="events",
            question=event["title"],
            answer=drawing.answer_of(event),
            answer_type="binary" if binary else "mcq",
            options=[o["label"] for o in event["outcomes"] if o["label"] in prices],
            resolution_criteria=event["description"],
            t1=event["closed"],
            question_start=event["start"],
            meta={
                "qid": event["id"],
                "category": event["category"],
                "tags": event["tags"],
                "series": series_key(event["title"]),
                "volume": event["volume"],
                "drawn": row["seen"],   # the day the crowd was wrong, as the draw saw it
                "market": {"slug": event["slug"], "one_market": event["one_market"], "prices": prices},
            },
        ))
    return cases, []
