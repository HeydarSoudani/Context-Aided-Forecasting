"""Stage questions for Polymarket: the events (``retrieve``), the draw (``draw``), the drawn ones in our format (``load``),
and which of them a person left out (``unusable``)."""

from dataset_creation.datasets.common import series_key
from dataset_creation.datasets.polymarket import draw as drawing
from dataset_creation.datasets.polymarket import events
from dataset_creation.schema import Case, Doc
from dataset_creation.shared import question_checks
from utils.normalize import day


def _period(cfg: dict) -> tuple[str, str]:
    first, last = map(day, cfg["period"])
    return first, last


def retrieve(cfg: dict) -> tuple[list[dict], dict]:
    return events.retrieve(_period(cfg))


def case_id(event: dict) -> str:
    return f"polymarket/events/{event['id']}"


def to_check(rows: list[dict]) -> list[dict]:
    """The drawn questions as a person checks them (shared/question_checks.py), each with those before it that seem to be on
    the same event."""
    out, before = [], []
    for row in rows:
        event, seen = row["event"], row["seen"]
        title = series_key(event["title"])
        out.append({"case": case_id(event), "question": event["title"], "y": drawing.answer_of(event), "y_hat": seen["favourite"],
                    "t0": seen["day"], "closed": event["closed"],
                    "same_event_as": [f"{c}: {q}" for c, q, t, closed in before if question_checks.alike(title, event["closed"], t, closed)]})
        before.append((case_id(event), event["title"], title, event["closed"]))
    return out


def draw(found: list[dict], limit: int, taken: set[str], cfg: dict) -> dict:
    counts = drawing.draw(found, limit, taken, cfg["reference"], _period(cfg))
    rows = to_check(drawing.drawn())
    question_checks.add("polymarket", rows)
    checks = question_checks.load("polymarket")
    return {**counts, "to_check": sum(question_checks.undecided(checks[r["case"]]) for r in rows), "checks": str(question_checks.path("polymarket"))}


def unusable(case: Case, cfg: dict) -> str | None:
    return question_checks.why_not(question_checks.load("polymarket").get(case.case_id), bool((cfg.get("questions") or {}).get("unchecked")))


def load(cfg: dict) -> tuple[list[Case], list[Doc]]:
    cases = []
    for row in drawing.drawn():
        event, prices = row["event"], row["prices"]
        binary = [o["label"] for o in event["outcomes"]] == ["Yes", "No"] and event["one_market"]
        cases.append(Case(
            case_id=case_id(event),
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
