"""Which Polymarket event is about which question, checked by hand.

One file per dataset, src/dataset_creation/annotations/reference/market_matches/<dataset>.yaml, a list of

    case, question, answer, t1   the case (for the reader)
    event, title, closed, won    the event: its id, title, last day, and the outcome that won
    options    how its outcomes give the question's: {Yes: [labels], No: rest} (a list: the sum of their
               prices; rest: what is left of 1), or "all": the outcomes are the answers themselves
    confirmed  true: used. false: a wrong match, never used nor proposed again. null: not looked at yet,
               used only with ``reference.unconfirmed_matches: true``
    suggested, why   optional: what we propose for ``confirmed``, and the reason (true or false; no stage reads it)
    note       optional: what to look at when confirming

``propose`` looks for matches of questions whose answer is a name. It looks through the list of
closed events (polymarket.index) and keeps an event only if exactly one outcome won and it is our
answer, it closed around T1, it opened before, and the question has its title's words; of several, the
one with most words in common. y is used to reject wrong events only: which day the market was wrong plays no part. Every other kind of question (yes/no,
numbers) is entered by hand: how its options follow from the outcomes needs reading.
"""

import math
import re
from collections import Counter, defaultdict
from datetime import date, timedelta
from functools import lru_cache

import yaml

from dataset_creation.external.expectations import polymarket
from dataset_creation.schema import Case
from utils.normalize import name_key
from utils.paths import CHECKED_ROOT

FOLDER = CHECKED_ROOT / "reference" / "market_matches"
BEFORE, AFTER = 10, 45   # days the event may close before and after T1
MIN_OVERLAP = 0.35       # share of the question's words (weighted by rarity) the event's titles have
STOP = set("a an and any as at be been before being by did do does during end for from had has have how if in into is it its "
           "more most new next of on one or other over s that the their them they this to under up was were what when where which "
           "who whom whose will with after about all against between first country team club city state name year month january "
           "february march april may june july august september october november december win winner".split())
HEADER = """# Which Polymarket event is about which question. See src/dataset_creation/external/expectations/matches.py.
# Set "confirmed" of each: true (same question, same period, right options) or false (a wrong match).
# Entries with confirmed: null are not used unless reference.unconfirmed_matches is true.
# "suggested" is a proposal, with its reason in "why". To take over all that are left at null:
#     python -m dataset_creation.stages.questions.match_markets accept --dataset <dataset>
"""


def path(dataset: str):
    return FOLDER / f"{dataset}.yaml"


@lru_cache(maxsize=None)
def load(dataset: str) -> dict[str, dict]:
    """case id -> its match."""
    file = path(dataset)
    rows = yaml.safe_load(file.read_text(encoding="utf-8")) if file.is_file() else None
    return {r["case"]: r for r in rows or []}


def save(dataset: str, rows: list[dict]) -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    body = "\n".join(yaml.safe_dump([r], sort_keys=False, allow_unicode=True, width=1000) for r in rows)
    path(dataset).write_text(HEADER + "\n" + body, encoding="utf-8")
    load.cache_clear()


def accept(dataset: str) -> tuple[int, int]:
    """``confirmed`` becomes ``suggested`` where it is still null; (matches confirmed, matches rejected)."""
    rows = list(load(dataset).values())
    taken = [r for r in rows if r["confirmed"] is None and r.get("suggested") is not None]
    for r in taken:
        r["confirmed"] = r["suggested"]
    if taken:
        save(dataset, rows)
    return sum(r["confirmed"] for r in taken), sum(not r["confirmed"] for r in taken)


def option_prices(match: dict) -> dict[str, list]:
    """{option of the question: [[day, price], ...]} from the prices of the event's outcomes. A sum
    starts on the first day all its outcomes have a price; a day without one keeps the last."""
    event, have = polymarket.events().get(str(match["event"])), polymarket.prices()
    if event is None:
        return {}
    labels = polymarket.labels_of(match, event)
    series = {label: dict(have.get((event["id"], label)) or []) for label in labels}
    if match["options"] == "all":
        return {label: sorted([d, float(p)] for d, p in s.items()) for label, s in series.items() if s}
    if not series or not all(series.values()):
        return {}
    now: dict[str, float] = {}
    out: dict[str, list] = {option: [] for option in match["options"]}
    for d in sorted({d for s in series.values() for d in s}):
        now.update({label: float(s[d]) for label, s in series.items() if d in s})
        if len(now) < len(series):
            continue
        summed = {o: min(1.0, sum(now[label] for label in ls)) for o, ls in match["options"].items() if ls != "rest"}
        for option, ls in match["options"].items():
            out[option].append([d, round(max(0.0, 1 - sum(summed.values())) if ls == "rest" else summed[option], 4)])
    return out


def _words(text: str) -> list[str]:
    return [w for w in name_key(text).split() if w not in STOP and not re.fullmatch(r"20\d\d", w)]


def _same(label: str, answer: str) -> bool:
    a, b = name_key(label), name_key(answer)
    return bool(a) and (a == b or (min(len(a), len(b)) > 3 and (set(a.split()) <= set(b.split()) or set(b.split()) <= set(a.split()))))


def propose(dataset: str, cases: list[Case], say) -> tuple[int, int]:
    """Adds the matches found for the cases without one; (questions looked at, matches added)."""
    known = load(dataset)
    todo = [c for c in cases if c.answer_type == "entity" and c.t1 and c.answer and c.case_id not in known]
    if not todo:
        return 0, 0
    seen_in = Counter(w for c in cases for w in set(_words(c.question)))

    def rarity(w: str) -> float:
        return math.log((1 + len(cases)) / (1 + seen_in[w])) + 0.3

    def moved(day: str, days: int) -> str:
        return (date.fromisoformat(day) + timedelta(days=days)).isoformat()

    events = polymarket.index(moved(min(c.t1 for c in todo), -BEFORE), moved(max(c.t1 for c in todo), AFTER), say)
    by_word = defaultdict(list)   # a word of the winner's name -> events
    for e in events:
        for w in {w for label in e["won"] for w in name_key(label).split()}:
            by_word[w].append(e)
    added = []
    for case in todo:
        mine = set(_words(case.question)) - set(_words(case.answer))
        total, best = sum(map(rarity, mine)) or 1, None
        near = {e["id"]: e for w in name_key(case.answer).split() for e in by_word[w]}
        for e in near.values():
            if len(e["won"]) != 1 or not _same(e["won"][0], case.answer):   # several winners: "top 5", "reach the semifinals"
                continue
            if not e["closed"] or not e["start"] or e["start"] >= case.t1:
                continue
            if not moved(case.t1, -BEFORE) <= e["closed"] <= moved(case.t1, AFTER):
                continue
            overlap = sum(map(rarity, mine & set(_words(e["title"])))) / total
            rank = (overlap, name_key(e["won"][0]) == name_key(case.answer), e["volume"])
            if overlap >= MIN_OVERLAP and (best is None or rank > best[0]):
                best = (rank, e)
        if best:
            _, e = best
            added.append({"case": case.case_id, "question": case.question, "answer": case.answer, "t1": case.t1, "event": e["id"],
                          "title": e["title"], "closed": e["closed"], "won": e["won"][0], "options": "all", "confirmed": None})
    if added:
        save(dataset, list(known.values()) + added)
    return len(todo), len(added)
