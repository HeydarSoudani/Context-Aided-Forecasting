"""Stage causes, step link: which events of the dataset's own annotations are a development of a cause.
One call per case that has events in the window (shared/leads.py: from T0 - ``days_before`` to T0, chosen by code).

It comes after step develop and leaves its prompt and its proposals as they are: what a dataset annotated is added to them.

  annotated   an event of the dataset, linked to the cause it fits best, or to none. There is no limit: a dataset has
              a few, and unlike an LLM it does not go on inventing them (``--max-developments`` is for step develop)
  both        a development step develop proposed too, in nearly the same words: it keeps its place, its id and its text

``Development.lead`` is the id of the event. The model sees the question, y, the causes with their quotes and the events
without their dates. The link is its word; that the event was there before T0 is for stage relevance to show, as for
every development: one without a gold document is dropped. An event that repeats a cause, or an event already linked, is
left out by code; so is an answer with an id that does not exist.

Each annotated development is one more target that stage relevance judges against every document of the case before T0:
``relevance_calls_added`` in funnel.json says how many calls that makes, before that stage is run.
A call that fails is counted (``failed`` of the row), and the next run asks again.
"""

from collections import Counter
from pathlib import Path

from pydantic import BaseModel

from dataset_creation.shared.leads import Lead
from dataset_creation.pipeline import prompts
from dataset_creation.pipeline.prompts import plain
from dataset_creation.schema import Development
from dataset_creation.stages.causes.dates import after_t0
from dataset_creation.stages.causes.development_proposal import alike, repeats, shown
from dataset_creation.stages.causes.work import State, Work, as_id

PROMPT = prompts.single(Path(__file__).parent / "prompts" / "event_link")
MAX_DETAIL = 400   # characters


class Linked(BaseModel):
    id: str
    reason: str = ""
    cause: str = "none"


class Answer(BaseModel):
    events: list[Linked]


def event(i: int, x: Lead) -> str:
    detail = " ".join(x.detail.split())[:MAX_DETAIL]
    return f"E{i}: {x.text.strip()}" + (f"\n    {detail}" if detail and plain(detail) != plain(x.text) else "")


def messages(w: Work) -> list[dict]:
    return PROMPT.messages(
        question=w.miss.question, outcome=w.miss.happened,
        causes="\n".join(f"C{i}: {shown(c)}" for i, c in enumerate(w.case.causes, 1)),
        events="\n".join(event(i, x) for i, x in enumerate(w.events, 1)))


def settle(w: Work, a: Answer) -> None:
    """The events linked to a cause as its developments. ``w.linked``: event id -> the id of its development, or why it is none."""
    causes = {f"C{i}": c for i, c in enumerate(w.case.causes, 1)}
    answers = {as_id(x.id): x for x in reversed(a.events)}   # an event answered twice: the first counts
    for i, x in enumerate(w.events, 1):
        said = answers.get(f"E{i}")
        c = causes.get(as_id(said.cause)) if said else None
        if c is None:
            w.linked[x.lead_id] = "no_answer" if said is None else "none" if as_id(said.cause) == "NONE" else "bad_id"
            continue
        text = x.text.strip()
        if repeats(text, w):
            w.linked[x.lead_id] = "repeats_a_cause"
            continue
        same = next((d for k in w.case.causes for d in k.developments if alike(text, d.text)), None)
        if same is None:
            same = Development(f"{c.cause_id}.D{len(c.developments) + 1}", text, "annotated", said.reason.strip(),
                               after_t0=after_t0(text, w.case.t0), lead=x.lead_id)
            c.developments.append(same)
        elif same.origin == "hypothesised":
            same.origin, same.lead = "both", x.lead_id
        else:
            w.linked[x.lead_id] = "repeats_an_event"
            continue
        w.linked[x.lead_id] = same.development_id


def run(state: State) -> None:
    todo = [w for w in state.todo if w.events]
    answers = state.link_calls.run("link", todo, messages, Answer)
    for w, a in zip(todo, answers):
        if a is None:
            w.failed += 1
        else:
            settle(w, a)
    events = [(w, x) for w in todo for x in w.events]
    became = Counter("linked" if "." in (b := w.linked.get(x.lead_id, "failed")) else b for w, x in events)
    added = [(w, d) for w in todo for c in w.case.causes for d in c.developments if d.origin == "annotated"]
    state.steps["link"] = {
        "cases_with_events": len(todo), "failed": sum(a is None for a in answers),
        "events": len(events), "key_events": sum(x.key for _, x in events), "became": dict(became.most_common()),
        "key_events_linked": sum(x.key and "." in w.linked.get(x.lead_id, "") for w, x in events),
        "annotated": len(added), "both": sum(d.origin == "both" for w in todo for c in w.case.causes for d in c.developments),
        "named_a_day_after_t0": sum(bool(d.after_t0) for _, d in added),
        "relevance_calls_added": sum(w.documents_before for w, d in added if not d.after_t0)}
