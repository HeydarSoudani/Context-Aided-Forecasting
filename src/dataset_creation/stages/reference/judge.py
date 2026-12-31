"""Stage reference, step judge: what the passages of the cases say was expected. One task for every
dataset; only the wording of the question, the examples and, rarely, a rule are the dataset's.

The judge reads one passage at a time and grades how far it gives an answer to the case's question, as a
fact or as what is expected. The scale is UMBRELA's (arXiv 2406.06519), worded for an outcome; a 3
follows the attribution principle of the TREC RAG support evaluation (arXiv 2504.15205): the passage
itself says it.

  0 unrelated   another subject
  1 related     the same subject, but nothing about the outcome asked about
  2 hint        bears on this outcome, but leaves the answer open
  3 stated      says what this outcome is, or is expected or planned to be: the quote, with the title and
                the date, gives the answer for the exact event, quantity and period, with no further assumption

Only a 3 (``STATED``) can become an expectation or report the outcome; the others are recorded. It never picks y_hat or T0 (step select does, from
the dated statements this step returns) and never sees y, the dataset's reasoning or the outcome
documents.

  the cases     those that need an LLM (prepare.need_llm): open after the rules, and of a dataset that asks for a majority
                (Dr-CiK) also those the rules found; without those step filter took out. The dataset words the question
                (``judge_question``, contract.py; default: the case's own)
  the passages  (step passages: ``passages``) the case's candidate documents (candidates.py: its own and the articles of step search,
                dated before the outcome was known, with an expectation word, that the dataset
                reads for the case: ``judge_reads``)
  the prompt    prompts/judge/: system.txt and user.txt for all, <dataset>.txt for the question
                (``---question---`` or ``---question_<kind>---``), the answer form (``---answer...---``,
                else answer_forms.txt by answer type), its rules, if any, and its examples
  the date      a passage is shown with its publication date, except in a dataset that fixes T0
                (Dr-CiK: most documents have the forecast date, not one of their own)
  the answer    the same six keys for every grade, null where one does not apply: reason (one sentence:
                is what the passage speaks about what is asked? only to read), quote (of a 2 or a 3),
                grade and, of a 3 only, value, stated_as (``expected``: an expectation; ``fact``: it
                had already happened when the passage was published) and, of an expectation, held_by: whose it is

Then, without an LLM (``settle``, as soon as the passages of a case are read):
  - a 2 is recorded (``hint``) and changes nothing;
  - a 3 whose quote is not in the passage or its title is dropped (``quote_not_in_passage``), and one that
    does not say whether it is expected or a fact (``stated_as_missing``);
  - the opinion of one person or firm is no prevailing expectation: recorded (``single_opinion``) and not used; nor is one that
    does not say whose it is (``held_by_missing``). Not for a dataset that fixes T0: whose forecast it is does not matter
    in the made-up world of Dr-CiK;
  - the value of an expected answer is put in the question's form (``judge_value``; one that cannot be
    is dropped, ``value_not_usable``) and becomes a dated statement;
  - a passage that states the answer as a fact, but cannot be about this outcome, is about an earlier
    event or an interim state and changes nothing: dated before the first day the outcome can be
    reported (the dataset's ``earliest_outcome``: ``before_outcome_possible``) or, when it has no such
    day, more than ``outcome_max_days_before`` days before the outcome was known
    (``too_early_to_be_outcome``); or its value is clearly not y (``fact_is_not_y``, ``is_not_y``: a
    value that cannot be read, or a name that may be y's, counts as y; not for a dataset that fixes T0);
  - any other passage that states the answer as a fact reports the outcome (``outcome``): the earliest one
    moves the day the outcome was known to its date (not for a dataset that fixes T0), and later
    statements are dropped (``after_outcome_reported``).
An open case with a statement is found; the others stay open, and one whose best passage is a 2 is a
``near_miss``. The judge never says impossible. For a
case the rules found (Dr-CiK) nothing changes here: its statements are recorded (``Work.judge``), step
select asks that most of them say what the rules do (``JUDGE_MAJORITY``) and
compares the two (``select.versus``).
A passage whose call failed counts as not read; the case records how many (``failed``), and one still open
is excluded as ``judge_failed``. When the calls keep failing the run stops (pipeline/llm_calls.py).

The passages are prepared, and written by step write, also with --llm-backend none: each in the file of
its case (cases/<case>.json), with the judge's answer and what came of it once it ran. The question and
the answer form are the case's (``Work.asked``), written once at the top of that file.
"""

from collections import Counter
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from string import Template
from typing import Literal

from pydantic import BaseModel, field_validator

from dataset_creation.shared.pool.documents import Pool
from dataset_creation.shared.pool.store import Articles
from dataset_creation.shared.leads import EXPECTATION, leads_of
from dataset_creation.pipeline import prompts
from dataset_creation.pipeline.llm_calls import LLMCalls
from dataset_creation.shared.passages import Passage as BasePassage
from dataset_creation.pipeline.state import by_grade as count_grades
from dataset_creation.schema import Case
from dataset_creation.stages.reference import candidates, report, select, values
from dataset_creation.stages.reference.contract import FOUND, IMPOSSIBLE, OPEN, Expectation, Hooks, found, still_open
from dataset_creation.stages.reference.work import State, Work
from utils.normalize import shift

HERE = Path(__file__).parent / "prompts" / "judge"
Grade = Literal[0, 1, 2, 3]
HINT, STATED = 2, 3
FACT = "fact"
SINGLE = "single"
FORMS = {name: Template(body) for name, body in prompts.sections(HERE / "answer_forms.txt").items()}
PROMPTS = prompts.variants(HERE, fills={"rules": "dataset_rules", "examples": "examples"}, required=("examples",),
                           parts=("question", "answer"), skip=("answer_forms",))


class Answer(BaseModel):
    reason: str | None = None      # first, so that the grade follows from it; only to read, nothing uses it
    quote: str | None = None
    grade: Grade
    value: str | None = None
    stated_as: Literal["expected", "fact"] | None = None
    held_by: Literal["market", "group", "official", "general", "single"] | None = None   # of an expected answer

    @field_validator("value", mode="before")
    @classmethod
    def as_text(cls, value):
        """A model may write 335 or true where the text "335" or "Yes" is asked."""
        if isinstance(value, bool):
            return "Yes" if value else "No"
        return f"{value:.12g}" if isinstance(value, (int, float)) else value


@dataclass
class Passage(BasePassage):
    """One passage of one case, as the judge reads it, and what came of it. ``used``: statement | hint | outcome |
    before_outcome_possible | too_early_to_be_outcome | fact_is_not_y | after_outcome_reported | quote_not_in_passage |
    stated_as_missing | held_by_missing | single_opinion | value_not_usable | failed | ""."""

    case_id: str = ""
    question: str = ""
    answer_form: str = ""
    dated: bool = True             # the judge is shown the date
    value: str | None = None       # the answer's value in the question's form

    def shown(self, ran: bool) -> dict:
        """The passage in the file of its case: as it was read and, when the judge ran (``ran``), its
        answer, the value in the question's form (``value_used``) and what came of it (``used``; None:
        nothing). The text comes last: the answer is read first."""
        answer = None
        if ran:
            answer = {**(self.answer.model_dump() if self.answer else {"grade": None}),
                      "value_used": self.value, "used": self.used or None}
        return {"doc_id": self.doc_id, "date": self.date, "source": self.source, "role": self.role,
                "title": self.title, "answer": answer, "text": self.text}


def blind(case: Case) -> Case:
    """The case as the judge's side gets it: no y, no reasoning of the dataset, no outcome documents."""
    return replace(case, answer="", intermediate={}, docs=[d for d in case.docs if d.role != "outcome"])


def wording(prompt: prompts.Variant, w: Work, question: dict) -> tuple[str, str] | None:
    """(the question, the answer form) of a case; None when its answer type has no form."""
    values = dict(question)
    kind = values.pop("kind", None)
    text = prompt.part(f"question_{kind}" if kind else "question", **values)
    own = next((n for n in ((f"answer_{kind}",) if kind else ()) + ("answer",) if n in prompt.parts), None)
    if own:
        return text, prompt.part(own, **values)
    form = FORMS.get(w.answer_type)
    return None if form is None else (text, form.substitute(options=", ".join(w.framing[1])).strip())


def model_of(llm: dict) -> str:
    """The model's name, as the cache of the calls has it."""
    return (llm.get("model") or "").removeprefix("vllm/")


def question_of(state: State, w: Work) -> tuple[str, str] | None:
    """(the question, the answer form) the case is read for; None when the judge is not asked about it."""
    prompt = PROMPTS.get(state.ctx.dataset)
    question = state.hooks.judge_question(blind(w.case)) if prompt else None
    return None if question is None else wording(prompt, w, question)


def reworded(state: State, w: Work) -> str | None:
    """The question in the words of the dataset's prompt, when these are not the case's own (ReFoRM: the figure instead of a
    range of its change). Articles are looked for with it."""
    return w.asked[0] if state.hooks.judge_question is not Hooks.judge_question else None


def messages(state: State, p: Passage) -> list[dict]:
    return PROMPTS[state.ctx.dataset].messages(
        question=p.question, answer_form=p.answer_form, title=p.shown_title, passage=p.text,
        published=f"\nPublished: {p.date or 'unknown'}" if p.dated else "")


def passages(state: State) -> None:
    """Step passages, no LLM: what the judge will read of the cases that wait for an LLM, and the calls that makes at most."""
    hooks, asked = state.hooks, [w for w in state.todo if w.waiting]
    counts = state.steps["passages"] = {"cases": len(asked)}
    if not asked:
        return
    known = {w.case.case_id: w.known for w in asked}
    # which documents to read first, from the annotations: used by code only, the judge is not told
    leads = {w.case.case_id: leads_of(w.case, EXPECTATION) for w in asked}
    words = {w.case.case_id: q for w in asked if (q := reworded(state, w))}
    with Pool([w.case for w in asked], state.docs, state.articles or Articles()) as pool:
        picked, found = candidates.gather([blind(w.case) for w in asked], pool, state.cfg, hooks, known, leads, words)
    for w in asked:
        cid, dated = w.case.case_id, hooks.fixed_t0(w.case) is None
        state.asked.append((w, [Passage(**vars(p), case_id=cid, question=w.asked[0], answer_form=w.asked[1], dated=dated) for p in picked[cid]]))
    state.passages = [p for _, ps in state.asked for p in ps]
    counts.update(without_passage=sum(not ps for _, ps in state.asked), passages=len(state.passages), candidates=found)
    llm = state.ctx.cfg["llm"]
    if not llm.get("backend"):
        counts["llm"] = "none (--llm-backend none): these cases wait for one"
        return
    now = [(w, ps) for w, ps in state.asked if not w.held]
    if not now:
        return
    state.calls = LLMCalls(state.ctx, llm)
    to_read = [p for _, ps in now for p in ps]
    cached = sum(state.calls.key("judge", messages(state, p), Answer) in state.calls.cache for p in to_read)
    counts["llm"] = {"model": state.calls.model, "cases": len(now), **({"over_the_limit": len(asked) - len(now)} if len(now) < len(asked) else {}),
                     "calls_of_the_filter": len(now) if hooks.QUESTION_FILTER else 0, "calls_of_the_judge_at_most": len(to_read), "of_them_cached": cached}


def by_grade(answers) -> dict[str, int]:
    """The grades that were given, counted (``state.by_grade`` without the zeros)."""
    return {g: n for g, n in count_grades(answers).items() if n}


def too_old(day: str | None, earliest: str | None, known: str, most: int | None) -> str | None:
    """Why a fact of ``day`` cannot be the outcome of the question (None: it can)."""
    if day and earliest:
        return "before_outcome_possible" if day < earliest else None
    if day and most is not None and day < shift(known, -int(most)):
        return "too_early_to_be_outcome"
    return None


FACT_TOLERANCE = 0.05   # a reported number this near y is y as an article rounds it


def is_not_y(state: State, w: Work, value: str | None) -> bool:
    """Is a value stated as a fact (in the question's form) clearly another one than y? No LLM sees y."""
    if not value:
        return False
    e = Expectation(date=w.known, value=value, source="", doc_id="")
    if not select.comparable([e], w.case.answer, *w.framing, w.unit):
        return False
    if w.answer_type == "entity":
        return values.names(w.y, e.value) == values.DIFFERENT
    cfg = {**state.cfg, "min_surprise": max(FACT_TOLERANCE, state.cfg.get("min_surprise") or 0)}
    return values.compare(w.y, e.value, w.answer_type, cfg)[0] is not None


def settle(state: State, w: Work, passages: list[Passage]) -> None:
    """The case's result from the answers on its passages (``Work.judge``). An open case takes it as
    its result; a case the rules found keeps theirs."""
    hooks, case = state.hooks, w.case
    earliest, fixed = hooks.earliest_outcome(case), hooks.fixed_t0(case) is not None
    stated, reported = [], []
    for p in passages:
        a = p.answer
        if a is None:
            p.used = "failed"
        elif a.grade < STATED:
            p.used = "hint" if a.grade == HINT else ""
        elif not p.has(a.quote):
            p.used = "quote_not_in_passage"
        elif a.stated_as is None:
            p.used = "stated_as_missing"
        elif a.stated_as == FACT:
            p.value = hooks.judge_value(case, a.value or "")
            p.used = too_old(p.date, earliest, w.known, state.cfg.get("outcome_max_days_before")) or (
                "fact_is_not_y" if not fixed and is_not_y(state, w, p.value) else "outcome")
            if p.used == "outcome":
                reported.append(p.date)
        else:
            p.value = hooks.judge_value(case, a.value or "")
            if not p.value or not p.date:
                p.used = "value_not_usable"
            elif a.held_by is None and not fixed:
                p.used = "held_by_missing"
            elif a.held_by == SINGLE and not fixed:
                p.used = "single_opinion"
            else:
                p.used = "statement"
                stated.append(Expectation(date=p.date, value=p.value, source=p.source, doc_id=p.doc_id, kind="statement", holder=a.held_by or "",
                                          quote=(a.quote or "").strip()))
    info: dict = {"passages": len(passages), "grades": by_grade(p.answer for p in passages)}
    failed = sum(p.answer is None for p in passages)
    if failed:
        info["failed"] = failed   # passages not read: the case may be open for that only
    first = min((d for d in reported if d), default=None)
    if first and not fixed:
        info["outcome_reported_from"] = first
        # one wrong label moves the day for the whole case: how far from the dataset's day is recorded
        info["outcome_reported_days_before_known"] = (date.fromisoformat(w.known) - date.fromisoformat(first)).days
        stated = [e for e in stated if e.date < first]
        for p in passages:
            if p.used == "statement" and p.date >= first:
                p.used = "after_outcome_reported"
    single = sum(p.used == "single_opinion" for p in passages)
    if single:
        info["single_opinions"] = single   # recorded, never y_hat
    if max((p.answer.grade for p in passages if p.answer), default=0) == HINT:
        info["near_miss"] = True   # hints, and nothing stated
    w.judge = found(stated, **info) if stated else still_open(**info)
    if w.found.status == OPEN:
        w.found, w.part = w.judge, "judge"
        w.known = min(w.known, info.get("outcome_reported_from") or w.known)


def run(state: State) -> None:
    """The step's counts (``state.steps["judge"]``): ``read``, whether it ran, or why not; the cases (those open after the
    rules, and those the rules found); the passages; once it ran, the grades, what came of the passages (``used``), the
    open cases it found and, of those still open, the near misses (hints, nothing stated), and the cases with an outcome
    reported early or with failed calls."""
    counts = state.steps["judge"] = {"read": "yes"}
    if state.calls is None:
        counts["read"] = "no: no case to read" if state.ctx.cfg["llm"].get("backend") or not state.asked else "no: --llm-backend none"
        return
    asked = [(w, ps) for w, ps in state.asked if not w.held and w.found.status != IMPOSSIBLE]   # not those the filter took out
    open_cases = [w for w, _ in asked if w.found.status == OPEN]
    passages = [p for _, ps in asked for p in ps]
    counts.update(cases={"open": len(open_cases), "found_by_rules": len(asked) - len(open_cases)}, passages=len(passages))
    case_of = [(w, ps) for w, ps in asked for _ in ps]   # by passage
    left = {w.case.case_id: len(ps) for w, ps in asked}
    grades: Counter = Counter()

    def read(i: int, answer: Answer | None) -> str:
        """A passage is read; its case is settled when it was the last one."""
        w, ps = case_of[i]
        passages[i].answer = answer
        grades[f"grade {answer.grade}" if answer else "failed"] += 1
        left[w.case.case_id] -= 1
        if not left[w.case.case_id]:
            settle(state, w, ps)
        return ", ".join(f"{k} {v}" for k, v in sorted(grades.items(), reverse=True))

    state.calls.run("judge", passages, lambda p: messages(state, p), Answer, on_done=read)
    for w, ps in asked:
        w.llm = state.calls.model
        if not ps:
            settle(state, w, ps)
    state.judged = [w for w, _ in asked]
    by_judge = report.tally(w.found for w in open_cases)
    counts.update(
        grades=by_grade(p.answer for p in passages),
        used=dict(Counter(p.used or "nothing" for p in passages).most_common()),
        open_cases={"found": by_judge[FOUND], "still_open": by_judge[OPEN],
                    "near_miss": sum(w.found.status == OPEN and "near_miss" in w.found.info for w in open_cases)},
        cases_with_outcome_reported=sum("outcome_reported_from" in w.judge.info for w in state.judged),
        cases_with_failed_calls=sum("failed" in w.judge.info for w in state.judged))
