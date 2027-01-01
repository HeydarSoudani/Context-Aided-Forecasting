"""Stage reference, step judge: what the passages of the cases say was expected. One task for every
dataset; only the wording of the question, the examples and, rarely, a rule are the dataset's.

The judge reads one passage at a time and grades how far it says what the outcome is expected to be. The
scale is UMBRELA's (arXiv 2406.06519), worded for an outcome; a 3 follows the attribution principle of the
TREC RAG support evaluation (arXiv 2504.15205): the passage itself says it.

  0   another subject
  1   the same subject, but not the outcome asked about
  2   about this outcome, but no shared expectation of it: a hint, the opinion of one person or firm, or a
      report that it has already happened
  3   a shared expectation of this outcome: of most people, a market, experts or the organisation responsible,
      for the exact event, quantity and period

Only a 3 (``STATED``) can become an expectation; the others are recorded. The judge never picks y_hat or T0
(step select does, from the dated statements this step returns) and never sees y, the dataset's reasoning or
the outcome documents.

  the cases     those that need an LLM (prepare.need_llm): open after the rules, and of a dataset that asks for a majority
                (Dr-CiK) also those the rules found. The dataset words the question
                (``judge_question``, contract.py; default: the case's own)
  the passages  (step passages: ``passages``) documents of the case from ``days_before`` to ``buffer_days`` before the outcome
                was known (shared/pool/documents.py, the same for every stage): its own (of the roles ``own_roles``, never the
                outcome role) and the best --top-k of the usable articles of these days for the question (``search_query``, contract.py), without its
                outcome (shared/search_space/select.py); every one with --search-space-reduction no. Whole texts, a long one in parts
                (shared/passages.py). A case with a day of news that is not stored, or not in the search index, is not read
                (``news_missing``, ``not_indexed``): it goes on waiting, or keeps what an earlier run found
  the prompt    prompts/judge/: system.txt and user.txt for all, <dataset>.txt for the question
                (``---question---`` or ``---question_<kind>---``), the answer form (``---answer...---``,
                else answer_forms.txt by answer type), its rules, if any, and its examples
  the date      a passage is shown with its publication date, except in a dataset that fixes T0
                (Dr-CiK: most documents have the forecast date, not one of their own)
  the answer    reason (one sentence, only to read), grade and, of a 3 only, value: the expected answer

Then, without an LLM (``settle``, as soon as the passages of a case are read):
  - a 2 is recorded (``hint``) and changes nothing;
  - the value of a 3 is put in the question's form (``judge_value``, then ``values.in_form``, as step select does; one that is
    missing or cannot be is dropped, ``value_not_usable``) and the 3 becomes a dated statement (``statement``);
  - of the parts of a long document the first with a statement counts, the others are ``same_document``: a
    document has one say.
Nothing checks by code that the passage says what the judge answered: that y_hat needs two documents
(select.py) and a person's word (confirm.py) stands against a wrong 3.
An open case with a statement is found; the others stay open, and one whose best passage is a 2 is counted
as a near miss. The judge never says impossible. For a
case the rules found (Dr-CiK) nothing changes here: its statements are recorded (``Work.judge``), step
select asks that they give the y_hat of the rules too (``JUDGE_MAJORITY``).
A passage whose call failed counts as not read; the case records how many (``failed``), and one still open
is pending as ``judge_failed`` when they are more than a few (``select.unread``). When the calls keep failing the run stops (pipeline/llm_calls.py).

With --llm-backend none the passages are only counted, from what each day was stored with (copies too): no article is looked at. Once the judge ran, judge.jsonl has a row per case it read: its documents by
grade, and the passages with a grade of 2 or 3, with the answer and what came of it (report.py ``judge_row``).
"""

from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from string import Template
from typing import Literal

from pydantic import BaseModel, field_validator

from dataset_creation.external import forecast_news
from dataset_creation.shared.pool.documents import Pool
from dataset_creation.pipeline import prompts
from dataset_creation.pipeline.funnel import quartiles
from dataset_creation.pipeline.llm_calls import LLMCalls
from dataset_creation.shared.passages import Passage as BasePassage
from dataset_creation.shared.passages import best_of_each, passages_of
from dataset_creation.shared.search_space import news_index
from dataset_creation.shared.search_space.select import open_search
from dataset_creation.pipeline.state import by_grade as count_grades
from dataset_creation.schema import Case, filled
from dataset_creation.stages.reference import documents, report, values
from dataset_creation.stages.reference.contract import FOUND, OPEN, Expectation, found, still_open
from dataset_creation.stages.reference.work import State, Work
from utils import console

HERE = Path(__file__).parent / "prompts" / "judge"
Grade = Literal[0, 1, 2, 3]
HINT, STATED = 2, 3
FORMS = {name: Template(body) for name, body in prompts.sections(HERE / "answer_forms.txt").items()}
PROMPTS = prompts.variants(HERE, fills={"rules": "dataset_rules", "examples": "examples"}, required=("examples",),
                           parts=("question", "answer"), skip=("answer_forms",))


class Answer(BaseModel):
    reason: str | None = None      # first, so that the grade follows from it; only to read, no step uses it
    grade: Grade
    value: str | None = None       # of a 3: the expected answer

    @field_validator("value", mode="before")
    @classmethod
    def as_text(cls, value):
        """A model may write 335 or true where the text "335" or "Yes" is asked."""
        if isinstance(value, bool):
            return "Yes" if value else "No"
        return f"{value:.12g}" if isinstance(value, (int, float)) else value


@dataclass
class Passage(BasePassage):
    """One passage of one case, as the judge reads it, and what came of it. ``used``: statement | hint | value_not_usable |
    same_document | failed | ""."""

    case_id: str = ""
    question: str = ""
    answer_form: str = ""
    dated: bool = True             # the judge is shown the date
    value: str | None = None       # the answer's value in the question's form

    def shown(self) -> dict:
        """The passage in the row of its case (report.py ``judge_row``): where it is, and what the judge said. Its text, title and date are
        the document's. A 2 is always a hint: ``used`` is of a 3."""
        a = self.answer
        return filled({"place": self.place, "grade": a.grade, "reason": a.reason, "value": a.value,
                       "value_used": self.value if self.value != a.value else None, "used": self.used if a.grade == STATED else None})


def blind(case: Case) -> Case:
    """The case as the judge's side gets it: no y, no reasoning of the dataset, no outcome documents."""
    return replace(case, answer="", intermediate={}, docs=[d for d in case.docs if d.role != "outcome"])


def wording(prompt: prompts.Variant, w: Work, question: dict) -> tuple[str, str] | None:
    """(the question, the answer form) of a case; None when its answer type has no form."""
    fields = dict(question)
    kind = fields.pop("kind", None)
    text = prompt.part(f"question_{kind}" if kind else "question", **fields)
    own = next((n for n in ((f"answer_{kind}",) if kind else ()) + ("answer",) if n in prompt.parts), None)
    if own:
        return text, prompt.part(own, **fields)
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


def messages(state: State, p: Passage) -> list[dict]:
    return PROMPTS[state.ctx.dataset].messages(
        question=p.question, answer_form=p.answer_form, title=p.shown_title, passage=p.text,
        published=f"\nPublished: {p.date or 'unknown'}" if p.dated else "")


def passages(state: State) -> None:
    """Step passages, no LLM: what the judge will read of the cases that wait for an LLM, and the calls that makes at most."""
    hooks, waiting = state.hooks, [w for w in state.todo if w.waiting]
    counts = state.steps["passages"] = {"cases": len(waiting)}
    if not waiting:
        return
    pool = Pool(state.docs, bool(state.ctx.cfg["news"].get("use", True)))
    now, llm = [w for w in waiting if not w.held], state.ctx.cfg["llm"]
    search, asks = open_search(state.ctx), bool(llm.get("backend"))
    here, absent, no_news, no_index = {}, forecast_news.absent_days(), 0, 0
    n: Counter = Counter()
    bar = console.step_bar(len(now), "the documents the judge reads", unit="case")
    for w in now:
        first, last = documents.days_of(state, w)
        no_day = bool(pool.news and documents.missing_days(first, last, here, absent))
        unindexed = asks and not no_day and bool(search.not_indexed(first, last))
        ready = asks and not no_day and not unindexed   # else its articles are only counted: none is looked at
        if ready:
            of_days = pool.documents(w.case, first, last, roles=state.cfg["own_roles"])
            read, copies = search.select(w.case, of_days, hooks.search_query(w.case, w.asked[0]), first, last), sum(len(d.copies) for d in of_days)
            own = sum(d.source == "own" for d in of_days)
            articles, chosen, unread = len(of_days) - own, len(read) - own, 0
        else:
            read, copies = pool.own(w.case, first, last, roles=state.cfg["own_roles"]), 0
            own, articles = len(read), pool.n_articles(first, last)
            chosen = unread = search.at_most(articles)
        found = passages_of(read, Passage, case_id=w.case.case_id, question=w.asked[0], answer_form=w.asked[1], dated=hooks.fixed_t0(w.case) is None)
        w.documents = {"own": own, "articles": chosen, "articles_of_the_days": articles, **({"copies_left_out": copies} if ready else {}),
                       "passages": len(found) + unread}   # of those not looked at one each: a long article has several
        n.update(w.documents)
        no_news += no_day
        no_index += unindexed
        if ready:
            state.asked.append((w, found))
        elif asks:
            w.saved = w.earlier
        bar.update()
    bar.close()
    search.save()
    state.passages = [p for _, ps in state.asked for p in ps]
    counts.update(search=search.report(), without_passage=sum(not w.documents["passages"] for w in now), passages=n.pop("passages", 0), documents=dict(n),
                  documents_per_case=quartiles([w.documents["own"] + w.documents["articles"] for w in now]))
    if no_news:
        counts["news_missing"] = f"{no_news} cases: not every day of their news is stored, so no LLM reads them. Run this stage with internet first"
    if no_index:
        counts["not_indexed"] = f"{no_index} cases: not every day of their news is in the search index, so no LLM reads them. Run {news_index.HOW} first"
    if not asks:
        counts["llm"] = "none (--llm-backend none): these cases wait for one"
        return
    if not state.asked:
        return
    state.calls = LLMCalls(state.ctx, llm)
    counts["llm"] = {"model": state.calls.model, "cases": len(state.asked), **({"over_the_limit": len(waiting) - len(now)} if len(now) < len(waiting) else {}),
                     "calls_at_most": len(state.passages)}


def by_grade(answers) -> dict[str, int]:
    """The grades that were given, counted (``state.by_grade`` without the zeros)."""
    return {g: n for g, n in count_grades(answers).items() if n}


def _hints_only(w: Work) -> bool:
    """The best passage of the case is a hint."""
    grades = w.judge.info["grades"]
    return str(HINT) in grades and str(STATED) not in grades


def settle(state: State, w: Work, passages: list[Passage]) -> None:
    """The case's result from the answers on its passages (``Work.judge``). An open case takes it as
    its result; a case the rules found keeps theirs."""
    stated: dict[str, tuple[Passage, str]] = {}   # doc_id -> the part that counts and its value: a document has one say
    for p in passages:
        a = p.answer
        if a is None:
            p.used = "failed"
        elif a.grade < STATED:
            p.used = "hint" if a.grade == HINT else ""
        else:
            value = state.hooks.judge_value(w.case, a.value or "")
            p.value = values.in_form(value, w.case.answer, *w.framing, w.unit) if value else None
            if p.value is None or not p.date:
                p.used = "value_not_usable"
            else:   # the value as it was stated: step select puts it in the form itself
                p.used = "statement" if stated.setdefault(p.doc_id, (p, value))[0] is p else "same_document"
    best = best_of_each(passages, lambda p: -1 if p.answer is None else p.answer.grade)
    info: dict = {"documents": len(best), "passages": len(passages), "grades": by_grade(p.answer for p in best)}
    failed = sum(p.answer is None for p in passages)
    if failed:
        info["failed"] = failed   # passages not read: the case may be open for that only
    es = [Expectation(date=p.date, value=value, doc_id=p.doc_id, kind="statement") for p, value in stated.values()]
    w.judge = found(es, **info) if es else still_open(**info)
    if w.found.status == OPEN:
        w.found, w.part = w.judge, "judge"


def run(state: State) -> None:
    """The step's counts (``state.steps["judge"]``): ``read``, whether it ran, or why not; the cases (those open after the
    rules, and those the rules found); the passages; once it ran, the grades, what came of the passages (``used``), the
    open cases it found and, of those still open, the near misses (hints, nothing stated), and the cases with failed calls."""
    counts = state.steps["judge"] = {"read": "yes"}
    if state.calls is None:
        counts["read"] = "no: no case to read" if state.ctx.cfg["llm"].get("backend") or not state.steps["passages"]["cases"] else "no: --llm-backend none"
        return
    asked = state.asked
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
                    "near_miss": sum(w.found.status == OPEN and _hints_only(w) for w in open_cases)},
        cases_with_failed_calls=sum("failed" in w.judge.info for w in state.judged))
