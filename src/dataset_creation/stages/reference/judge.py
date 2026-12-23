"""Stage reference, step judge: what the passages of the cases say was expected. One task for every
dataset; only the wording of the target and a few rules and examples are the dataset's.

The judge reads one passage at a time and answers a closed question: does it state what someone
expected the target to be? It never picks y_hat or T0 (step select does, from the dated statements this
step returns) and never sees y, the dataset's reasoning or the outcome documents.

  the cases     every case the rules did not call impossible, for which the dataset words a target
                (``judge_target``, contract.py; default: the question): the open ones, and those the
                rules found
  the passages  the case's candidate documents (candidates.py: its own and the selected articles,
                dated before the outcome was known, with an expectation word, that the dataset
                reads for the case: ``judge_reads``)
  the prompt    prompts/judge/: system.txt and user.txt for all, <dataset>.txt for the target
                (``---target---`` or ``---target_<kind>---``), the answer form (``---answer...---``, else
                answer_forms.txt by answer type), its rules and its examples
  the answer    reason, label (``Label``), value, quote

Then, without an LLM (``settle``, as soon as the passages of a case are read):
  - an EXPECTS or NO_REPORTS_OUTCOME answer whose quote is not in the passage is dropped
    (``quote_not_in_passage``);
  - the value of an EXPECTS answer is put in the question's form (``judge_value``; one that cannot be
    is dropped, ``value_not_usable``) and becomes a dated statement;
  - the earliest passage that reports the outcome moves the day the outcome was known to its date
    (not for a dataset that fixes T0), and later statements are dropped
    (``after_outcome_reported``).
An open case with a statement is found; the others stay open. The judge never says impossible. For a
case the rules found nothing changes: its statements are only recorded (``Work.judge``), and step select
compares what they say, day by day, with what the rules say (``select.versus``): the measure of the judge.
A passage whose call failed counts as not read; the case records how many (``failed``).

The passages are prepared, and written by step write, also with --llm-backend none (passages.jsonl: the
text, once); with it, judged.jsonl has the answer on every passage and what came of it, by passage id.
The target and the answer form are the case's (``Work.asked``; reference.jsonl, ``judge``).
"""

import re
from collections import Counter
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from string import Template
from typing import Literal

from pydantic import BaseModel

from dataset_creation.pipeline import prompts
from dataset_creation.pipeline.llm_calls import LLMCalls
from dataset_creation.schema import Case
from dataset_creation.stages.reference import candidates, report
from dataset_creation.stages.reference.contract import IMPOSSIBLE, OPEN, Expectation, found, still_open
from dataset_creation.stages.reference.work import State, Work
from utils import console

HERE = Path(__file__).parent / "prompts" / "judge"
Label = Literal["EXPECTS", "NO_REPORTS_OUTCOME", "NO_OTHER_TARGET", "NO_EXPECTATION"]
EXPECTS, OUTCOME = "EXPECTS", "NO_REPORTS_OUTCOME"
FORMS = {name: Template(body) for name, body in prompts.sections(HERE / "answer_forms.txt").items()}
PROMPTS = prompts.variants(HERE, fills={"rules": "dataset_rules", "examples": "examples"}, required=("examples",),
                           parts=("target", "answer"), skip=("answer_forms",))


class Answer(BaseModel):
    reason: str = ""
    label: Label
    value: str | None = None
    quote: str | None = None


@dataclass
class Passage:
    """One passage of one case, as the judge reads it, and what came of it."""

    id: str                        # "<case_id>|<doc_id>"
    case_id: str
    doc_id: str
    date: str | None
    source: str                    # own | corpus
    role: str
    title: str
    text: str
    target: str
    answer_form: str
    answer: Answer | None = None
    value: str | None = None       # the answer's value in the question's form
    used: str = ""                 # statement | outcome | after_outcome_reported | quote_not_in_passage | value_not_usable | failed | ""

    def shown(self) -> dict:
        """passages.jsonl: the passage as it was read. Its target and answer form are its case's
        (reference.jsonl, ``judge``)."""
        return {"passage": self.id, "case_id": self.case_id, "doc_id": self.doc_id, "date": self.date,
                "source": self.source, "role": self.role, "title": self.title, "text": self.text}


def blind(case: Case) -> Case:
    """The case as the judge's side gets it: no y, no reasoning of the dataset, no outcome documents."""
    return replace(case, answer="", intermediate={}, docs=[d for d in case.docs if d.role != "outcome"])


def wording(prompt: prompts.Variant, w: Work, target: dict) -> tuple[str, str] | None:
    """(the target, the answer form) of a case; None when its answer type has no form."""
    values = dict(target)
    kind = values.pop("kind", None)
    text = prompt.part(f"target_{kind}" if kind else "target", **values)
    own = next((n for n in ((f"answer_{kind}",) if kind else ()) + ("answer",) if n in prompt.parts), None)
    if own:
        return text, prompt.part(own, **values)
    form = FORMS.get(w.answer_type)
    return None if form is None else (text, form.substitute(options=", ".join(w.framing[1])).strip())


def _plain(text: str) -> str:
    text = (text or "").translate(str.maketrans("‘’“”–—", "''\"\"--"))
    return re.sub(r"\s+", " ", text).strip(" .…\"'").lower()


def quoted(quote: str | None, text: str) -> bool:
    """Is the quote in the passage? Case, spaces and the kind of quotation marks aside."""
    q = _plain(quote or "")
    return bool(q) and q in _plain(text)


def prepare(state: State) -> list[tuple[Work, list[Passage]]]:
    """The cases with a target (not those the rules call impossible), each with its passages."""
    hooks, prompt = state.hooks, PROMPTS[state.ctx.dataset]
    asked = []
    for w in (w for w in state.todo if w.found.status != IMPOSSIBLE):
        target = hooks.judge_target(blind(w.case))
        said = wording(prompt, w, target) if target is not None else None
        if said:
            asked.append((w, said))
    known = {w.case.case_id: w.known for w, _ in asked}
    picked, state.candidates = candidates.gather([blind(w.case) for w, _ in asked], state.docs, state.cfg, hooks,
                                                 state.selected, known)
    out = []
    for w, (target, form) in asked:
        cid, w.asked = w.case.case_id, (target, form)
        out.append((w, [Passage(f"{cid}|{c.doc_id}", cid, c.doc_id, c.date, c.source, c.role, c.title, c.excerpt, target, form)
                        for c in picked[cid]]))
    return out


def settle(state: State, w: Work, passages: list[Passage]) -> None:
    """The case's result from the answers on its passages (``Work.judge``). An open case takes it as
    its result; a case the rules found keeps theirs."""
    hooks, case = state.hooks, w.case
    stated, reported = [], []
    for p in passages:
        a = p.answer
        if a is None:
            p.used = "failed"
        elif a.label in (EXPECTS, OUTCOME) and not quoted(a.quote, p.text):
            p.used = "quote_not_in_passage"
        elif a.label == OUTCOME:
            p.used = "outcome"
            reported.append(p.date)
        elif a.label == EXPECTS:
            p.value = hooks.judge_value(case, a.value or "")
            if not p.value or not p.date:
                p.used = "value_not_usable"
            else:
                p.used = "statement"
                stated.append(Expectation(date=p.date, value=p.value, source=p.source, doc_id=p.doc_id, kind="statement",
                                          quote=(a.quote or "").strip()))
    info: dict = {"passages": len(passages), "labels": dict(Counter(p.answer.label for p in passages if p.answer))}
    failed = sum(p.answer is None for p in passages)
    if failed:
        info["failed"] = failed   # passages not read: the case may be open for that only
    first = min((d for d in reported if d), default=None)
    if first and hooks.fixed_t0(case) is None:
        info["outcome_reported_from"] = first
        # one wrong label moves the day for the whole case: how far from the dataset's day is recorded
        info["outcome_reported_days_before_known"] = (date.fromisoformat(w.known) - date.fromisoformat(first)).days
        stated = [e for e in stated if e.date < first]
        for p in passages:
            if p.used == "statement" and p.date >= first:
                p.used = "after_outcome_reported"
    w.judge = found(stated, **info) if stated else still_open(**info)
    by_rules = w.found.status != OPEN
    if not by_rules:
        w.found, w.part = w.judge, "judge"
        w.known = min(w.known, info.get("outcome_reported_from") or w.known)
    show(w, passages, by_rules)


def show(w: Work, passages: list[Passage], by_rules: bool) -> None:
    """The case as the judge left it, one line per passage (not with --quiet)."""
    if console.QUIET:
        return
    info = w.judge.info
    console.detail(f"{w.case.case_id}  {console.clip(passages[0].target if passages else w.case.question, 110)}")
    for p in sorted(passages, key=lambda p: p.date or ""):
        a = p.answer
        said = "no answer" if a is None else f"{a.label:<18} " + (
            f"{console.clip(a.value or '', 30)}  \"{console.clip(a.quote or '', 90)}\"" if a.label in (EXPECTS, OUTCOME)
            else console.clip(a.reason, 120))
        console.detail(f"  {p.date or 'undated':<10} {p.source:<6} {said}" + (f"  -> {p.used}" if p.used else ""))
    console.detail(f"  => {len(w.judge.expectations)} statements"
                   + (f", outcome reported from {info['outcome_reported_from']}" if "outcome_reported_from" in info else "")
                   + ("; the rules found this case: recorded only" if by_rules else f"; {w.judge.status}"))


def run(state: State) -> None:
    ctx = state.ctx
    todo = [w for w in state.todo if w.found.status != IMPOSSIBLE]
    n_open = sum(w.found.status == OPEN for w in todo)
    if ctx.dataset not in PROMPTS:
        console.line(ctx.dataset, f"this dataset has no judge prompt ({HERE.name}/{ctx.dataset}.txt): {n_open:,} cases stay open")
        return
    if not todo:
        console.line(ctx.dataset, "no cases to read")
        return
    asked = prepare(state)
    state.passages = [p for _, ps in asked for p in ps]
    asked_open = sum(w.found.status == OPEN for w, _ in asked)
    summary = (f"{len(asked):,} cases with a target ({asked_open:,} of {n_open:,} open, {len(asked) - asked_open:,} the rules found), "
               f"{len(state.passages):,} passages to read")
    state.judge_report = {"open": n_open, "asked": len(asked), "asked_open": asked_open, "passages": len(state.passages),
                          "cases_without_passage": sum(not ps for _, ps in asked), "candidates": state.candidates}
    if not ctx.cfg["llm"].get("backend"):
        console.line(ctx.dataset, f"{summary}; not run (--llm-backend none)")
        return
    console.line(ctx.dataset, summary)
    prompt = PROMPTS[ctx.dataset]
    state.calls = LLMCalls(ctx, ctx.cfg["llm"])
    open_cases = [w for w, _ in asked if w.found.status == OPEN]
    case_of = [(w, ps) for w, ps in asked for _ in ps]   # by passage
    left = {w.case.case_id: len(ps) for w, ps in asked}
    labels: Counter = Counter()

    def read(i: int, answer: Answer | None) -> str:
        """A passage is read; its case is settled when it was the last one."""
        w, ps = case_of[i]
        state.passages[i].answer = answer
        labels[answer.label if answer else "failed"] += 1
        left[w.case.case_id] -= 1
        if not left[w.case.case_id]:
            settle(state, w, ps)
        return ", ".join(f"{k} {v}" for k, v in labels.most_common())

    state.calls.run("judge", state.passages, lambda p: prompt.messages(
        target=p.target, answer_form=p.answer_form, date=p.date or "undated", title=p.title or "(no title)", passage=p.text),
        Answer, on_done=read)
    for w, ps in asked:
        if not ps:
            settle(state, w, ps)
    state.judged = [w for w, _ in asked]
    state.by_judge = report.tally(w.found for w in open_cases)
    state.judge_report.update(
        labels=dict(Counter(p.answer.label for p in state.passages if p.answer).most_common()),
        used=dict(Counter(p.used for p in state.passages).most_common()),
        outcome_reported=sum("outcome_reported_from" in w.judge.info for w in state.judged),
        cases_with_failed_calls=sum("failed" in w.judge.info for w in state.judged))
    console.line(ctx.dataset, f"open cases: {report.describe(state.by_judge)}; labels {state.judge_report['labels']}; LLM {state.calls.counts}")


def rows(passages: list[Passage]) -> list[dict]:
    """judged.jsonl: the judge's answer on every passage and what came of it (the passage itself:
    passages.jsonl, by ``passage``)."""
    return [{"passage": p.id, **(p.answer.model_dump() if p.answer else {"label": None}), "value_used": p.value, "used": p.used}
            for p in passages]
