"""Stage reference, steps 2 and 3: extract the expectations a candidate states, then verify each. Blind to y.

  extract  one LLM call per (case, candidate): the question (its options, criteria, background,
           resolution date: never the answer, never the dataset's reasoning) and the excerpt ->
           the expectations it states: value, kind, holder, quote, probability, strength.
  verify   (a) the quote must be in the excerpt (spacing, quotes, dashes and case aside; a quote
           cut with "..." must have each part of 20+ characters there): else ``quote_not_found``;
           (b) the value must fit the answer type (an option, a number, a date; ``choose.normalize``):
           else ``value_not_comparable``;
           (c) one LLM call (``verify: true``): does the passage around the quote state this value, as
           an expectation (not a result), about this question? Else ``not_stated``,
           ``not_an_expectation``, ``other_question``.

Every expectation keeps its verdict (``verdict``: ok or the reason), so candidates.jsonl shows
what was dropped and why.
"""

import re

from pydantic import BaseModel, Field

from dataset_creation.prompts import messages
from dataset_creation.schema import Case
from dataset_creation.stages.reference import choose

TYPE_NOTES = {
    "binary": "binary: one of the options",
    "mcq": "multiple choice: one of the options",
    "range": "a range: one of the options",
    "entity": "a name (person, team, organisation, place, ...)",
    "numeric": "a number",
    "timeframe": "a date (when it happens)",
    "time_series": "the direction of a time series: one of the options",
    "text": "free text",
}
VALUE_RULES = {
    "binary": "exactly one of the options",
    "mcq": "exactly one of the options",
    "range": "exactly one of the options",
    "time_series": "exactly one of the options",
    "entity": "the name",
    "numeric": "a number in the question's unit, digits only (e.g. 3.2)",
    "timeframe": "a date, YYYY-MM-DD (the last day of the period if only a month or quarter is given)",
    "text": "a short phrase",
}
MAX_FIELD = 1500


class Expectation(BaseModel):
    value: str
    kind: str = "other"
    holder: str = ""
    quote: str = ""
    probability: float | None = None
    strength: str = "clear"


class Extracted(BaseModel):
    expectations: list[Expectation] = Field(default_factory=list)


class Verdict(BaseModel):
    states_value: bool
    is_expectation: bool
    same_question: bool
    reason: str = ""


def _cut(text: str, n: int = MAX_FIELD) -> str:
    text = (text or "").strip()
    return text if len(text) <= n else text[:n] + " [...]"


def _plain(text: str) -> str:
    return re.sub(r"<[^>]+>", " ", text or "")


def question_fields(case: Case, framing: tuple[str, list[str], str]) -> dict:
    answer_type, options, note = framing
    opts = "OPTIONS: " + " | ".join(options) if options else ""
    if note:
        opts = f"{opts}\nNOTE: {note}".strip()
    return {"question": case.question.strip(), "options_block": opts,
            "answer_type_note": TYPE_NOTES.get(answer_type, answer_type),
            "value_rule": VALUE_RULES.get(answer_type, "the expected answer"),
            "criteria": _cut(_plain(case.resolution_criteria)) or "-", "background": _cut(case.background) or "-",
            "t1": case.t1 or "-"}


def extract_messages(case: Case, framing, cand) -> list[dict]:
    return messages("reference_extract", **question_fields(case, framing), doc_date=cand.date or "undated",
                    title=cand.title or "-", text=cand.excerpt)


# ── the quote ───────────────────────────────────────────────────────────────

_TRANS = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-",
                        "\u00a0": " ", "\u200b": "", "\u200c": "", "\u200d": "", "\u2060": ""})


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").translate(_TRANS)).strip().lower()


def find_quote(quote: str, text: str) -> int:
    """Where the quote is in the text (its normalised form), else -1."""
    q, t = norm(quote).strip(" .\"'"), norm(text)
    if len(q) < 8:
        return -1
    if q in t:
        return t.index(q)
    parts = [p.strip(" .\"'") for p in re.split(r"\.\.\.|…|\[\.\.\.\]", q)]
    parts = [p for p in parts if p]
    if parts and all(len(p) >= 20 and p in t for p in parts):
        return t.index(parts[0])
    return -1


def passage(text: str, at: int, quote: str, around: int = 500) -> str:
    t = norm(text)
    return t[max(0, at - around): at + len(norm(quote)) + around]


def verify_messages(case: Case, framing, cand, e: dict) -> list[dict]:
    f = question_fields(case, framing)
    return messages("reference_verify", question=f["question"], options_block=f["options_block"],
                    value=e["value"], holder=e.get("holder") or "-", doc_date=cand.date or "undated",
                    passage=passage(cand.excerpt, e["_at"], e["quote"]))


def check(case: Case, framing, cand, e: Expectation) -> dict:
    """The string checks (a) and (b); returns the expectation as a dict with its verdict so far."""
    answer_type, options, _ = framing
    d = e.model_dump()
    d["value"] = (d["value"] or "").strip()
    d["_at"] = find_quote(e.quote, cand.excerpt)
    d["normalized"] = choose.normalize(d["value"], answer_type, options)
    d["verdict"] = ("quote_not_found" if d["_at"] < 0 else
                    "value_not_comparable" if d["normalized"] is None else "pending")
    return d


def apply_verdict(d: dict, v: Verdict | None) -> None:
    if v is None:
        d["verdict"] = "verify_failed"
    elif not v.states_value:
        d["verdict"] = "not_stated"
    elif not v.is_expectation:
        d["verdict"] = "not_an_expectation"
    elif not v.same_question:
        d["verdict"] = "other_question"
    else:
        d["verdict"] = "ok"
    if v is not None:
        d["verify_reason"] = v.reason
