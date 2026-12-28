"""Stage relevance: what the steps hand to each other. A ``Work`` is one case on its way through them, a
``State`` the run of one dataset."""

from dataclasses import dataclass, field

from dataset_creation.pipeline.llm_calls import LLMCalls
from dataset_creation.pipeline.state import StageState
from dataset_creation.schema import Case, Cause, Target


@dataclass
class Pair:
    """One document to judge against one target."""

    target: Target
    doc_id: str
    date: str | None               # None: available by design
    source: str                    # own (the dataset's document of the case) | corpus (forecast-news)
    title: str = ""
    text: str = ""                 # the excerpt the judge reads
    answer: object = None          # judge.Answer; None: the call failed
    used: str = ""                 # gold | quote_missing | failed | "" (a grade below 3)
    copies: list[str] = field(default_factory=list)   # other documents of the case with this text, in the window


@dataclass
class Work:
    case: Case
    pairs: list[Pair] = field(default_factory=list)

    @property
    def failed(self) -> int:
        return sum(p.used == "failed" for p in self.pairs)

    def gold(self, target_id: str) -> list[str]:
        return [p.doc_id for p in self.pairs if p.used == "gold" and p.target.target_id == target_id]

    @property
    def gold_copies(self) -> dict[str, list[str]]:
        """gold document -> its copies, which report the same and were not judged."""
        return {p.doc_id: p.copies for p in self.pairs if p.used == "gold" and p.copies}

    @property
    def pre_t0(self) -> str:
        """What was found before T0: gold | no_gold_passage | no_target (nothing to look for)."""
        if not self.case.targets():
            return "no_target"
        return "gold" if any(p.used == "gold" for p in self.pairs) else "no_gold_passage"

    def evidence(self, cause: Cause) -> dict:
        """What was found before T0 of one cause: {"pre_t0": gold | no_gold_passage | no_document (the case has
        none in the window) | no_target | judge_failed (none found, but calls on it failed), and

          "by"          of gold, the strongest: cause (a document reports the cause itself) | hypothesised (it
                        reports only a development)
          "best_grade"  of no_gold_passage: the best grade a document got (3: its quote was not in the text)}."""
        origins = {t.target_id: "cause" if t.target_id == cause.cause_id else t.origin for t in cause.targets()}
        if not origins:
            return {"pre_t0": "no_target"}
        found = {origins[i] for i in origins if self.gold(i)}
        if found:
            return {"pre_t0": "gold", "by": next(o for o in ("cause", "hypothesised") if o in found)}
        pairs = [p for p in self.pairs if p.target.target_id in origins]
        if not pairs:
            return {"pre_t0": "no_document"}
        if any(p.used == "failed" for p in pairs):
            return {"pre_t0": "judge_failed"}
        return {"pre_t0": "no_gold_passage", "best_grade": max(p.answer.grade for p in pairs)}

    @property
    def coverage(self) -> str:
        """How many of the causes have evidence before T0: all | some | none; "unsettled" when failed calls leave one open."""
        found = [self.evidence(c)["pre_t0"] for c in self.case.causes]
        if "judge_failed" in found:
            return "unsettled"
        n = found.count("gold")
        return "none" if n == 0 else "all" if n == len(found) else "some"


@dataclass
class State(StageState):
    works: list[Work]              # one per eligible case
    calls: LLMCalls | None = None  # step judge
