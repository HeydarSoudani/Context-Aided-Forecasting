"""What a stage gets: its dataset, config, paths, and the cases of the stage before it.

Stage questions writes the cases (cases.jsonl). A later stage never writes
a case again: it writes one row per case it worked on, with what it decided (<stage>.jsonl,
``write_rows``; stage reference those of its excluded and pending cases in files of their own, ``paths.row_files``), and ``read_input`` gives the next stage the cases of questions with those rows laid over
them (``apply(case, row)`` of the stage that wrote them). A case that cannot continue to Task 2, or not yet, is
marked with ``exclude`` (``Case.status``: excluded or pending) and stays a Task-1 case; the next stage works on
``eligible`` cases only. When a stage that ran again takes a case out, the row a later stage wrote about it
before is not used. A stage before this one that worked on files that have changed since is named in a warning.

A stage that runs per dataset can be run a few cases at a time: ``--limit N`` takes the next N cases it has not
done yet (no row of theirs in its file), in the order of questions, and adds them to what is done; without
--limit it takes all that are left, with ``--limit 0`` none. The run works on the done cases again with
the new ones and writes its files whole, so they always describe every case done so far, by one version
of the code; the LLM answers of the done cases come from the cache. A stage reads only the cases the
stage before has finished. To start a stage over, delete its folder of the dataset.

A case can be done but unfinished (``unfinished``): it waits for an LLM, or some of its LLM calls failed (stage reference). A run with
an LLM takes those that wait first, then new ones, then those with failed calls (some fail every time: they must not keep the
others from their turn), and ``--limit`` counts them all; the unfinished ones over it are ``on_hold``: they come along, so
that their rows stay, and no LLM is asked about them. For a run without an LLM they are done.
"""

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from dataset_creation import registry
from dataset_creation.pipeline import funnel
from dataset_creation.pipeline.funnel import StageResult
from dataset_creation.pipeline.paths import DatasetPaths, outside_news_file
from dataset_creation.schema import KEPT, PENDING, Case, Doc, saved_reason
from utils import console
from utils.io import iter_jsonl, write_jsonl


WAITING = "waiting_for_llm"             # the reason of a case that needs an LLM, in a run without one
FAILED = "judge_failed"                 # ... and of one whose LLM calls failed in part
FOR_AN_LLM = (WAITING, FAILED)          # a run with an LLM takes these up again


@dataclass
class StageContext:
    dataset: str
    stage: str
    previous: str | None          # the stage whose file this one reads (registry.cases_from; None for questions)
    cfg: dict
    paths: DatasetPaths           # the dataset's folders: what the stages before wrote, and where this one writes
    limit: int | None = None      # at most this many cases not done yet (None: all that are left)
    written: list[Case] = field(default_factory=list)   # the cases of write_output or write_rows (for the sample)
    progress: dict | None = None  # ``read_input``: {"done", "new", "left"}, in cases on the way to Task 2
    on_hold: set[str] = field(default_factory=set)      # ``read_input``: the unfinished cases over the limit

    def input_file(self) -> Path | None:
        """The build file this stage reads (None for questions)."""
        return self.paths.stage_file(self.previous) if self.previous else None

    def read_input(self) -> list[Case]:
        """The cases this run works on, as the stages before left them (the cases of questions with the
        rows of every later stage before this one laid over them): those this stage has done, and the
        next ``limit`` it has not. ``progress`` says how many of each, and how many are left."""
        if self.previous is None:
            raise RuntimeError("stage questions has no input file")
        first, *later = registry.writers_before(self.stage)
        for name in (first, *later):
            if not self.paths.stage_file(name).is_file():
                raise FileNotFoundError(f"{self.paths.stage_file(name)} missing: run stage {name!r} first")
        self.warn_outdated(later)
        cases = [Case.from_dict(row) for row in iter_jsonl(self.paths.stage_file(first))]
        for name in later:
            apply = registry.stage(name).apply
            rows = {row["case_id"]: row for row in self.paths.rows(name)}
            # a case on the way to Task 2 without a row: that stage has not done it yet
            cases = [c for c in cases if not c.kept or c.case_id in rows]
            for c in cases:
                if c.kept:
                    apply(c, rows[c.case_id])
            if name == "reference" and registry.STAGES.index(self.stage) > registry.STAGES.index("articles"):
                self._left_at_articles(cases)
        rows = self.own_rows()
        limit, held, failed = self.limit, [], []
        if limit is not None and self.stage == "reference" and self.cfg["llm"].get("backend"):   # the only stage that can run without an LLM
            def with_reason(reason: str) -> list[str]:
                return [c.case_id for c in cases if c.kept and c.case_id in rows and reason_of(rows[c.case_id]) == reason]
            waiting, failed = with_reason(WAITING), with_reason(FAILED)
            held, limit = waiting[limit:], max(0, limit - len(waiting))
        cases, self.progress = take(cases, set(rows), limit)
        if failed:   # last: what the waiting and the new ones left of the limit
            held += failed[limit - self.progress["new"]:]
        self.on_hold = set(held)
        if held:
            self.progress["done"] -= len(held)
            self.progress["left"] += len(held)
        return cases

    def own_rows(self) -> dict[str, dict]:
        """case_id -> the row this stage wrote about it before."""
        return {row["case_id"]: row for row in self.paths.rows(self.stage)}

    @staticmethod
    def _left_at_articles(cases: list[Case]) -> None:
        """Stage articles writes no row per case, only the few it took out of Task 2."""
        path = outside_news_file()
        out = {r["case_id"]: r["reason"] for r in iter_jsonl(path)} if path.is_file() else {}
        for c in cases:
            if c.kept and c.case_id in out:
                c.leave(*out[c.case_id].split("/", 1))

    def warn_outdated(self, stages: Iterable[str]) -> None:
        """Names those of ``stages`` that worked on files that have changed since."""
        old = [name for name in stages if funnel.outdated(self.paths, name)]
        if old:
            console.say(f"    WARNING: {self.dataset}: stage {', '.join(old)} worked on files that have changed since: run it again first")

    def read_documents(self) -> dict[str, Doc]:
        """doc_id -> the document, of the dataset's own documents (stage questions). From stage articles on those it recovered
        the text of have it."""
        docs = {row["doc_id"]: Doc(**row) for row in iter_jsonl(self.paths.docs_file("questions"))}
        recovered = self.paths.docs_file("articles")
        if registry.STAGES.index(self.stage) >= registry.STAGES.index("articles") and recovered.is_file():
            docs.update((row["doc_id"], Doc(**row)) for row in iter_jsonl(recovered) if row["doc_id"] in docs)
        return docs

    def write_output(self, cases: list[Case]) -> int:
        """Stage questions: the cases themselves."""
        self.written = cases
        return write_jsonl(self.paths.stage_file(self.stage), (c.to_dict() for c in cases))

    def write_rows(self, cases: list[Case], rows: Iterable[dict]) -> dict[str, int]:
        """A later stage: one row per case it worked on ({"case_id", ...}: what it decided, nothing the
        case already holds). ``cases``: every case it read, for the counts and the sample. Returns file name -> rows.
        With a file per status (``paths.row_files``) the file says the status, not the row; excluded.jsonl and pending.jsonl are
        there only when they have a row."""
        self.written = cases
        own, *others = reversed(self.paths.row_files(self.stage).items())
        if not others:
            return {own[1].name: write_jsonl(own[1], rows)}
        rows, written = list(rows), {}
        for status, file in (*others, own):   # the stage's own file last: it says that the stage has run
            found = [{k: v for k, v in row.items() if k != "status"} for row in rows if row.get("status", KEPT) == status]
            if found or status == KEPT:
                written[file.name] = write_jsonl(file, found)
            else:   # of an earlier run
                file.unlink(missing_ok=True)
        return written

    def write_documents(self, docs: Iterable[Doc]) -> int:
        return write_jsonl(self.paths.docs_file(self.stage), (d.to_dict() for d in docs))

    @staticmethod
    def eligible(cases: list[Case]) -> list[Case]:
        """The cases still on the way to Task 2."""
        return [c for c in cases if c.kept]

    def exclude(self, case: Case, reason: str) -> None:
        """Take a case out of Task 2 at this stage, for good or until it is finished (``Case.leave``); it stays a Task-1 case."""
        case.leave(self.stage, reason)

    def result(self, cases_in: list[Case], cases_out: list[Case], metrics: dict | None = None) -> StageResult:
        """The stage's funnel entry, counted from what it read and wrote."""
        prefix = f"{self.stage}/"
        here = [c for c in cases_out if not c.kept and c.reason.startswith(prefix)]
        counts = {pending: Counter(saved_reason(c.reason)[len(prefix):] for c in here if (c.status == PENDING) == pending) for pending in (True, False)}
        # cases_in may be the very objects the stage has marked since: those it took out came in eligible
        task2_in = sum(c.kept or c.reason.startswith(prefix) for c in cases_in)
        return StageResult(n_in=len(cases_in), n_out=len(cases_out),
                           task2_in=task2_in, task2_out=len(self.eligible(cases_out)),
                           pending=counts[True], excluded=counts[False], metrics=metrics or {})


def reason_of(row: dict) -> str:
    """Why the stage took the case of this row out of Task 2; "" when it did not."""
    return "" if row.get("status", KEPT) == KEPT else row["reason"].split("/", 1)[-1]


def unfinished(row: dict) -> bool:
    """Does the case of this row still need an LLM?"""
    return reason_of(row) in FOR_AN_LLM


def take(cases: list[Case], done: set[str], limit: int | None) -> tuple[list[Case], dict]:
    """(the cases of a run, its progress): of the cases on the way to Task 2, those in ``done`` and the
    next ``limit`` that are not (None: all), in their order. A case that left Task 2 before needs no
    work and is only counted: it comes along up to the last case taken, and to the end when none is left."""
    out, waiting, counts = [], [], {"done": 0, "new": 0, "left": 0}
    for c in cases:
        if not c.kept:
            waiting.append(c)
            continue
        kind = "done" if c.case_id in done else "new" if limit is None or counts["new"] < limit else "left"
        counts[kind] += 1
        if kind != "left":
            out += waiting + [c]
            waiting = []
    return (out if counts["left"] else out + waiting), counts
