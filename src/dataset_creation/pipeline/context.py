"""What a stage gets: its dataset, config, paths, and the cases of the stage before it.

Stage questions removes the invalid cases and writes the others (cases.jsonl). A later stage never writes
a case again: it writes one row per case it worked on, with what it decided (<stage>.jsonl,
``write_rows``), and ``read_input`` gives the next stage the cases of questions with those rows laid over
them (``apply(case, row)`` of the stage that wrote them). A case that cannot continue to Task 2 is
marked with ``exclude`` and stays a Task-1 case; the next stage works on ``eligible`` cases only. An
exclusion is final: when a stage that ran again excludes a case, the row a later stage wrote about it
before is not used. A stage before this one that worked on files that have changed since is named in a warning.

A stage after articles can be run a few cases at a time: ``--limit N`` takes the next N cases it has not
done yet (no row of theirs in its file), in the order of questions, and adds them to what is done; without
--limit it takes all that are left, with ``--limit 0`` none. The run works on the done cases again with
the new ones and writes its files whole, so they always describe every case done so far, by one version
of the code; the LLM answers of the done cases come from the cache. A stage reads only the cases the
stage before has finished. To start a stage over, delete its folder of the dataset.
"""

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from dataset_creation import registry
from dataset_creation.pipeline import funnel
from dataset_creation.pipeline.funnel import StageResult
from dataset_creation.pipeline.paths import DatasetPaths
from dataset_creation.schema import Case, Doc
from utils import console
from utils.io import iter_jsonl, write_jsonl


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
            rows = {row["case_id"]: row for row in iter_jsonl(self.paths.stage_file(name))}
            # a case on the way to Task 2 without a row: that stage has not done it yet
            cases = [c for c in cases if c.task2_excluded is not None or c.case_id in rows]
            for c in cases:
                if c.task2_excluded is None:
                    apply(c, rows[c.case_id])
        own = self.paths.stage_file(self.stage)
        done = {row["case_id"] for row in iter_jsonl(own)} if own.is_file() else set()
        cases, self.progress = take(cases, done, self.limit)
        return cases

    def warn_outdated(self, stages: Iterable[str]) -> None:
        """Names those of ``stages`` that worked on files that have changed since."""
        old = [name for name in stages if funnel.outdated(self.paths, name)]
        if old:
            console.say(f"    WARNING: {self.dataset}: stage {', '.join(old)} worked on files that have changed since: run it again first")

    def read_documents(self) -> dict[str, Doc]:
        """doc_id -> the document, of the dataset's own documents (stage questions)."""
        return {row["doc_id"]: Doc(**row) for row in iter_jsonl(self.paths.docs_file("questions"))}

    def write_output(self, cases: list[Case]) -> int:
        """Stage questions: the cases themselves."""
        self.written = cases
        return write_jsonl(self.paths.stage_file(self.stage), (c.to_dict() for c in cases))

    def write_rows(self, cases: list[Case], rows: Iterable[dict]) -> int:
        """A later stage: one row per case it worked on ({"case_id", ...}: what it decided, nothing the
        case already holds). ``cases``: every case it read, for the counts and the sample."""
        self.written = cases
        return write_jsonl(self.paths.stage_file(self.stage), rows)

    def write_removed(self, removed: list[tuple[Case, str]]) -> int:
        """The cases a stage removed, each with its reason (not read by later stages)."""
        return write_jsonl(self.paths.stage_dir(self.stage) / "removed.jsonl",
                           ({"reason": reason, "case": c.to_dict()} for c, reason in removed))

    def write_documents(self, docs: Iterable[Doc]) -> int:
        return write_jsonl(self.paths.docs_file(self.stage), (d.to_dict() for d in docs))

    @staticmethod
    def eligible(cases: list[Case]) -> list[Case]:
        """The cases still on the way to Task 2."""
        return [c for c in cases if c.task2_excluded is None]

    def exclude(self, case: Case, reason: str) -> None:
        """Take a case out of Task 2 at this stage; it stays a Task-1 case."""
        case.task2_excluded = f"{self.stage}/{reason}"

    def result(self, cases_in: list[Case], cases_out: list[Case], removed: Counter | None = None,
               metrics: dict | None = None) -> StageResult:
        """The stage's funnel entry, counted from what it read and wrote."""
        prefix = f"{self.stage}/"
        excluded = Counter(c.task2_excluded[len(prefix):] for c in cases_out
                           if c.task2_excluded and c.task2_excluded.startswith(prefix))
        # cases_in may be the very objects the stage has marked since: its own exclusions came in eligible
        task2_in = sum(c.task2_excluded is None or c.task2_excluded.startswith(prefix) for c in cases_in)
        return StageResult(n_in=len(cases_in), n_out=len(cases_out), removed=removed or Counter(),
                           task2_in=task2_in, task2_out=len(self.eligible(cases_out)),
                           excluded=excluded, metrics=metrics or {})


def take(cases: list[Case], done: set[str], limit: int | None) -> tuple[list[Case], dict]:
    """(the cases of a run, its progress): of the cases on the way to Task 2, those in ``done`` and the
    next ``limit`` that are not (None: all), in their order. A case that left Task 2 before needs no
    work and is only counted: it comes along up to the last case taken, and to the end when none is left."""
    out, waiting, counts = [], [], {"done": 0, "new": 0, "left": 0}
    for c in cases:
        if c.task2_excluded is not None:
            waiting.append(c)
            continue
        kind = "done" if c.case_id in done else "new" if limit is None or counts["new"] < limit else "left"
        counts[kind] += 1
        if kind != "left":
            out += waiting + [c]
            waiting = []
    return (out if counts["left"] else out + waiting), counts
