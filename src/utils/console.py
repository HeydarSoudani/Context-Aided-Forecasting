"""What a run prints: the same lines for every stage, step and dataset.

    21:04:10 source 4/6 complete                          a step of a stage (``Steps.start``)
    21:04:10   reform         588/679 documents ...       its result for one dataset (``line``)
    21:04:10     first pass: 0 to do; skipped {...}       how it got there (``detail``)
                 found       12                           the counts of a step (``block``): the names and
                 open         3                           numbers of its part of funnel.json

Long loops show a bar (``step_bar``, ``worker_bars``; utils/progress.py): redrawn in place on a
terminal; in a Slurm log one line every 10% of the loop.

``--quiet`` keeps the step and result lines, the bars and the closing table, and drops the details
(``detail``): how a result came about, and what a step says about each case.
"""

import time

from tqdm import tqdm

from utils import progress

DATASET_WIDTH = 14
QUIET = False   # set by --quiet


def configure(quiet: bool) -> None:
    global QUIET
    QUIET = quiet


def _out(text: str) -> None:
    if progress.live_bars():
        tqdm.write(text)   # above a bar that is being redrawn
    else:
        print(text, flush=True)


def say(text: str) -> None:
    _out(f"{time.strftime('%H:%M:%S')} {text}")


def line(dataset: str, text: str) -> None:
    """The result of the current step for one dataset."""
    say(f"  {dataset:<{DATASET_WIDTH}} {text}")


def detail(text: str) -> None:
    """How a result came about; dropped by --quiet."""
    if not QUIET:
        say(f"    {text}")


BLOCK_INDENT = " " * 13   # under the text of a ``detail`` line


def _number(value) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return str(value)
    return f"{value:,}" if isinstance(value, int) else f"{value:g}"


def block(counts: dict) -> None:
    """The counts of a step, one per line under its header, as funnel.json holds them: a number or a
    text on its line, a dict of them on one line ("found 3, open 1"), a deeper dict as lines of its
    own with its name in front. Empty values are left out."""
    rows: list[tuple[str, str]] = []

    def walk(prefix: str, d: dict) -> None:
        for key, value in d.items():
            label = f"{prefix} {str(key).replace('_', ' ')}".strip()
            if value is None or value == {} or value == []:
                continue
            if isinstance(value, dict) and any(isinstance(v, (dict, list)) for v in value.values()):
                walk(label, value)
            elif isinstance(value, dict):
                rows.append((label, ", ".join(f"{str(k).replace('_', ' ')} {_number(v)}" for k, v in value.items())))
            elif isinstance(value, list):
                rows.append((label, ", ".join(map(str, value))))
            else:
                rows.append((label, _number(value)))

    walk("", counts)
    width = max((len(label) for label, _ in rows), default=0)
    for label, value in rows:
        _out(f"{BLOCK_INDENT}{label:<{width}}  {value}")


def clip(text: str, width: int) -> str:
    """``text`` on one line, at most ``width`` characters."""
    text = " ".join((text or "").split())
    return text if len(text) <= width else text[:width - 1] + "…"


class Steps:
    """The numbered steps of one stage: ``start`` prints "<stage> i/n <step>"."""

    def __init__(self, stage: str, names: tuple[str, ...]):
        self.stage, self.names = stage, names

    def start(self, name: str, note: str = "") -> None:
        say(f"{self.stage} {self.names.index(name) + 1}/{len(self.names)} {name}" + (f"   {note}" if note else ""))


def step_bar(total: int, desc: str, unit: str = "it") -> progress.StepBar:
    """A bar over one loop (days, months, cases); set its ``note`` to show counts."""
    return progress.StepBar(total, f"    {desc}", unit=unit, report_every=0.1)


def worker_bars(total: int, label: str, workers: int) -> progress.WorkerBars:
    """A bar over the items of a thread pool, with what each busy worker is on."""
    return progress.WorkerBars(total, f"    {label}", workers, quiet_report=300, report_every=0.1)


def table(headers: list[str], rows: list[list]) -> None:
    """A closing table: first column left-aligned, the others right-aligned."""
    cells = [[str(h) for h in headers]] + [[f"{v:,}" if isinstance(v, int) else str(v) for v in row] for row in rows]
    widths = [max(len(r[i]) for r in cells) for i in range(len(headers))]
    for r in cells:
        print("  " + "  ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(r, widths))), flush=True)
