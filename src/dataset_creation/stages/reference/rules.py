"""Stage reference, step rules: what the dataset's rules find, without an LLM.

``rules(case, cfg, docs)`` of datasets/<name>/reference.py (contract.py) says for each case: found (with
dated expectations), impossible (with a reason) or open. A dataset without rules leaves every case open.
"""

from dataset_creation.stages.reference import report
from dataset_creation.stages.reference.work import State
from utils import console


def run(state: State) -> None:
    for w in state.todo:
        w.found = state.hooks.rules(w.case, state.cfg, state.docs)
    state.by_rules = report.tally(w.found for w in state.todo)
    console.line(state.ctx.dataset, report.describe(state.by_rules))
