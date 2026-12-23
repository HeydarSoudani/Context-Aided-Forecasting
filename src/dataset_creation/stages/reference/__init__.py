"""Stage reference (stage 2): the reference prediction y_hat, T0, and how y differs from y_hat.

y_hat is never generated: it is what people expected before the outcome, as a real source recorded it
(a market price, an analyst consensus, a poll, odds, guidance, a plan). T0 is a day it was the
prevailing expectation and was wrong. Every dataset goes through the same steps:

  1. prepare   the cases (those done and, with --limit N, the next N; both parts work on the same ones), and y in the form
               y_hat is compared in                                                 (prepare.py)
  2. rules     no LLM: the dataset's gold fields, prices, annotations. Each case is found (with dated
               expectations), impossible (with a reason) or open                    (rules.py)
  3. judge     one task for every dataset: an LLM reads one passage at a time and says whether it
               states what was expected of the case's target, and which value. The passages are
               prepared always, read only with an --llm-backend; an open case becomes found or stays open.
               It reads the cases the rules found too: their statements are only recorded, the rules
               keep the y_hat                                                       (judge.py)
  4. select    T0 and y_hat from the dated expectations                             (select.py)
  5. check     y_hat != y, y_hat prevailed at T0, T0 before the outcome was known   (check.py)
  6. write     reference.jsonl (one row per case: what the stage decided), passages.jsonl (what the
               judge reads), judged.jsonl (what it answered), sample.jsonl (to read: every case with
               a y_hat, and excluded ones), funnel.json                             (write.py)

The rules are the dataset's, and of the judge its target, its passages and the form of its values
(datasets/<name>/reference.py; the wording: prompts/judge/<name>.txt); what it provides, and the defaults:
contract.py. Between the steps a case travels as a ``Work`` (work.py). Shared by the
steps and the datasets: values.py (the forms of y and y_hat), markets.py (expectations from prices),
candidates.py (the documents a judge reads); the metrics and the sample: report.py. With
--llm-backend none nothing calls an LLM and the cases the rules leave open are reported as ``open``;
such a run is refused once the judge has read cases of the dataset (it would write them back as open).
Tests of the parts without files or an LLM: tests/test_reference.py.

Excludes (``task2_excluded = "reference/<reason>"``):
  answer_not_comparable   y has not the form of its answer type
  <the dataset's reasons> its rules say no y_hat is possible
  open                    no y_hat yet: no rule covers the case, and no judge ran or it could not tell
  value_not_comparable, no_valid_t0, no_prevailing_view, expectation_right_throughout,
  name_unclear (y and y_hat are names that may be one: no deviation can be stated)      select.py
  no_deviation, name_unclear, not_prevailing, t0_after_outcome                          check.py
Metrics: found, impossible (by reason) and open, for the rules and for the judge; the judge's passages
and labels, and the documents behind them (``candidates``: read, and not read by reason); for the cases
the rules found and the judge read, the measure of the judge (``rules_vs_judge``): whether its statements
at T0 give the same y_hat, and over all of them, with a T0 or not, on how many days its view is the
rules' (``all_days``); y_hat by part, kind and source; days from T0 to T1, documents before and after T0, and every number the dataset records about
its chosen cases (quartiles); the LLM calls and tokens.
Sample: every case with a y_hat and a sample of the excluded ones by reason: question, y, y_hat with its
quote, holder, source, date and probability, T0, T1, the day the outcome was known, the part that found
it, the deviation or the exclusion, and what the judge's statements say at T0 when it read a case of the rules.
"""

from dataset_creation.pipeline.funnel import StageResult
from dataset_creation.stages.reference import check, judge, prepare, rules, select, write
from dataset_creation.stages.reference.contract import Hooks
from dataset_creation.stages.reference.report import apply, sample_pick, sample_view  # noqa: F401  (the pipeline's: the case from its row; the sample)
from utils import console

STEPS = ("prepare", "rules", "judge", "select", "check", "write")


def run(ctx) -> StageResult:
    judged = ctx.paths.stage_dir(ctx.stage) / "judged.jsonl"
    if not ctx.cfg["llm"].get("backend") and judged.is_file():
        raise RuntimeError(f"--llm-backend none: the judge has read cases of {ctx.dataset} ({judged}), and a run without it "
                           "would write them back as open. Run with a backend (their answers are in the cache), or delete "
                           f"{judged.parent} to start over")
    steps = console.Steps("reference", STEPS)
    steps.start("prepare")
    state = prepare.run(ctx, Hooks.of(ctx.dataset))
    for name, step in (("rules", rules), ("judge", judge), ("select", select), ("check", check)):
        steps.start(name)
        step.run(state)
    steps.start("write")
    return write.run(state)
