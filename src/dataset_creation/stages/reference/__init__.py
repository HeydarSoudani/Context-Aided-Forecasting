"""Stage reference (stage 1): the reference prediction y_hat, T0, and how y differs from y_hat. Only what is certain goes on.

y_hat is never generated: it is what people expected before the outcome, as a real source recorded it
(a market price, an analyst consensus, a poll, odds, guidance, a plan). T0 is a day it was the
prevailing expectation and was wrong. Every dataset goes through the same steps:

  1. prepare   the cases (those done and, with --limit N, the next N; both parts work on the same ones), y in the form
               y_hat is compared in, and the day the outcome became known           (prepare.py)
  2. search    with --judge, no LLM: articles in which the judge may find what was expected; downloads their days   (search.py)
  3. rules     no LLM: the dataset's gold fields, prices, annotations. Each case is found (with dated
               expectations), impossible (with a reason) or open                    (prepare.py)
  4. judge     with --judge. One task for every dataset: an LLM reads one passage at a time and grades (0 to 3)
               how far it gives an answer to the case's question; of a 3, which value, and whether as
               expected or as a fact. The passages are prepared, and read with an --llm-backend; an open case becomes found or stays open.
               It reads the cases the rules found too: their statements are only recorded, the rules
               keep the y_hat                                                       (judge.py)
  5. select    T0 and y_hat from the dated expectations; a market must have been wrong for some days in a row (select.py)
  6. check     y_hat != y, y_hat prevailed at T0, T0 before the outcome was known   (check.py)
  7. confirm   a y_hat the judge found counts once a person has confirmed it        (confirm.py)
  8. write     reference.jsonl (one row per case: what the stage decided), cases/<case>.json (one
               file per case, to read: the decision, the timeline, the passages the judge reads and
               its answers), funnel.json                                            (report.py)

By default only the rules decide, from dated records (prices, published forecasts, annotations): no news, no internet, no LLM.
The core are the questions that are markets themselves (Polymarket, Forecast-Dojo): there the rules decide everything. The judge
adds a few cases of other kinds.

The rules are the dataset's, and of the judge its question, its passages and the form of its values
(datasets/<name>/reference.py; the wording: prompts/judge/<name>.txt); what it provides, and the defaults:
contract.py. Between the steps a case travels as a ``Work`` (work.py). Shared by the
steps and the datasets: values.py (the forms of y and y_hat), markets.py (expectations from prices),
candidates.py (the documents a judge reads); what is written about a case, and the funnel: report.py. Without
--judge, or with --llm-backend none, nothing calls an LLM and the cases the rules leave open are reported as ``open``;
such a run is refused once the judge has read cases of the dataset (it would write them back as open).

Excludes (``task2_excluded = "reference/<reason>"``):
  answer_not_comparable   y has not the form of its answer type
  <the dataset's reasons> its rules say no y_hat is possible
  open                    no y_hat yet: no rule covers the case, and no judge ran or it could not tell
  judge_failed            the same, but calls on some of its passages failed: run again
  value_not_comparable, no_valid_t0, wrong_too_briefly, t0_too_early, weak_favourite, no_prevailing_view, no_majority_view, expectation_right_throughout,
  name_unclear (y and y_hat are names that may be one: no deviation can be stated)      select.py
  no_deviation, name_unclear, not_prevailing, t0_after_outcome, dates_conflict          check.py
  y_hat_not_confirmed, y_hat_rejected                                                   confirm.py
The log and the funnel say the same: after each step the run prints its counts, and ``steps`` of
funnel.json holds them, each with the cases the step excluded by reason. What happened to one case is not
printed: it is in the case's file. In funnel.json (``report.sections``):
  steps    prepare: the cases, and those with an outcome y_hat can be compared with; rules: found,
           impossible (by reason), open; judge: its cases and passages, the documents behind them
           (``candidates``: read, and not read by reason), the grades, what came of the passages, the
           open cases it found and its near misses, and its measure on the cases the rules found too (``vs_rules``: whether
           its statements at T0 give the same y_hat, and, with a T0 or not, on how many days its view
           is the rules', ``all_days``); select: the cases with a T0 and a y_hat; check, confirm: those that pass
  result   the cases with a y_hat, by part, kind and source; days from T0 to T1, and every number the dataset records about its chosen cases (quartiles)
  llm      the LLM calls and tokens
  to_read  the case files to read first: every case with a y_hat, and a sample of the excluded ones by
           reason (``report.sample_size``)
"""

from dataset_creation.pipeline import funnel
from dataset_creation.pipeline.funnel import StageResult
from dataset_creation.pipeline.runner import run_steps
from dataset_creation.stages.reference import check, confirm, judge, prepare, report, search, select
from dataset_creation.stages.reference.contract import Hooks
from dataset_creation.stages.reference.report import apply  # noqa: F401  (the pipeline's: the case from its row)


def run(ctx) -> StageResult:
    before = funnel.read(ctx.paths, ctx.stage) or {}
    if not (ctx.cfg["reference"].get("judge") and ctx.cfg["llm"].get("backend")) and "llm" in before:
        folder = ctx.paths.stage_dir(ctx.stage)
        raise RuntimeError(f"rules only: the judge has read cases of {ctx.dataset} ({folder}), and a run without it "
                           "would write them back as open. Run with --judge and an --llm-backend (their answers are in the cache), or delete "
                           f"{folder} to start over")
    return run_steps(ctx, {
        "prepare": lambda ctx: prepare.run(ctx, Hooks.of(ctx.dataset)), "search": search.run, "rules": prepare.rules,
        "judge": judge.run, "select": select.run, "check": check.run, "confirm": confirm.run, "write": report.write}, printed_only)


def printed_only(state, step: str) -> dict:
    """What a step's lines of the log add to its counts: it is elsewhere in funnel.json."""
    if step == "prepare":
        p = state.ctx.progress or {}
        return {"progress": {"done_before": p.get("done", 0), "new": p.get("new", 0), "left": p.get("left", 0)}}
    if step == "judge" and state.calls:
        llm = state.calls.report()
        tokens = llm["tokens"] or {}
        return {"llm": {"called": llm["called"], "cached": llm["cached"], "failed": llm["failed"],
                        "input_tokens": tokens.get("input_tokens", 0), "output_tokens": tokens.get("output_tokens", 0)}}
    return {}
