"""Stage reference (stage 1): the reference prediction y_hat, T0, and how y differs from y_hat. Only what is certain goes on.

y_hat is never generated: it is what people expected before the outcome, as a real source recorded it
(a market price, an analyst consensus, a poll, odds, guidance, a plan). T0 is a day it was the
prevailing expectation and was wrong. Every dataset goes through the same steps:

  1. prepare   the cases (those done and, with --limit N, the next N), y in the form
               y_hat is compared in, and the day the outcome became known           (prepare.py)
  2. rules     no LLM: the dataset's gold fields, prices, annotations. Each case is found (with dated
               expectations), impossible (with a reason) or open. Only an open case needs an LLM (of Dr-CiK also
               those found: most distractors must agree); one that is impossible never gets a second chance   (prepare.py)
  3. search    for the cases that need an LLM: downloads their news and the text of their documents, and finds the articles in
               which the judge may find what was expected                           (search.py)
  4. passages  what the judge will read of each, and how many LLM calls that makes at most    (judge.py)
  5. filter    LLM, one call per question: could anybody have expected an answer? (OpenForesight, WorldReasoner)
                                                                                    (question_filter.py)
  6. judge     LLM. One task for every dataset: it reads one passage at a time and grades (0 to 3)
               how far it gives an answer to the case's question; of a 3, which value, whether as
               expected or as a fact, and whose expectation it is. An open case becomes found or stays open  (judge.py)
  7. select    T0 and y_hat from the dated expectations; a market must have been wrong for some days in a row (select.py)
  8. check     y_hat != y, y_hat prevailed at T0, T0 before the outcome was known   (check.py)
  9. confirm   a y_hat the judge found counts once a person has confirmed it        (confirm.py)
  10. write    reference.jsonl (one row per case: what the stage decided), cases/<case>.json (one
               file per case, to read: the decision, the timeline, the passages the judge reads and
               its answers), funnel.json                                            (report.py)

A case goes through this from the top and stops where it is decided. The steps run on all cases of the run, one step after the other, so the model
is opened once, and only when a case needs it. The core are the questions that are markets themselves (Polymarket, Forecast-Dojo):
there the rules decide everything.

With --llm-backend none the steps 5 and 6 do not run: the cases that need an LLM are ``waiting_for_llm``, with their passages
ready. A run with an LLM takes these first, then new ones (--limit counts both). What an LLM found is kept by a later
run without one or with another model (``Work.saved``, prepare.py).

The rules are the dataset's, and of the judge its question, its passages and the form of its values
(datasets/<name>/reference.py; the wording: prompts/judge/<name>.txt); what it provides, and the defaults:
contract.py. Between the steps a case travels as a ``Work`` (work.py). Shared by the
steps and the datasets: values.py (the forms of y and y_hat), markets.py (expectations from prices),
candidates.py (the documents a judge reads); what is written about a case, and the funnel: report.py.

Excludes (``task2_excluded = "reference/<reason>"``):
  answer_not_comparable   y has not the form of its answer type
  <the dataset's reasons> its rules say no y_hat is possible
  waiting_for_llm         no rule covers the case, and no LLM has worked on it yet: not final
  no_expectation_possible step filter: nobody could have expected an answer to the question
  open                    no rule covers the case, and the judge found nothing (or is not asked about it)
  judge_failed            the same, but calls on some of its passages failed: run again
  value_not_comparable, no_valid_t0, wrong_too_briefly, t0_too_early, weak_favourite, no_prevailing_view, no_majority_view, expectation_right_throughout,
  name_unclear (y and y_hat are names that may be one: no deviation can be stated)      select.py
  no_deviation, name_unclear, not_prevailing, t0_after_outcome, dates_conflict          check.py
  y_hat_not_confirmed, y_hat_rejected                                                   confirm.py
The log and the funnel say the same: after each step the run prints its counts, and ``steps`` of
funnel.json holds them, each with the cases the step excluded by reason. What happened to one case is not
printed: it is in the case's file. In funnel.json (``report.sections``):
  steps    prepare: the cases, and those with an outcome y_hat can be compared with; rules: found,
           impossible (by reason), open, and how many need an LLM; passages: their number, the documents behind them
           (``candidates``: read, and not read by reason), the LLM calls; filter: its answers; judge: the grades, what came of the passages, the
           open cases it found and its near misses, and, of Dr-CiK, its measure on the cases the rules found (``vs_rules``: whether
           its statements at T0 give the same y_hat, and, with a T0 or not, on how many days its view
           is the rules', ``all_days``); select: the cases with a T0 and a y_hat; check, confirm: those that pass
  result   the cases with a y_hat, by part, kind and source; days from T0 to T1, and every number the dataset records about its chosen cases (quartiles)
  llm      the LLM calls and tokens
  to_read  the case files to read first: every case with a y_hat, and a sample of the excluded ones by
           reason (``report.sample_size``)
"""

from dataset_creation.pipeline.funnel import StageResult
from dataset_creation.pipeline.runner import run_steps
from dataset_creation.stages.reference import check, confirm, judge, prepare, question_filter, report, search, select
from dataset_creation.stages.reference.contract import Hooks
from dataset_creation.stages.reference.report import apply  # noqa: F401  (the pipeline's: the case from its row)


def run(ctx) -> StageResult:
    return run_steps(ctx, {
        "prepare": lambda ctx: prepare.run(ctx, Hooks.of(ctx.dataset)), "rules": prepare.rules, "search": search.run,
        "passages": judge.passages, "filter": question_filter.run, "judge": judge.run, "select": select.run, "check": check.run,
        "confirm": confirm.run, "write": report.write}, printed_only)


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
