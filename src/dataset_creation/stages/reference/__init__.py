"""Stage reference (stage 2): the reference prediction y_hat, T0, and how y differs from y_hat. Only what is certain goes on.

y_hat is never generated: it is what people expected before the outcome, as a real source recorded it
(a market price, an analyst consensus, a poll, odds, guidance, a plan). T0 is a day it was the
prevailing expectation and was wrong. Every dataset goes through the same steps:

  1. prepare   the cases (those done and, with --limit N, the next N), y in the form
               y_hat is compared in, and the day the outcome became known           (prepare.py)
  2. rules     no LLM: the dataset's gold fields, prices, annotations. Each case is found (with dated
               expectations), impossible (with a reason) or open. Only an open case needs an LLM (of Dr-CiK also
               those found: most distractors must agree); one that is impossible never gets a second chance   (prepare.py)
  3. documents for the cases that need an LLM: the news of their days and the text of their own documents, should stage
               corpus have missed some                                              (documents.py)
  4. passages  of the documents of its days its own and the best --top-k articles for the question, and how many
               LLM calls that makes at most                                         (judge.py)
  5. judge     LLM. One task for every dataset: it reads one passage at a time and grades (0 to 3)
               how far it says what the outcome was expected to be; of a 3, which answer. An open case becomes
               found or stays open                                                  (judge.py)
  6. select    one chain of what was expected day by day, from prices, records or the judge's statements, and one decision for
               all of them: T0 and y_hat (select.py)
  7. check     y_hat != y, y_hat prevailed at T0, T0 before the outcome was known   (check.py)
  8. confirm   a y_hat the judge found counts once a person has confirmed it        (confirm.py)
  9. write     reference.jsonl (the kept cases: T0 and y_hat), excluded.jsonl and pending.jsonl (the others, with the
               reason), funnel.json and, when an LLM read cases, judge.jsonl (what it said)   (report.py)

A case goes through this from the top and stops where it is decided. The steps run on all cases of the run, one step after the other, so the model
is opened once, and only when a case needs it. The core are the questions that are markets themselves (Polymarket, Forecast-Dojo):
there the rules decide everything.

With --llm-backend none step 5 does not run: the cases that need an LLM are ``waiting_for_llm``, with their documents
ready. A run with an LLM takes these first, then new ones, then those with failed calls (--limit counts all). A case with news days
that are not stored, or not in the search index, is not read and goes on waiting. What an LLM found is kept by a later
run without one or with another model (``Work.saved``, prepare.py).

The rules are the dataset's, and of the judge its question, its passages and the form of its values
(datasets/<name>/reference.py; the wording: prompts/judge/<name>.txt); what it provides, and the defaults:
contract.py. Between the steps a case travels as a ``Work`` (work.py). Shared by the
steps and the datasets: values.py (the forms of y and y_hat), markets.py (expectations from prices),
the documents of a case: shared/pool/documents.py; what is written about a case, and the funnel: report.py.

A case that is not kept has a ``reason`` ("reference/<reason>"). Not finished (pending.jsonl):
  waiting_for_llm         no rule covers the case, and no LLM has worked on it yet (or its news is not stored or not in the search index)
  judge_failed            nothing found, but calls on more than a few of its passages failed (select.py ``unread``): run again
  y_hat_not_confirmed     a person has not looked at it yet (confirm.py)
For good (excluded.jsonl), with the exact reasons a saved one stands for (schema.MERGED); the exact one is in the
counts of the steps and, of a case an LLM read, in judge.jsonl:
  expectation_right       expectation_right_throughout
  no_expectation          open (no rule covers the case, and the judge found nothing or is not asked), no_market_prices, no_daily_prices,
                          market_opened_too_late, no_valid_t0, too_few_documents, no_prevailing_view, weak_favourite, no_majority_view
  not_comparable          answer_not_comparable, value_not_comparable, name_unclear, several_answers, answer_not_in_market,
                          answer_disagrees_with_market, conversion_does_not_give_y
  wrong_too_briefly, t0_too_early, y_hat_rejected       saved as they are
A case that breaks a rule of step check stops the run: it is an error in the code (check.py).
After each step the run prints its counts, with the cases it excluded by reason. What happened to one case is not
printed: it is in its row, and in that of judge.jsonl. In funnel.json (``report.sections``):
  steps    the same counts, only of the steps that took cases out or read them with an LLM. prepare: the cases, and those with an outcome y_hat can be compared with; rules: found,
           impossible (by reason), open, and how many need an LLM; documents: the days and texts fetched; passages: the
           documents the judge reads and how many articles their days have, the search, and the LLM calls; judge: the grades, what came of the passages, the
           open cases it found and its near misses, and, of Dr-CiK, its measure on the cases the rules found (``vs_rules``: in how many
           its statements give the expectation of the rules); select: the cases with a T0 and a y_hat; check, confirm: those that pass
  result   the cases with a y_hat, by kind; days from T0 to T1, and the support of y_hat (quartiles)
  llm      the LLM calls and tokens
"""

from dataset_creation.pipeline.funnel import StageResult
from dataset_creation.pipeline.runner import run_steps
from dataset_creation.stages.reference import check, confirm, documents, judge, prepare, report, select
from dataset_creation.stages.reference.contract import Hooks
from dataset_creation.stages.reference.report import apply  # noqa: F401  (the pipeline's: the case from its row)


def run(ctx) -> StageResult:
    return run_steps(ctx, {
        "prepare": lambda ctx: prepare.run(ctx, Hooks.of(ctx.dataset)), "rules": prepare.rules, "documents": documents.run,
        "passages": judge.passages, "judge": judge.run, "select": select.run, "check": check.run,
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
