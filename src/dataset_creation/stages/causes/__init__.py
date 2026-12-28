"""Stage causes (stage 3): why y came true rather than y_hat (the causes K_c), and what could be seen of
it before T0 (their developments V_k).

  cause         something that happened or held, and that a document published once the outcome was known
                gives as a reason for y rather than y_hat. It may have happened after T0
  development   something that happened or held by T0 (that day included) and led to the cause or was an early sign of it. An LLM
                proposes it (``hypothesised``); a document from before T0 has to report it
  target        what stage relevance looks for before T0: a cause or a development; never one
                whose text names a later day (dates.py)

No cause is ever generated: each has a quote, checked by code. A development may be, and says so. The
two levels follow the test collection of T. Pazera's thesis (section 3.3.2), without what is of its domain.

  1. prepare    the cases with a y_hat, how their miss is worded, and the passages to read: the case's
                documents from the day the outcome was known on                          (prepare.py)
  2. extract    prompt 1, one call per passage: how far does it say why the outcome came true, 0 to 3? Of a
                3, the causes, each with its quote. It does not see y_hat                (cause_extraction.py)
  3. select     prompt 2, one call per case: those that say the same put together, and labelled: do they
                explain y rather than y_hat? A "no" is kept                              (cause_selection.py)
  4. develop    prompt 3, one call per case: the developments of each cause              (development_proposal.py)
  5. write      causes.jsonl (one row per case), cases/<case>.json (to read), funnel.json  (report.py)

What a dataset can set: contract.py (``datasets/<name>/causes.py``). The prompts are the same for every dataset. Between
the steps a case travels as a ``Work`` (work.py). The stage is made of LLM steps: it does not run with
--llm-backend none. ``--max-causes`` is in prompt 1 too (per passage): another value asks every passage again.
``--max-developments`` is not.

Excludes (``task2_excluded = "causes/<reason>"``):
  no_outcome_passage   no passage is about the outcome
  no_stated_cause      some are, but none gives a cause of it with a valid quote
  no_valid_cause       reasons are given, and the answer of step select names none of them
  judge_failed         the case would leave for one of these, but LLM calls on it failed: run again
A cause without a target stays with its case, as an explanation, and so does a case none of whose causes has
one (each names a day after T0, and none has a development): ``info.targets`` of its row is 0. To drop such cases
would leave the misses that could be seen coming. ``info.stated`` says whether a target of the case is stated
(not hypothesised); as every cause is, the strict subset is ``info.stated`` of stage relevance: a gold document for one.

In funnel.json (``report.sections``): ``steps`` (the counts of each step, with the cases it excluded),
``result`` (causes and targets per case, by origin; sources per cause), ``llm`` and ``to_read``.
"""

from dataset_creation.pipeline.funnel import StageResult
from dataset_creation.pipeline.runner import run_steps
from dataset_creation.pipeline.state import need_llm
from dataset_creation.stages.causes import cause_extraction, cause_selection, development_proposal, prepare, report
from dataset_creation.stages.causes.contract import Hooks
from dataset_creation.stages.causes.report import apply  # noqa: F401  (the pipeline's: the case from its row)


def run(ctx) -> StageResult:
    need_llm(ctx)
    return run_steps(ctx, {"prepare": lambda ctx: prepare.run(ctx, Hooks.of(ctx.dataset)), "extract": cause_extraction.run,
                           "select": cause_selection.run, "develop": development_proposal.run, "write": report.write})
