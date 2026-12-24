"""Stage causes (stage 3): why y came true rather than y_hat (the causes K_c), and what could be seen of
it before T0 (their developments V_k, the retrieval targets of stage relevance).

  cause         something that happened or held, and that a document published once the outcome was known
                gives as a reason for y rather than y_hat. It may have happened after T0
  development   something that happened or held before T0 and made the cause more likely. ``stated``: a
                document names it; ``hypothesised``: an LLM proposed it

No cause is ever generated: each has a quote, checked by code. A development may be, and says so. The
two levels follow the test collection of T. Pazera's thesis (section 3.3.2), without what is of its domain.

  1. prepare       the cases with a y_hat, how their miss is worded, and the passages to read: the case's
                   documents from the day the outcome was known on                       (prepare.py)
  2. explain       an LLM reads one passage at a time and grades (0 to 3) how far it says why the outcome
                   came true; of a 3, the causes, each with its quote                    (explain.py)
  3. merge         the causes of a case that are one cause are put together, with all quotes  (merge.py)
  4. check_causes  one call per cause: does it speak for y and against y_hat? Is it only a part of the
                   figure, or an error of measurement? Did it hold before T0?             (check_causes.py)
  5. develop       the developments of each cause: those stated (the cause itself, when it held before
                   T0, and what a passage says led to it), then up to ``max_hypothesised`` proposed ones
                                                                                          (develop.py)
  6. check_developments  one call per development: does it lead to the cause, could it be seen before T0,
                   is it specific, does it keep the outcome to itself?          (check_developments.py)
  7. write         causes.jsonl (one row per case), cases/<case>.json (to read), funnel.json   (write.py)

What a dataset can set: contract.py (``datasets/<name>/causes.py``) and prompts/explain/<name>.txt. Between
the steps a case travels as a ``Work`` (work.py). The stage is made of LLM steps: it does not run with
--llm-backend none.

Excludes (``task2_excluded = "causes/<reason>"``):
  no_outcome_passage   no passage reports the outcome
  no_stated_cause      the outcome is reported, but no passage gives a reason for it with a valid quote
  no_valid_cause       reasons are given, and none passes step check_causes
  no_development       no development of a valid cause passes step check_developments
  judge_failed         the case would leave for one of these, but LLM calls on it failed: run again
A valid cause without a development stays with its case, as an explanation without a retrieval target.
``info.stated`` of a row says whether the case has a stated development: the strict subset.

In funnel.json (``report.sections``): ``steps`` (the counts of each step, with the cases it excluded),
``result`` (causes and developments per case, by origin; sources per cause), ``llm`` and ``to_read``.
"""

from collections import Counter

from dataset_creation.pipeline.funnel import StageResult
from dataset_creation.stages.causes import check_causes, check_developments, develop, explain, merge, prepare, write
from dataset_creation.stages.causes.contract import Hooks
from dataset_creation.stages.causes.report import apply  # noqa: F401  (the pipeline's: the case from its row)
from utils import console

STEPS = ("prepare", "explain", "merge", "check_causes", "develop", "check_developments", "write")


def run(ctx) -> StageResult:
    if not ctx.cfg["llm"].get("backend"):
        raise RuntimeError("stage causes reads its passages with an LLM: run it with --llm-backend api or vllm")
    steps = console.Steps("causes", STEPS)
    state = None
    for name, step in zip(STEPS, (prepare, explain, merge, check_causes, develop, check_developments, write)):
        steps.start(name, ctx.dataset)
        excluded = Counter(state.reasons) if state else Counter()
        if step is prepare:
            state = prepare.run(ctx, Hooks.of(ctx.dataset))
        elif step is write:
            result = write.run(state)
        else:
            step.run(state)
        counts = state.steps[name]
        if state.reasons - excluded:
            counts["excluded"] = dict((state.reasons - excluded).most_common())
        console.block(counts)
    return result
