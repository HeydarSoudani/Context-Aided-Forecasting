"""Stage causes (stage 3): why y came true (the causes K_c), which of the causes speak against y_hat, and what
came before each of them (their developments V_k).

  cause         something that happened or held, and that a document published once the outcome was known
                gives as a reason for y. Whether it also speaks against y_hat is a label. It may have happened after T0
  development   something that came before the cause and led to it or was an early sign of it. An LLM proposes it
                (``hypothesised``); it counts once a document from before T0 reports it (stage relevance)
  target        what stage relevance looks for before T0: a cause or a development; never one
                whose text names a later day (dates.py)

No cause is ever generated: each has a quote, checked by code. One of step develop always is. The
two levels follow the test collection of T. Pazera's thesis (section 3.3.2), without what is of its domain.

  1. prepare    the cases with a y_hat, how their miss is worded, and the passages to read: the
                case's own documents from the day the outcome was known on, and the best --top-k articles of
                these days for the question and what came true                                       (prepare.py)
  2. extract    prompt 1, one call per passage: how far does it say why the outcome came true, 0 to 3? Of a
                3, the causes, each with its quote. It does not see y_hat                (cause_extraction.py)
  3. select     prompt 2, one call per case (more when it has many causes): those that say the same put together, and labelled: do they
                explain y rather than y_hat? A "no" is kept, and so is one the answer leaves out                             (cause_selection.py)
  4. develop    prompt 3, one call per case: the developments of each cause              (development_proposal.py)
  5. link       prompt 4, one call per case that has any: which events the dataset annotated are a development
                of which cause (``annotated``); added to those of step develop          (event_link.py)
  6. write      causes.jsonl, excluded.jsonl, pending.jsonl; judge.jsonl, what the LLM said; funnel.json  (report.py)

What a dataset can set: contract.py (``datasets/<name>/causes.py``). The prompts are the same for every dataset. Between
the steps a case travels as a ``Work`` (work.py). The stage is made of LLM steps: it does not run with
--llm-backend none. ``--max-causes`` is in prompt 1 too (per passage): another value asks every passage again.
``--max-developments`` is not.

Excludes (``reason = "causes/<reason>"``):
  no_outcome_passage   no passage is about the outcome
  no_stated_cause      some are, but none gives a cause of it with a valid quote
  judge_failed         step select failed, or the case would leave for one of these and calls on more than a few of its
                       passages failed: run again
A cause without a target stays with its case, as an explanation, and so does a case none of whose causes has
one (each names a day after T0, and none has a development; ``Case.targets``). To drop such cases
would leave the misses that could be seen coming. The strict subset is ``info.stated`` of stage relevance: a gold
document for a cause itself.

In funnel.json (``report.sections``): ``steps`` (the counts of each step, with the cases it excluded),
``result`` (causes, developments and targets, also per case; sources per cause), and ``llm``.
"""

from dataset_creation.pipeline.funnel import StageResult
from dataset_creation.pipeline.runner import run_steps
from dataset_creation.pipeline.state import need_llm
from dataset_creation.stages.causes import cause_extraction, cause_selection, development_proposal, event_link, prepare, report
from dataset_creation.stages.causes.contract import Hooks
from dataset_creation.stages.causes.report import apply  # noqa: F401  (the pipeline's: the case from its row)


def run(ctx) -> StageResult:
    need_llm(ctx)
    return run_steps(ctx, {"prepare": lambda ctx: prepare.run(ctx, Hooks.of(ctx.dataset)), "extract": cause_extraction.run,
                           "select": cause_selection.run, "develop": development_proposal.run,
                           "link": event_link.run, "write": report.write})
