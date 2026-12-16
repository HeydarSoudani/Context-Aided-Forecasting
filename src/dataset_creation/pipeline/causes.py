"""Stage causes: the hidden causes K_c that explain y != y_hat. NOT IMPLEMENTED.

  1. Extract (LLM) from the post-T0 documents (``post_t0_docs``): why did the outcome
     differ from the expectation? Each cause is written as a development (an event or
     change), never as a restatement of the outcome.
  2. Knowable-at-T0 filter (LLM): could the development have been observed by T0?
     No -> ``knowable_at_t0 = False``, kept as a hindsight distractor, not a target.
  3. Keep cases with at least ``causes.min_causes`` knowable causes.

Drops: no_post_t0_explanation, no_knowable_cause.
"""

from dataset_creation.pipeline.funnel import StageResult


def run(ctx) -> StageResult:
    raise NotImplementedError("stage causes is not implemented yet")
