"""Stage causes (stage 3): the hidden causes K_c that explain y != y_hat. NOT IMPLEMENTED.

  1. Material: post-T0 documents (the case's outcome documents, post-T0 documents of
     the merged corpus, undated documents that report the outcome) and the dataset's
     intermediate information (``intermediate``: hindsight graphs, events, causes).
  2. Extract (LLM): why did the outcome differ from the expectation? Each cause is a
     development (an event or change) that explains the deviation from y_hat, not a
     restatement of y and not something y_hat already assumed.
  3. Knowable at T0 (LLM): could the development have been observed by T0?
     No -> ``knowable_at_t0 = False``: kept, not a retrieval target.
  4. Merge duplicate causes of a case.

Excludes: no_post_t0_material, no_cause, no_knowable_cause.
Metrics: causes per case (quartiles); share knowable at T0; where causes came from
(document or intermediate information).
Sample: question, y_hat, y, each cause with its evidence span -> is it supported, and
does it explain the deviation?
"""

from dataset_creation.pipeline.funnel import StageResult


def run(ctx) -> StageResult:
    raise NotImplementedError("stage causes is not implemented yet")
