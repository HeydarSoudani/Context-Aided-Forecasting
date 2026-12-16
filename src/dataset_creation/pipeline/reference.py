"""Stage reference: find and verify the reference prediction y_hat. NOT IMPLEMENTED.

The step our pipeline adds to the student's Algorithm 1. y_hat is never generated:
it is a human or institutional expectation (consensus, poll, guidance, market price,
plan, bookmaker favourite) quoted from a dated document available before the outcome.

  1. Locate: search pre-T1 documents (dated corpus) and post-T1 "than expected" coverage
     for the expectation about this question; the post-T1 text only points to it.
  2. Extract (LLM): value, kind, quote, doc_id from the pre-T1 document.
  3. Verify (second LLM pass, no access to y): does the quote state the value?
  4. Set T0 = the document's availability date (max(published, crawled)).
  5. Deviation: categorical -> keep only y != y_hat; numeric -> |y - y_hat| above the
     surprise threshold of the config (``reference.min_surprise``).

Drops: no_reference_found, reference_unverified, reference_after_t1, no_deviation.
Cases without a y_hat still serve Task 1 (kept in the build file of stage prepare).
"""

from dataset_creation.pipeline.funnel import StageResult


def run(ctx) -> StageResult:
    raise NotImplementedError("stage reference is not implemented yet")
