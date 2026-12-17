"""Stage reference (stage 2): the reference prediction y_hat, T0, and y != y_hat. NOT IMPLEMENTED.

y_hat is never generated: it is a human or institutional expectation (consensus, poll,
guidance, market price, plan, bookmaker favourite) quoted from a dated document
available before the outcome.

  1. Locate: look for the expectation about this question in pre-T1 documents: first the
     dataset's own supporting documents (``docs``, role supporting), then the merged corpus.
     Post-T1 "than expected" coverage may point to it, but never supplies it.
  2. Extract (LLM): value, kind, quote, doc_id.
  3. Verify (second LLM pass, no access to y): does the quote state the value?
  4. T0 = the availability date of the document that states y_hat.
  5. Deviation: categorical -> y != y_hat; numeric -> |y - y_hat| above
     ``reference.min_surprise``.

Excludes: no_reference_found, reference_unverified, reference_after_t1, no_deviation.
Metrics: share with y_hat found / verified / deviating; kinds of y_hat; where it was
found (dataset gold or merged corpus); days from T0 to T1 (quartiles).
Sample: question, y, y_hat, kind, quote, document date -> precision by hand.
"""

from dataset_creation.pipeline.funnel import StageResult


def run(ctx) -> StageResult:
    raise NotImplementedError("stage reference is not implemented yet")
