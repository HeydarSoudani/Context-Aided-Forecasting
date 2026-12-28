"""Stage filter (stage 6): rules that keep the task valid and hard. NOT IMPLEMENTED.

To be designed once stages 1-5 have produced data. Planned split:

  Validity (excludes the case or drops the cause)
    - a document of the case's corpus reveals the outcome (leak judge);
    - the cause is already stated in the question or background;
    - the only gold document of a cause is the document that states y_hat.
  Difficulty (flags in ``meta["difficulty"]``, excludes none)
    - closed-book probe: a model names the outcome or the causes without documents;
    - BM25 on the question alone ranks the gold documents at the top;
    - word overlap between the question and the gold documents;
    - few on-topic documents that support y_hat (the natural hard negatives).

Metrics: exclusions by rule; share of cases per flag; size of the hard subset.
"""

from dataset_creation.pipeline.funnel import StageResult


def run(ctx) -> StageResult:
    raise NotImplementedError("stage filter is not implemented yet")
