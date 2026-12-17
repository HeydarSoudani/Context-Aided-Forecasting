"""Stage relevance (stage 4): the pre-T0 documents relevant to each cause, r(d, k). NOT IMPLEMENTED.

  1. Pre-T0 cut: documents of the merged corpus with availability < T0 -
     ``relevance.buffer_days``; undated documents are out unless ``available_by_design``.
  2. Pool per case, from several routes so that the labels do not build the corpus:
     question-only queries, cause queries, more than one retriever
     (``relevance.retrievers``), and the dataset's own gold documents. Each pooled
     document keeps the routes that found it.
  3. Judge r(d, k) (LLM, ``relevance.judges``): the judge sees the cause and the
     document, never y or y_hat. Gold for a cause when all judges say relevant;
     disagreements are logged for a human check.
  4. G_c = union over the knowable causes. The dataset's gold documents are judged like
     any other: their Task-1 label is not reused.

Excludes: no_gold_document (no knowable cause has a gold document).
Metrics: pool size per case; gold documents per cause; causes without gold; agreement
between judges; gold by route; overlap of G_c with the dataset's Task-1 gold.
Sample: cause, document excerpt, both judgments.
"""

from dataset_creation.pipeline.funnel import StageResult


def run(ctx) -> StageResult:
    raise NotImplementedError("stage relevance is not implemented yet")
