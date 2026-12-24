"""Stage relevance (stage 4): the pre-T0 documents relevant to each development of a
cause (stage causes), r(d, v). NOT IMPLEMENTED.

  1. Pre-T0 cut: documents of the merged corpus with availability < T0 -
     ``relevance.buffer_days``; undated documents are out unless ``available_by_design``.
  2. Pool per case, from several routes so that the labels do not build the corpus:
     question-only queries, development queries, more than one retriever
     (``relevance.retrievers``), and the dataset's own gold documents. Each pooled
     document keeps the routes that found it.
  3. Judge r(d, v) (LLM, ``relevance.judges``): the judge sees the development and the
     document, never y, y_hat or the cause. Gold for a development when all judges say relevant;
     disagreements are logged for a human check.
  4. G_c = union over the developments of the case's causes, stated and hypothesised;
     a hypothesised one without a gold document is dropped. The dataset's gold documents are judged like
     any other: their Task-1 label is not reused.

Excludes: no_gold_document (no development has a gold document).
Metrics: pool size per case; gold documents per development, by origin; those without gold; agreement
between judges; gold by route; overlap of G_c with the dataset's Task-1 gold.
Sample: development, document excerpt, both judgments.
"""

from dataset_creation.pipeline.funnel import StageResult


def run(ctx) -> StageResult:
    raise NotImplementedError("stage relevance is not implemented yet")
