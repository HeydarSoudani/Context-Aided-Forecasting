"""Stage relevance: r(d, k) for pre-T0 documents and causes; the gold sets. NOT IMPLEMENTED.

  - Task 2: grade each document of D_c against each knowable cause, blind (the judge
    sees the cause and the document, not y or y_hat). Two judges
    (``relevance.judges``), a document is gold for a cause when both say relevant;
    disagreements are logged for human spot checks. G_c = union over causes.
  - Task 1: grade each document of D_c for helping predict y (question + document).

Drops: no_gold_document (a knowable cause with no pre-T0 evidence becomes
non-target; a case with no target cause left is dropped).
"""

from dataset_creation.pipeline.funnel import StageResult


def run(ctx) -> StageResult:
    raise NotImplementedError("stage relevance is not implemented yet")
