"""Stage corpus: the per-case corpus D_c of documents available at T0. NOT IMPLEMENTED.

  1. Candidates: documents of the dated corpus (``corpora/``) on the case's topic,
     from ``corpus.window_days`` before T0 up to T0.
  2. Date rule: availability = max(published, crawled) < T0 - ``corpus.buffer_days``;
     a page crawled after T0 is dropped even if its declared date is earlier.
  3. Leakage judge (LLM, 0-4, sidebars and related-article boilerplate stripped first):
     drop pages scoring above ``corpus.leakage_max_score`` (they disclose the outcome
     or a cause). Count what it removes.

Writes ``pre_t0_doc_ids``; document texts stay in the corpus store.
"""

from dataset_creation.pipeline.funnel import StageResult


def run(ctx) -> StageResult:
    raise NotImplementedError("stage corpus is not implemented yet")
