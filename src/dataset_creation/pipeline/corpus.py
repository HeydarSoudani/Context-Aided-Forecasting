"""Stage corpus (stage 1): this dataset's part of the merged corpus, and its coverage. NOT IMPLEMENTED.

The merged corpus (``corpora/store.py``) is shared by all datasets and built in parts:
one part per dataset (its own documents) and one per external corpus (``corpora/``).
Running this stage for a dataset adds or replaces only that dataset's part, and adds
an external part of ``corpus.external`` only if it is missing.

  1. Part: the dataset's documents (``source/documents.jsonl``, ids ``<dataset>/<local id>``).
  2. Dates: availability = max(published, crawled). A document without one is kept and
     marked undated: it never enters a pre-T0 pool unless ``available_by_design``, and
     can feed stage causes only if it reports the outcome.
  3. Duplicates across parts (same URL, else same normalised text) are linked, not deleted.
  4. Coverage: per case, the dated documents on its topic in the ``corpus.coverage_days``
     before T1 (T0 is not known yet).

Excludes: none for now (a case without coverage is counted, not excluded).
Metrics: documents per part; dated share and date range per part; duplicates linked;
cases with coverage, and documents per case (quartiles).
"""

from dataset_creation.pipeline.funnel import StageResult


def run(ctx) -> StageResult:
    raise NotImplementedError("stage corpus is not implemented yet")
