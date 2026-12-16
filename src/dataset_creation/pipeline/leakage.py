"""Stage leakage: probes of parametric leakage. NOT IMPLEMENTED.

  - Closed-book outcome probe: can a model answer y with no documents?
  - Closed-book cause probe: given the question, y_hat and y, can it name the causes?
  - Entity-masked variant of both.

Flags cases (``meta.leakage``), drops none: results are reported per model cutoff
(cases before / after the evaluated models' effective knowledge cutoff).
"""

from dataset_creation.pipeline.funnel import StageResult


def run(ctx) -> StageResult:
    raise NotImplementedError("stage leakage is not implemented yet")
