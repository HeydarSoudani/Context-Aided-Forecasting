"""Stage corpus (stage 5): the corpus D_c of each case, exactly the documents stage relevance judged for it. No
search and no LLM: it collects.

  1. collect   per case, the documents stage relevance judged against every target, checked   (collect.py)
  2. write     the files below, and cases/<case>.json (to read)                             (report.py)

Files, in data_build/5_corpus/<dataset>/:
  documents.jsonl   every document of a case's corpus, once, as an article is stored (shared/pool/store.py)
  corpus.jsonl      one row per case: {"case_id", "task2_excluded", "docs" (its document ids, by date), "info"}

A case is searched in its own ``docs`` only. Another case's document has no label for it, and may be from after its T0.
Never in ``docs``:
  - a document from outside T0 - days_before .. T0 - buffer_days, so nothing from after T0 (what stage causes read)
  - the copies of a judged document: they have its text but no label of their own (``copies`` of relevance.jsonl)
Both are checked, and an error: they would be a fault of stage relevance, not of the case. A document available by
design (Dr-CiK) has no such days.

A case stage causes found nothing to look for in (``info.pre_t0`` of relevance is "no_target") had no document
judged: its corpus is empty, and it is counted.

Excludes (``task2_excluded = "corpus/<reason>"``):
  judge_failed   calls of stage relevance on the case failed: some documents have no label. Run relevance again, then this
"""

from dataset_creation.pipeline.funnel import StageResult
from dataset_creation.pipeline.runner import run_steps
from dataset_creation.stages.corpus import collect, report
from dataset_creation.stages.corpus.report import apply  # noqa: F401  (the pipeline's: the case from its row)


def run(ctx) -> StageResult:
    return run_steps(ctx, {"collect": collect.run, "write": report.write})
