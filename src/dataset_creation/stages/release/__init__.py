"""Stage release (stage 5): the corpus D_c of each case: all its documents from before T0, chosen by date only. No
search and no LLM: it collects.

  1. collect   per case, its own documents and every usable article of its days; those judged must be there   (collect.py)
  2. write     the files below, and cases/<case>.json (to read)                             (report.py)

Files, in data_build/5_release/<dataset>/:
  documents.jsonl   every document of a case's corpus, once, as an article is stored (shared/pool/store.py)
  release.jsonl      one row per case: {"case_id", "status", "reason", "docs" (its document ids, by date), "info"}

Stage relevance judged only a part of them (--search-space-reduction): the best articles for each target. A document it did not judge
counts as not relevant, as in TREC; which were judged, and for which target, is in relevance.jsonl (``pool``, ``judged``). Were the corpus only what was
judged, it would be the few articles our own search found, and the task too easy. That search is BM25, so the labels favour
it: for another retriever, judge the best documents it finds that have no label yet.

A case is searched in its own ``docs`` only. Another case's document has no label for it, and may be from after its T0.
Never in ``docs``:
  - a document from outside T0 - days_before .. T0 - buffer_days, so nothing from after T0 (what stage causes read)
  - the copies of one that is there: they have its text (those of a gold document: ``copies`` of relevance.jsonl)
A document available by design (Dr-CiK) has no such days. A judged document that is not in the corpus is an error.

A case stage causes found nothing to look for in (``info.pre_t0`` of relevance is "no_target") has a corpus too, without a
judged document, and is counted.

Excludes (``reason = "release/<reason>"``):
  judge_failed   calls of stage relevance on the case failed: some documents have no label. Run relevance again, then this
"""

from dataset_creation.pipeline.funnel import StageResult
from dataset_creation.pipeline.runner import run_steps
from dataset_creation.stages.release import collect, report
from dataset_creation.stages.release.report import apply  # noqa: F401  (the pipeline's: the case from its row)


def run(ctx) -> StageResult:
    return run_steps(ctx, {"collect": collect.run, "write": report.write})
