"""Stage release (stage 5): the corpus D_c of each case: all its documents from before T0, chosen by date only. No
search and no LLM: it collects.

  1. collect   per case, its own documents and every usable article of its days; those judged must be there   (collect.py)
  2. write     the files below                                                                               (report.py)

Files, in data_build/5_release/<dataset>/:
  release.jsonl     one row per kept case. The articles are not listed or copied, a case has tens of thousands; they stay in the store
                    (data_build/1_corpus/news/), and the row says which they are:
                      days       the first and the last day: every stored article of these days is in the corpus (null: a dataset without news) ...
                      left_out   ... but these: the copies of one that is in it, or of a document that reports the outcome
                      own        the dataset's own documents in it
                      gold, judged   those of its documents that are gold, and that an LLM judged
                      info       the counts
  excluded.jsonl, pending.jsonl   the cases that are not kept, with the reason; no file without a row
  documents.jsonl   the dataset's own documents of all corpora, once, with their text, in the format of an article (shared/pool/store.py)

``read.corpus(row, own)`` gives the whole corpus of a case, with the texts. So the store belongs to the release: a stage corpus that changes
the articles of its days makes it old (``read.corpus`` raises when their number is another one).

Stage relevance judged only a part of them (--search-space-reduction): the best articles for each target. A document it did not judge
counts as not relevant, as in TREC; which were judged is in relevance.jsonl (``pool``), against which target in its judge.jsonl. Were the corpus only what was
judged, it would be the few articles our own search found, and the task too easy. That search is BM25, so the labels favour
it: for another retriever, judge the best documents it finds that have no label yet.

A case is searched in its own corpus only. Another case's document has no label for it, and may be from after its T0.
Never in it:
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
