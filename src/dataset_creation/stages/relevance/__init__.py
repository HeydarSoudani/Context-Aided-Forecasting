"""Stage relevance (stage 4): the documents from before T0 that report a target of a case, r(d, v).

A target (``Case.targets``) is a cause, or a development of a cause. Every cause is looked for, unless its text
names a day after T0: whether it was there by then is for the documents to show.

  1. pool    per target, the documents to judge: the best of a BM25 search with the target's text (half of them
             from the weeks before T0), and the best of one with the question alone, dated from T0 -
             window_days to T0 - buffer_days                                                      (pool.py)
  2. judge   prompt 4, one call per target and document: how far does the document report it, 0 to 3? Only a
             3 whose quote is in the text makes a gold document                                    (judge.py)
  3. write   relevance.jsonl (one row per case), cases/<case>.json (to read), funnel.json         (report.py)

The search with the question alone is there so that the labels do not only hold what the wording of a target
finds; each document keeps the searches that found it (``routes``). A hypothesised development without a gold
document is dropped: nothing says that it is true. A stated one stays, as something no document of the corpus
reports. G_c is the union of the gold documents of the case's targets; their
copies in the corpus are recorded with them (``copies``) and count as relevant in the release. The dataset's own labels
of its documents are not used.

A case without a gold document stays on the way to Task 2, with a label: ``info.pre_t0`` of its row is "gold",
"no_gold_passage" (none of its targets has one) or "no_target" (stage causes found nothing to look for). Whether
the last two belong in Task 2 is decided at the end, from their numbers; to drop them would leave the misses
that could be seen coming. Each cause has its own label too (``info.causes``, ``Work.evidence``), and the case
says whether all, some or none of its causes have evidence (``info.coverage``). "None" means none found in this
corpus by these searches, not that nothing could be seen.

A dataset whose documents are available by design (Dr-CiK) is searched in the documents of the case only,
whatever their dates. Its causes come from the same documents: report it apart.

Excludes (``task2_excluded = "relevance/<reason>"``):
  judge_failed   no target has a gold document, and LLM calls on the case failed: run again

In funnel.json (``report.sections``): ``steps``, ``result`` (the cases by ``pre_t0`` and by
``coverage``; the causes by evidence; targets and gold documents, by
origin; gold by route), ``llm``, ``to_read``.
"""

from dataset_creation.pipeline.funnel import StageResult
from dataset_creation.pipeline.runner import run_steps
from dataset_creation.pipeline.state import need_llm
from dataset_creation.stages.relevance import judge, pool, report
from dataset_creation.stages.relevance.report import apply  # noqa: F401  (the pipeline's: the case from its row)


def run(ctx) -> StageResult:
    need_llm(ctx)
    return run_steps(ctx, {"pool": pool.run, "judge": judge.run, "write": report.write})
