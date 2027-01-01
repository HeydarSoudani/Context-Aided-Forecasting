"""Stage relevance (stage 4): the documents from before T0 that report a target of a case, r(d, v).

A target (``Case.targets``) is a cause, or a development of a cause. Every cause is looked for, unless its text
names a day after T0: whether it was there by then is for the documents to show.

  1. prepare the documents of the case (shared/pool/documents.py) from T0 - days_before (--days-before) to
             T0 - buffer_days: its own, and per target the best --top-k of the usable articles for its text
             (BM25, shared/search_space/select.py); every one with --search-space-reduction no       (prepare.py)
  2. judge   one call per target and document: how clearly does the document report it, 0 to 3? Only a
             3 whose quote is in the text makes a gold document                                    (judge.py)
  3. write   relevance.jsonl, excluded.jsonl, pending.jsonl; judge.jsonl, what the LLM said; funnel.json   (report.py)

So a target has a label for the documents the search found for it, and the others count as not relevant. The corpus
of the case keeps them all (stage release). A gold document of a development says that the
development was true, not that it led to the cause: that is the word of stage causes. A development without a gold
document is dropped: nothing says that it is true. A cause stays: a document from after the outcome states it.
G_c is the union of the gold documents of the case's targets; their copies are recorded with them (``copies``), and
stage release leaves them out of the corpus of the case. The dataset's own labels of its documents are not used:
they are compared with ours afterwards (``against_annotations`` of funnel.json).

A case without a gold document stays on the way to Task 2, with a label: ``info.pre_t0`` of its row is "gold",
"no_gold_passage" (none of its targets has one) or "no_target" (stage causes found nothing to look for). Whether
the last two belong in Task 2 is decided at the end, from their numbers; to drop them would leave the misses
that could be seen coming. Each cause has its own label too (``info.causes``, ``Work.evidence``), and the case
says whether all, some or none of its causes have evidence (``info.coverage``). "None" means none among the
documents judged, not that nothing could be seen. The strict subset are the cases with a gold document for a cause itself
(``by`` of ``info.causes`` is "cause").

Of a dataset whose documents are available by design (Dr-CiK) only the documents of the case are judged, whatever
their dates. Its causes come from the same documents: report it apart.

Excludes (``reason = "relevance/<reason>"``):
  judge_failed   the calls on more than a few of its pairs of a target and a document failed (pipeline/state.py
                 ``too_many_failed``): run again. Of a case with fewer, the documents whose call failed count as not judged

In funnel.json (``report.sections``): ``steps``, ``result`` (the cases by ``pre_t0`` and by
``coverage``; the causes by evidence; targets and gold documents, by
origin), ``against_annotations`` and ``llm``.
"""

from dataset_creation.pipeline.funnel import StageResult
from dataset_creation.pipeline.runner import run_steps
from dataset_creation.pipeline.state import need_llm
from dataset_creation.stages.relevance import judge, prepare, report
from dataset_creation.stages.relevance.report import apply  # noqa: F401  (the pipeline's: the case from its row)


def run(ctx) -> StageResult:
    need_llm(ctx)
    return run_steps(ctx, {"prepare": prepare.run, "judge": judge.run, "write": report.write})
