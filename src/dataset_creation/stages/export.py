"""Stage export: write the release under ``data/<dataset>/``. NOT IMPLEMENTED.

    task1/queries.jsonl     {"id", "question", "background", "t0", "answer", "answer_type"}
    task1/qrels.txt         TREC: qid 0 docid rel
    task2/cases.jsonl       {"id", "question", "t0", "t1", "reference", "answer", "deviation",
                             "causes": [{"id", "text", "developments": [{"id", "text", "origin"}]}], "distractor_causes": [...]}
    task2/qrels_causes.txt  qid target_id docid rel  (a target: a development, or a cause)
    task2/qrels.txt         TREC: qid 0 docid rel  (G_c)
    corpus/                 per case its document ids (stage corpus: a case is searched in its own only), and the
                            documents' dates and rebuild metadata (no copyrighted text)
    stats.json              from the dataset's funnel.json of every stage

Task 1 takes every case of the build file; Task 2 the cases with ``task2_excluded``
unset. The copies of a gold document (``gold_copies``) are not in the corpus. To decide: the corpus of a case
that is in Task 1 only, which stage relevance never judged (the pool has its articles).
Task-1 qrels are the dataset's own supporting documents (``docs``, role supporting).
"""

from dataset_creation.pipeline.funnel import StageResult


def run(ctx) -> StageResult:
    raise NotImplementedError("stage export is not implemented yet")
