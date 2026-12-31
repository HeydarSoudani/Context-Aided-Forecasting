"""Stage causes for Dr-CiK: it has no document from after the outcome (the outcome is the future series).

Why the series went the way it did is what the dataset annotates: the evidence statements of the case
(``gt_evidence``), and the supporting documents written from them. They are the passages step extract reads, in
place of articles; they say what the series is going to do, not what it did. The
statements are read as one document (``<case_id>/gt_evidence``: no document of the corpus); a case without
them (split test) has its supporting documents only.

The causes and, later, the gold documents of a case thus come from the same documents: so the dataset is
made. Report it apart.
"""

import re

from dataset_creation.datasets.drcik.leads import evidence_id, evidence_text
from dataset_creation.schema import Case, Doc
from dataset_creation.shared.pool.documents import Document
from dataset_creation.stages.causes.contract import Miss, expected_from

WENT = {"increase": "increase: on average the series was above its level just before the window",
        "stable": "stable: on average the series was about at its level just before the window",
        "decrease": "decrease: on average the series was below its level just before the window"}


def miss(case: Case) -> Miss:
    m = re.match(r"What will the (.+) be from (.+?) to (.+?) \(", case.question)
    question = (f"Did the {m.group(1)} increase, stay stable or decrease from {m.group(2)} to {m.group(3)}, compared with its "
                "level just before?") if m else case.question
    y = case.meta["reference"]["y"]
    return Miss(question, WENT.get(y, y), str(case.reference.value), expected_from(case))


def documents(case: Case, docs: dict[str, Doc]) -> list[Document]:
    out = []
    stated = evidence_text(case)
    if stated:
        out.append(Document(evidence_id(case), case.t0, "annotation", "gt_evidence", "What is known about the series", lambda: stated))
    for ref in case.docs:
        doc = docs.get(ref.doc_id)
        if doc and ref.role == "supporting" and doc.text.strip():
            out.append(Document(ref.doc_id, case.t0, "own", ref.role, doc.title, lambda doc=doc: doc.text))
    return out
