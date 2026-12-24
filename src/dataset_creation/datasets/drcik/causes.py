"""Stage causes for Dr-CiK: it has no document from after the outcome (the outcome is the future series).

Why the series went the way it did is what the dataset annotates: the evidence statements of the case
(``gt_evidence``), and the supporting documents written from them. They are the passages step explain reads, in
place of articles; they say what the series is going to do, not what it did (prompts/explain/drcik.txt). The
statements are read as one passage (``<case_id>/gt_evidence``: no document of the corpus); a case without
them (split test) has its supporting documents only.

The causes and, later, the gold documents of a case thus come from the same documents: so the dataset is
made. Report it apart.
"""

import re

from dataset_creation.schema import Case, Doc
from dataset_creation.stages.causes.contract import Miss, expected
from dataset_creation.stages.reference.candidates import Candidate

MAX_CHARS = 5000
WENT = {"increase": "increase: on average the series was above its level just before the window",
        "stable": "stable: on average the series was about at its level just before the window",
        "decrease": "decrease: on average the series was below its level just before the window"}


def miss(case: Case) -> Miss:
    m = re.match(r"What will the (.+) be from (.+?) to (.+?) \(", case.question)
    question = (f"Did the {m.group(1)} increase, stay stable or decrease from {m.group(2)} to {m.group(3)}, compared with its "
                "level just before?") if m else case.question
    y = case.meta["reference"]["y"]
    return Miss(question, WENT.get(y, y), expected(case))


def passages(case: Case, docs: dict[str, Doc]) -> list[Candidate]:
    out = []
    stated = " ".join(e["evidence"].strip() for e in case.intermediate.get("gt_evidence") or [])
    if stated:
        out.append(Candidate(f"{case.case_id}/gt_evidence", case.t0, "annotation", "gt_evidence", "What is known about the series", stated))
    for ref in case.docs:
        doc = docs.get(ref.doc_id)
        if doc and ref.role == "supporting" and doc.text.strip():
            out.append(Candidate(ref.doc_id, case.t0, "own", ref.role, doc.title, doc.text.strip()[:MAX_CHARS]))
    return out
