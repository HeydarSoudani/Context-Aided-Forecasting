"""Leads of Dr-CiK (dataset_creation/shared/leads.py): its evidence statements, read together as one lead. One by one many are no
statement ("leading to higher power consumptions"), and some describe the series or tell where it goes; step extract
of stage causes reads the same passage (``evidence_id``) and quotes what is a cause.
"""

from dataset_creation.shared.leads import CAUSE, Lead
from dataset_creation.schema import Case


def evidence_id(case: Case) -> str:
    """The id of the passage of the evidence statements: no document of the corpus."""
    return f"{case.case_id}/gt_evidence"


def evidence_text(case: Case) -> str:
    return " ".join(e["evidence"].strip() for e in (case.intermediate or {}).get("gt_evidence") or [])


def leads(case: Case) -> list[Lead]:
    text = evidence_text(case)
    return [Lead("gt_evidence", CAUSE, text, doc_ids=(evidence_id(case),))] if text else []
