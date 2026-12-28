"""Leads of WorldReasoner (dataset_creation/shared/leads.py): the events of its hindsight graphs, key events and others, each with its
date and articles. They explain the outcome, not why it was unexpected, and some are the outcome itself: which of them led
to a cause is asked in stage causes, step link. It has no annotation of what was expected.
"""

from dataset_creation.shared.leads import EVENT, Lead
from dataset_creation.schema import Case


def leads(case: Case) -> list[Lead]:
    return [Lead(e["id"], EVENT, e["title"] or "", e["occurred"], e["description"] or "", tuple(e["doc_ids"]), key=bool(e["is_key_event"]))
            for e in (case.intermediate or {}).get("events") or []]
