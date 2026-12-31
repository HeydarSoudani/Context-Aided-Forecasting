"""Documents whose date may be wrong, by the dates their text names: for the funnels of stage questions (documents that came with
their text) and stage articles (those whose text it recovered)."""

import re
from datetime import date

from dataset_creation.schema import Case, Doc

MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
FULL_DATE = re.compile(r"\b(" + "|".join(MONTHS) + r")[a-z]*\.? (\d{1,2})(?: to \d{1,2})?,? (20\d\d)\b", re.I)
LATER_DAYS, MOST_LISTED = 7, 100


def names_later_date(doc: Doc) -> bool:
    """Does the text name a full date more than ``LATER_DAYS`` days after the document's own?"""
    if not doc.available:
        return False
    for month, d, year in FULL_DATE.findall(doc.text):
        try:
            named = date(int(year), MONTHS.index(month.lower()) + 1, int(d))
        except ValueError:
            continue
        if (named - date.fromisoformat(doc.available)).days > LATER_DAYS:
            return True
    return False


def dates_to_check(cases: list[Case], docs: list[Doc]) -> dict:
    """The documents whose text names a later date, the supporting ones first: their date may be wrong, or
    the text speaks of something planned. To look at by hand; nothing is changed."""
    supporting = {r.doc_id for c in cases for r in c.docs if r.role == "supporting"}
    found = sorted((d.doc_id for d in docs if not d.available_by_design and names_later_date(d)), key=lambda i: (i not in supporting, i))
    return {"n": len(found), "supporting": sum(i in supporting for i in found), "first": found[:MOST_LISTED]}
