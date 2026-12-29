"""Stage questions, step complete, for Dr-CiK: a date for every document (nothing is fetched).

The release gives its synthetic documents no date; the benchmark hands them all to the forecaster at
forecast time (``available_by_design``). Many state an in-world date in their header ("DATE: October
24, 2023", "**Date:** March 2026"). ``apply`` gives every document a date, ``meta.date_source`` says
where it came from:

  in_text            the header date (a month only: its last day), on or before the case's forecast
                     date (``question_start``, the end of the history)
  by_design          no header date (or one we cannot read: "Q4 2024", "[REDACTED]"): the forecast date
  in_text_after      a header date after the forecast date. Kept as the forecast date and flagged, not
                     taken out: these dates are artefacts of the generating model, not a timeline.
                     "October 24, 2023" alone heads 93 documents (the model's "today"), supporting
                     ones among them, of series that end in 2018 or 2021. 1,348 of the 3,587 header
                     dates fall after the forecast date (checked 2026-12-21). Taking those out of
                     the pre-forecast ones would take out gold evidence.

``published`` holds the date and ``available_by_design`` stays true; ``meta.header_date`` keeps the
date the text states. The case lists ``"doc_dates"`` in ``derived``.
"""

import calendar
import re
from collections import Counter
from datetime import datetime

from dataset_creation.schema import Case, Doc

DEFAULTS = {"enabled": True}
FETCHES = False   # nothing to fetch: stage questions's step complete only applies

HEADER = re.compile(r"(?im)^[\s#*_>|-]*(?:date(?: of (?:issue|report))?|dated|issued(?: on)?|report date|"
                    r"effective date|as of)\s*[:*_\-–]+\s*[*_]*\s*([^\n|]{4,60})")
DAY_FORMATS = ("%B %d, %Y", "%B %d %Y", "%d %B %Y", "%Y-%m-%d", "%b %d, %Y", "%b. %d, %Y", "%d %b %Y", "%m/%d/%Y")
MONTH_FORMATS = ("%B %Y", "%b %Y")
HEAD_CHARS = 800   # the header: where a memo or report states its date


def header_date(text: str) -> str | None:
    """The date a document's header states (YYYY-MM-DD; a month alone: its last day), else None."""
    m = HEADER.search(text[:HEAD_CHARS])
    if not m:
        return None
    s = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", re.sub(r"[*_`]", "", m.group(1))).strip().rstrip(".,;")
    for cut in range(len(s), 5, -1):   # the date is a prefix of the rest of the line
        head = s[:cut].strip().rstrip(",")
        for f in DAY_FORMATS:
            try:
                return datetime.strptime(head, f).date().isoformat()
            except ValueError:
                pass
        for f in MONTH_FORMATS:
            try:
                d = datetime.strptime(head, f).date()
                return d.replace(day=calendar.monthrange(d.year, d.month)[1]).isoformat()
            except ValueError:
                pass
    return None


def fetch(cases: list[Case], docs: list[Doc], opts: dict, budget, online) -> dict:
    return {"finished": True}


def apply(cases: list[Case], docs: list[Doc]) -> None:
    by_id = {d.doc_id: d for d in docs}
    for case in cases:
        forecast = case.question_start
        for ref in case.docs:
            doc = by_id.get(ref.doc_id)
            if doc is None or forecast is None:
                continue
            stated = header_date(doc.text)
            doc.meta["header_date"] = stated
            if stated and stated <= forecast:
                doc.published, doc.meta["date_source"] = stated, "in_text"
            else:
                doc.published = forecast
                doc.meta["date_source"] = "in_text_after" if stated else "by_design"
        if "doc_dates" not in case.derived:
            case.derived.append("doc_dates")


def report(cases: list[Case], docs: list[Doc], opts: dict) -> dict:
    sources = Counter(d.meta.get("date_source") for d in docs)
    common = Counter(d.meta.get("header_date") for d in docs if d.meta.get("date_source") == "in_text_after")
    return {"documents": len(docs), "date_source": dict(sources.most_common()),
            "most_common_dates_after_forecast": dict(common.most_common(5))}


def summary(metrics: dict) -> str:
    s = metrics["date_source"]
    return (f"{metrics['documents']:,} documents dated: {s.get('in_text', 0):,} from their header, "
            f"{s.get('by_design', 0):,} at the forecast date, {s.get('in_text_after', 0):,} with a header date "
            "after the forecast date (kept at the forecast date, flagged)")
