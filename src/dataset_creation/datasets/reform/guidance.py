"""Companies' own revenue guidance for the current quarter, quoted from the documents of ReFoRM's cases.

Nvidia, Meta and Amazon give a figure or a range for the next quarter with every report; reports, call
transcripts, filings and news repeat it. One pass over ReFoRM's own documents and the articles stage reference found for its
cases (stages/reference/search.py) finds the sentences in documents that name the company in their title, in a form only guidance has: a range of
total revenue (Meta, Amazon), "$X billion, plus or minus 2%" (Nvidia). Revenue of a part of the company
or of a full year is left out. The result is kept while these files stay the same (1_reference/reform/guidance.json).
A single article can be wrong or late: ``of_quarter`` takes the range most documents give.

Guidance is given with the results of the quarter before, some 85 to 110 days before those it is about. With fewer
``--days-before`` than that, it is too early to be T0 and is not used: the case is open (reference.py).
"""

import re
from collections import Counter
from datetime import date, timedelta
from functools import lru_cache

from dataset_creation.external.lookup import text_key
from dataset_creation.schema import Doc
from dataset_creation.shared.pool.store import own_documents_file, search_dir, search_files
from utils.io import file_signature, iter_jsonl, read_json, write_json

COMPANIES = {"NVDA": re.compile(r"nvidia|nvda", re.I), "META": re.compile(r"\bmeta\b(?! materials)|facebook", re.I),
             "AMZN": re.compile(r"\bamazon|\bamzn", re.I)}
_SAYS = r"\b(?:expect(?:s|ed|ing)?|forecast(?:s|ing)?|project(?:s|ed|ing)?|guid(?:es|ed|ing|ance)|outlook)\b"
_REVENUE = r"(?:revenues?|sales)\b"
_GAP = r"[^.\n$;]{0,90}?"
_NUMBER = r"(?:US)?\$\s?(\d+(?:\.\d+)?)\s*(?:B\b|billion|billon)?"
_LEAD = rf"(?:{_SAYS}{_GAP}\b{_REVENUE}|\b{_REVENUE}{_GAP}{_SAYS}){_GAP}"
_RANGE = re.compile(rf"{_LEAD}{_NUMBER}\s*(?:to|and|-|–|—)\s*(?:(?:US)?\$)?\s?(\d+(?:\.\d+)?)\s*(?:B\b|billion|billon)", re.I)
_ABOUT = re.compile(rf"{_LEAD}{_NUMBER}()[\s,(]*(?:plus or minus|plus-or-minus|\+\s?/\s?-|±|give or take)\s*(?:2|two)\b", re.I)
PATTERNS = {"NVDA": _ABOUT, "META": _RANGE, "AMZN": _RANGE}
_OTHER = re.compile(r"\b(?:aws|cloud|advertis\w+|data ?cent\w+|gaming|full[- ]year|fiscal year|analysts?|consensus|street|"
                    r"operating|income|expenses?|capital|capex)\b", re.I)
_QUARTER = re.compile(r"\b(?:(first|second|third|fourth)[- –]?(?:fiscal[- ])?quarter|q([1-4])|([1-4])q)\b", re.I)
_NAMES = ("first", "second", "third", "fourth")
WINDOW = 80   # guidance for a quarter comes with the report of the one before: at most this many days before its end


def _find(text: str, company: str) -> dict | None:
    for m in PATTERNS[company].finditer(text):
        if _OTHER.search(m.group(0)):
            continue
        low, high = float(m.group(1)), float(m.group(2) or m.group(1))
        if not low <= high <= 1.15 * low:
            continue
        start = max(text.rfind(".", 0, m.start()), text.rfind("\n", 0, m.start())) + 1
        named = [_NAMES.index(a.lower()) if a else int(b or c) - 1 for a, b, c in _QUARTER.findall(text[start:m.end()])]
        if len(set(named)) > 1:   # two quarters in one sentence: whose range it is needs reading
            continue
        return {"low": low, "high": high, "quarter": _NAMES[named[0]] if named else None,
                "quote": re.sub(r"\s+", " ", text[start:m.end()]).strip()}
    return None


def _documents():
    """(id, day, title, text) of ReFoRM's own documents, then of the articles found for its cases that are no copy of one."""
    seen = set()
    for raw in iter_jsonl(own_documents_file("reform")):
        doc = Doc(**raw)
        seen.add(text_key(doc.text))
        yield doc.doc_id, doc.available, doc.title, doc.text
    for path in search_files("reform"):
        for row in iter_jsonl(path):
            key = text_key(row["content"])
            if key not in seen:
                seen.add(key)
                yield row["id"], row["date"], row["title"], row["content"]


def _scan() -> list[dict]:
    out = []
    for doc_id, day, title, text in _documents():
        for company, name in COMPANIES.items():
            hit = _find(text, company) if day and name.search(title or "") else None
            if hit:
                out.append({"company": company, "date": day, "doc_id": doc_id, "title": title, **hit})
    return sorted(out, key=lambda r: (r["company"], r["date"], r["doc_id"]))


@lru_cache(maxsize=1)
def statements() -> list[dict]:
    """Every guidance statement: {company, date, doc_id, title, low, high (in billions), quarter, quote}."""
    files = {f.name: file_signature(f) for f in (own_documents_file("reform"), *search_files("reform")) if f.is_file()}
    path = search_dir("reform").parent / "guidance.json"
    kept = read_json(path) if path.is_file() else {}
    if kept.get("files") != files:
        kept = {"files": files, "statements": _scan() if files else []}
        write_json(path, kept)
    return kept["statements"]


def of_quarter(company: str, end: str) -> list[dict]:
    """The statements about the quarter that ends on ``end``: dated in its last ``WINDOW`` days, naming no
    other quarter, with the range most of them give."""
    first = (date.fromisoformat(end) - timedelta(days=WINDOW)).isoformat()
    month = int(end[5:7])
    quarter = _NAMES[(month - 2) // 3 if month > 1 else 3] if company == "NVDA" else _NAMES[(month - 1) // 3]
    rows = [s for s in statements() if s["company"] == company and first <= s["date"] <= end and s["quarter"] in (None, quarter)]
    if not rows:
        return []
    given = Counter((s["low"], s["high"]) for s in rows).most_common(1)[0][0]
    return [s for s in rows if (s["low"], s["high"]) == given]
