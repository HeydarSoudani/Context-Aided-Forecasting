"""Companies' own revenue guidance for the current quarter, quoted from ReFoRM's part of the merged pool.

Nvidia, Meta and Amazon give a figure or a range for the next quarter with every report; reports, call
transcripts, filings and news that repeat it are in the pool. One pass over ReFoRM's documents and the articles its cases
selected (not what other datasets brought: y_hat would change with them) finds the sentences in documents that name the company in their title, in a form only guidance has: a range of
total revenue (Meta, Amazon), "$X billion, plus or minus 2%" (Nvidia). Revenue of a part of the company
or of a full year is left out. The result is kept for the present version of this part (1_articles/guidance/<version>.jsonl).
A single article can be wrong or late: ``of_quarter`` takes the range most documents give.
"""

import re
from collections import Counter
from datetime import date, timedelta
from functools import lru_cache

from dataset_creation.shared.pool.store import POOL_ROOT, Texts, ids_of, part_version, pool_index
from utils.io import iter_jsonl, write_jsonl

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


def _scan() -> list[dict]:
    index, out = pool_index(ids_of("reform")), []
    texts = Texts(index)
    for doc_id, entry in index.items():
        companies = [company for company, name in COMPANIES.items() if name.search(entry.title or "")]
        row = texts.row(doc_id) if companies else {}
        for company in companies if row.get("date") else ():
            hit = _find(row["content"], company)
            if hit:
                out.append({"company": company, "date": row["date"], "doc_id": doc_id, "title": row["title"], **hit})
    texts.close()
    return sorted(out, key=lambda r: (r["company"], r["date"], r["doc_id"]))


@lru_cache(maxsize=1)
def statements() -> list[dict]:
    """Every guidance statement of ReFoRM's part of the pool: {company, date, doc_id, title, low, high (in billions), quarter, quote}."""
    version = part_version("reform")
    if version is None:
        return []
    path = POOL_ROOT / "guidance" / f"{version}.jsonl"
    if not path.is_file():
        write_jsonl(path, _scan())
        for old in set(path.parent.glob("*.jsonl")) - {path}:   # of a pool that is no more
            old.unlink(missing_ok=True)
    return list(iter_jsonl(path))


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
