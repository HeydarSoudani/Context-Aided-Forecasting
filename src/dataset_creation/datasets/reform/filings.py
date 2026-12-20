"""SEC filings (``www.sec.gov/Archives/edgar/...-index.html``): the filing's index page, then its
primary document (the 10-K / 10-Q itself).

From sec.gov when a contact user agent is set (``sec_user_agent``, or the environment variable
``CAF_SEC_USER_AGENT``, as SEC requires), else from Wayback captures of the same two pages. A
filing is accepted when the index page names a primary document of the form in the title and
that document has ``min_words`` words.
"""

import re
from urllib.parse import urljoin, urlsplit

from dataset_creation.datasets.reform.extract import ACCEPTED, extract_html
from dataset_creation.recovery import web
from dataset_creation.schema import Doc


def host(url: str) -> str:
    return urlsplit(url).netloc.lower().removeprefix("www.")


def is_filing(url: str) -> bool:
    return host(url) == "sec.gov" and "/Archives/edgar/" in url and url.endswith("-index.html")


_FORM = re.compile(r"\b(10-K|10-Q|8-K|20-F|40-F|6-K|S-1)\b", re.I)


def primary_document(index_page: str, base: str, form: str | None) -> str | None:
    """The URL of the filing's primary document, from its index page (table "Document Format Files")."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(index_page, "html.parser")
    table = soup.find("table", attrs={"summary": "Document Format Files"}) or soup.find("table", class_="tableFile")
    if table is None:
        return None
    rows = []
    for tr in table.find_all("tr")[1:]:
        cells = tr.find_all("td")
        link = tr.find("a", href=True)
        if len(cells) >= 4 and link:
            href = link["href"].replace("/ix?doc=", "")
            rows.append((cells[3].get_text(strip=True).upper(), urljoin(base, href)))
    rows = [(t, u) for t, u in rows if u.lower().endswith((".htm", ".html", ".txt"))]
    if not rows:
        return None
    if form:
        for t, u in rows:
            if t == form.upper():
                return u
    return rows[0][1]


def _filing_page(session, url: str, published: str | None, sec_session, sec_throttle, throttle, tried: list,
                 extended: bool) -> tuple[str | None, str | None, bool]:
    """(page HTML or None, where it came from, whether a failure was transient)."""
    if sec_session is not None:
        r, status = web.fetch(sec_session, url, sec_throttle, tries=4)
        tried.append(f"sec:{status}")
        if r is not None and r.text:
            return r.text, "sec", False
    rows, answered = web.cdx(session, throttle, url, tries=6 if extended else 4)
    transient = not answered
    for stamp in reversed(rows[-(4 if extended else 2):]):   # filings do not change: latest first
        r, status = web.fetch(session, web.capture_url(stamp, url), throttle, tries=3)
        tried.append(f"wayback:{stamp}:{status}")
        transient |= status == "error"
        if r is not None and r.text:
            return r.text, f"wayback:{stamp}", False
    if not rows:
        tried.append("wayback:no_capture")
    return None, None, transient


def filing_one(session, throttle, sec_session, sec_throttle, doc: Doc, opts: dict, extended: bool):
    tried: list[str] = []
    m = _FORM.search(doc.title or "")
    form = m.group(1).upper() if m else None
    index, where, transient = _filing_page(session, doc.url, doc.published, sec_session, sec_throttle, throttle,
                                           tried, extended)
    found, verdict, words = None, "", 0
    if index is None:
        verdict = "lookup_failed" if transient else "no_capture"
    else:
        target = primary_document(index, doc.url, form)
        if target is None:
            verdict = "parse_error"
            tried.append("index:no_primary_document")
        else:
            page, where2, transient = _filing_page(session, target, doc.published, sec_session, sec_throttle,
                                                   throttle, tried, extended)
            if page is None:
                verdict = "lookup_failed" if transient else "no_capture"
            else:
                _, text = extract_html(page, whole=True)
                words = len(text.split())
                verdict = ACCEPTED if words >= opts["min_words"] else "too_short"
                if verdict == ACCEPTED:
                    found = {"text": text, "page_title": doc.title, "method": f"filing:{where2}",
                             "capture": where2.split(":", 1)[1] if ":" in where2 else None, "title_match": None,
                             "primary_document": target}
    entry = {"doc_id": doc.doc_id, "verdict": verdict, "source": "filing",
             "method": found["method"] if found else None, "capture": found["capture"] if found else None,
             "days_from_published": None, "title_match": None, "words": words, "tried": tried, "extended": extended}
    return entry, found

