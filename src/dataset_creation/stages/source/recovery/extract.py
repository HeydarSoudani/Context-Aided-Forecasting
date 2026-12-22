"""The text of a fetched page, and whether it is the document we looked for.

Extraction: an article's main text with trafilatura (boilerplate removed; the page's block
text when trafilatura finds little), a PDF's text with pypdf, a filing's whole body without its
hidden inline-XBRL header.

For a release without text hashes (ReFoRM; unlike WorldReasoner), a page cannot be proven to be
the one the authors read. ``judge`` accepts a page (``verified``) when its extracted text has at least
``min_words`` words and, if the document has a title, at least ``min_title_match`` of the
title's words occur in the page's title or opening text; else ``too_short`` or ``title_mismatch``.
"""

import re

from dataset_creation.schema import Doc

ACCEPTED = "verified"

_DROP = "script, style, noscript, svg, nav, footer, aside, form, iframe, button"
_BLOCK = ["p", "div", "tr", "li", "table", "section", "article", "blockquote", "pre", "dt", "dd",
          "h1", "h2", "h3", "h4", "h5", "h6"]
_HIDDEN = re.compile(r"display\s*:\s*none", re.I)


def block_text(node) -> str:
    """The node's text with a line per block element; inline elements (spans, small caps, links)
    stay inside their line, and table cells are joined by a space."""
    for br in node.find_all("br"):
        br.replace_with("\n")
    for el in node.find_all(["td", "th"]):
        el.append(" ")
    for el in node.find_all(_BLOCK):
        el.append("\n")
    lines = [" ".join(line.split()) for line in node.get_text("").splitlines()]
    return "\n".join(line for line in lines if line)


def _soup_title(soup) -> str:
    meta = soup.find("meta", attrs={"property": "og:title"}) or soup.find("meta", attrs={"name": "twitter:title"})
    title = (meta.get("content") if meta else "") or (soup.title.get_text(" ", strip=True) if soup.title else "")
    if not title and soup.find("h1"):
        title = soup.find("h1").get_text(" ", strip=True)
    return " ".join((title or "").split())


def extract_html(page: str, whole: bool = False) -> tuple[str, str]:
    """(page title, main text) of an HTML page.

    An article: trafilatura's main text (boilerplate removed); when it finds less than
    ``50`` words, the block text of the article container. ``whole`` (an SEC filing): the block
    text of the body, without the hidden inline-XBRL header."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(page, "html.parser")
    title = _soup_title(soup)
    if not whole:
        import trafilatura

        text = trafilatura.extract(page, include_comments=False, include_tables=True, favor_recall=True) or ""
        if len(text.split()) >= 50:
            return title, "\n\n".join(line.strip() for line in text.splitlines() if line.strip())
    for element in soup.select(_DROP):
        element.decompose()
    for element in soup.find_all(lambda t: t.name in ("ix:header",) or _HIDDEN.search(t.get("style") or "")):
        element.decompose()
    if not whole:
        for header in soup.find_all("header"):
            if header.find_parent(["article", "main"]) is None:
                header.decompose()
    container = (soup.body if whole else None) or soup.find("article") or soup.find("main") \
        or soup.find(attrs={"role": "main"}) or soup.body or soup
    return title, block_text(container)


def extract_pdf(content: bytes, max_pages: int = 80) -> tuple[str, str]:
    """(document title, text) of a PDF: the text of its first ``max_pages`` pages."""
    import io

    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(content))
    title = str((reader.metadata or {}).get("/Title") or "") if reader.metadata else ""
    pages = [(page.extract_text() or "") for page in reader.pages[:max_pages]]
    lines = [" ".join(line.split()) for text in pages for line in text.splitlines()]
    return " ".join(title.split()), "\n".join(line for line in lines if line)


def is_pdf(response) -> bool:
    return "pdf" in (response.headers.get("Content-Type") or "").lower() or response.content[:5] == b"%PDF-"


def extract(response, whole: bool = False) -> tuple[str, str]:
    """(title, text) of a fetched page, HTML or PDF."""
    if is_pdf(response):
        return extract_pdf(response.content)
    return extract_html(response.text, whole)


_WORD = re.compile(r"[a-z0-9]+")
_STOP = {"the", "and", "for", "with", "from", "that", "this", "are", "was", "has", "have", "its", "into", "over",
         "after", "amid", "about", "will", "says", "said", "new", "inc", "com"}


def title_words(title: str) -> set[str]:
    """The words of a title that count, without the outlet's name after a last " - " / " | "."""
    parts = re.split(r"\s+[-|–—]\s+", title)
    if len(parts) > 1 and len(parts[-1].split()) <= 4:
        title = " - ".join(parts[:-1])
    return {w for w in _WORD.findall(title.lower()) if len(w) > 2 and w not in _STOP}


def title_match(title: str, page_title: str, text: str) -> float | None:
    """Share of the title's words in the page's title and opening text; None without a usable title."""
    wanted = title_words(title)
    if len(wanted) < 2:
        return None
    seen = set(_WORD.findall(f"{page_title} {text[:4000]}".lower()))
    return round(len(wanted & seen) / len(wanted), 2)


def judge(doc: Doc, page_title: str, text: str, opts: dict) -> tuple[str, float | None]:
    score = title_match(doc.title, page_title, text)
    if len(text.split()) < opts["min_words"]:
        return "too_short", score
    if score is not None and score < opts["min_title_match"]:
        return "title_mismatch", score
    return ACCEPTED, score

