"""WorldReasoner's text hashes: is a fetched page the text the authors kept?

The release gives, per article, SHA-256 hashes of the text spans its authors kept. A span is
accepted only when its hash matches, so the recovered text is exactly the authors' text or nothing.

  extraction     the page as Markdown, the way the authors' static extractor does it (bs4 +
                 markdownify on <article> / <main> / <body>), plus the whole body as a second rendering;
  verification   ``exact`` when the whole normalised page hashes to the release's value; else each
                 span is searched at word starts and accepted on a hash match.

The normalisation and the span search follow the release's own code (github.com/cyzus/worldreasoner,
MIT: ``article_normalizer.py``, ``web_fetch.py``, ``verify_rehydration.py``); they have to, or no
hash would match.
"""

import hashlib
import html
import re
from collections import defaultdict

# ── the release's normalisation (article-normalizer-v5) ─────────────────────────────
_MD_IMAGE = re.compile(r"!\[([^\]\r\n]*)\]\([^)\r\n]*\)")
_MD_LINK = re.compile(r"\[([^\]\r\n]+)\]\([^)\r\n]*\)")
_HTML_TAG = re.compile(r"</?[A-Za-z][^>\r\n]*>")
_MD_HEADING = re.compile(r"(?m)^\s{0,3}#{1,6}\s+")
_MD_LIST = re.compile(r"(?m)^\s*[-+*]\s+")
_FOLD = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'", "\u2032": "'", "\u00b4": "'", "\u02bc": "'", "`": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u201f": '"', "\u2033": '"',
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2015": "-", "\u2212": "-",
    "\u00ad": "", "\u200b": "", "\u200c": "", "\u200d": "", "\ufeff": "", "\u2060": "",
    "\u00a0": " ", "\u2009": " ", "\u202f": " ", "\u2002": " ", "\u2003": " ", "\u200a": " ",
    "\u2026": "\ue000",
})


def normalize_text(content: str) -> str:
    content = content.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    content = "\n".join(line.rstrip() for line in content.splitlines())
    return re.sub(r"\n{4,}", "\n\n\n", content).strip()


def normalize_for_traceability(text: str) -> str:
    visible = html.unescape(text or "")
    visible = _MD_IMAGE.sub(r"\1", visible)
    visible = _MD_LINK.sub(r"\1", visible)
    visible = _HTML_TAG.sub(" ", visible)
    visible = _MD_HEADING.sub("", visible)
    visible = _MD_LIST.sub("", visible)
    visible = visible.replace("**", "").replace("__", "").replace("~~", "").replace("`", "")
    visible = visible.translate(_FOLD).replace("\ue000", "...")
    return " ".join(visible.split())


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ── extraction (the release's static_html_markdown) ─────────────────────────────────
def renderings(page: str) -> list[str]:
    """The page as Markdown: the article container first, then the whole body."""
    from bs4 import BeautifulSoup
    from markdownify import markdownify

    soup = BeautifulSoup(page, "html.parser")
    for br in soup.find_all("br"):
        br.insert_before("\n")
        br.unwrap()
    for image in soup.find_all("img"):
        if str(image.get("src", "")).lower().startswith("data:"):
            image.replace_with(image.get("alt", ""))
    for element in soup.select("script, style, nav, footer, aside, form, svg, noscript"):
        element.decompose()
    for header in soup.find_all("header"):
        if header.find_parent(["article", "main"]) is None:
            header.decompose()
    out = []
    container = soup.find("article") or soup.find("main") or soup.find(attrs={"role": "main"}) or soup.body
    for node in (container, soup.body):
        if node is not None:
            text = markdownify(str(node), heading_style="ATX").strip()
            if text and text not in out:
                out.append(text)
    return out


# ── verification ────────────────────────────────────────────────────────────────────
def locate(text: str, spans: list[dict], todo: set[int], key: str) -> dict[int, int]:
    """Span index -> start offset in ``text``, for the spans whose hash matches a window."""
    by_len: dict[int, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for i in todo:
        s = spans[i]
        by_len[s["trace_len"] if key == "trace_sha256" else s["span"][1] - s["span"][0]][s[key]].append(i)
    starts = [0] + [i + 1 for i, ch in enumerate(text) if ch in (" ", "\n")]
    found, n = {}, len(text)
    for length, wanted in by_len.items():
        remaining = set(wanted)
        for p in starts:
            if not remaining or p + length > n:
                break
            h = sha(text[p:p + length])
            if h in remaining:
                for i in wanted[h]:
                    found[i] = p
                remaining.discard(h)
    return found


def verify(markdown: str, manifest: dict, spans: list[dict], have: dict[int, str]) -> str:
    """Add the spans this rendering verifies to ``have``; returns "exact" on a full-page match."""
    norm = normalize_text(markdown)
    if sha(norm) == manifest["normalized_content_hash"]:
        pieces = [norm[a:b] for a, b in manifest["retained_char_spans"]]
        if sha("\n\n".join(pieces)) == manifest["rehydrated_sha256"]:
            have.update(enumerate(pieces))
            return "exact"
    trace = normalize_for_traceability(norm)
    todo = set(range(len(spans))) - set(have)
    for i, p in locate(trace, spans, todo, "trace_sha256").items():
        have[i] = trace[p:p + spans[i]["trace_len"]]
    todo -= set(have)
    for i, p in locate(norm, spans, todo, "exact_sha256").items():
        have[i] = norm[p:p + spans[i]["span"][1] - spans[i]["span"][0]]
    return ""


def coverage_pct(spans: list[dict], have: dict[int, str]) -> float:
    total = sum(s["trace_len"] for s in spans) or 1
    return round(100 * sum(spans[i]["trace_len"] for i in have) / total, 1)


def try_page(text: str, manifest: dict, spans: list[dict], have: dict[int, str]) -> str:
    """Verify every rendering of one fetched page; returns "exact" on a full-page match."""
    verdict = ""
    for md in renderings(text):
        verdict = verify(md, manifest, spans, have) or verdict
        if verdict == "exact" or len(have) == len(spans):
            break
    return verdict


def prior_spans(entry: dict | None, spans: list[dict]) -> dict[int, str]:
    """The spans an article's last articles.jsonl entry holds. Entries written before spans were
    stored (text only) are matched against the span hashes again."""
    if not entry:
        return {}
    if "spans" in entry:
        return {int(i): t for i, t in entry["spans"].items()}
    have: dict[int, str] = {}
    trace = normalize_for_traceability(entry["text"])
    for i, p in locate(trace, spans, set(range(len(spans))), "trace_sha256").items():
        have[i] = trace[p:p + spans[i]["trace_len"]]
    todo = set(range(len(spans))) - set(have)
    for i, p in locate(entry["text"], spans, todo, "trace_sha256").items():   # stored pieces as they are:
        have[i] = entry["text"][p:p + spans[i]["trace_len"]]                    # normalising twice can change them
    todo -= set(have)
    for i, p in locate(entry["text"], spans, todo, "exact_sha256").items():
        have[i] = entry["text"][p:p + spans[i]["span"][1] - spans[i]["span"][0]]
    return have
