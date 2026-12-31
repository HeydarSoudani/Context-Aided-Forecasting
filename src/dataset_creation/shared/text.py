"""The text of a document, as the stages read it: its words, its expectation words, whether two texts are copies, and
the excerpt a judge gets (``excerpt``: the whole text when it is short, else the best paragraphs).
"""

import bisect
import re

from dataset_creation.schema import Case

CUES = re.compile(
    r"\b(expect(?:s|ed|ing|ation|ations)?|forecast(?:s|ed|ers?|ing)?|predict(?:s|ed|ion|ions)?|"
    r"project(?:ed|ion|ions)|consensus|estimate[sd]?|analysts?|favou?rites?|favou?red|odds|bookmakers?|"
    r"betting|polls?|polling|surveys?|guidance|outlook|anticipat(?:e|es|ed|ion)|target(?:s|ed)?|"
    r"likely|unlikely|chances?|probability|tipped|front-?runner|seeded|priced in|plans? to|planned|"
    r"budget(?:s|ed)?|scheduled|on track)\b", re.I)
WORD = re.compile(r"[a-z0-9]{4,}")
STOP = set("what will which when that this with from their there have been were would could should about "
           "between after before than into over under more less does year years month months week weeks "
           "quarter percent".split())
COPY_SHARE = 0.8   # on the dev pool, texts of one title share either more (wire copies) or less (weekly columns)


def cue_count(text: str) -> int:
    return len(CUES.findall(text))


def content_words(text: str) -> set[str]:
    """The words of a text that say what it is about."""
    return {w for w in WORD.findall(text.lower()) if w not in STOP}


def closeness(text: str, question: str, reach: int = 25) -> float:
    """How near an expectation word of the text is to the subject of the question: the largest share of the question's
    words (and its three-letter names: CPI, VIX) found within ``reach`` words of one. 0 to 1."""
    words = content_words(question) | {w.lower() for w in re.findall(r"\b[A-Z]{3}\b", question)}
    if not words:
        return 0.0
    tokens = list(re.finditer(r"[a-z0-9]+", text.lower()))
    starts, best = [t.start() for t in tokens], 0
    for cue in CUES.finditer(text):
        i = bisect.bisect_left(starts, cue.start())
        best = max(best, len(words & {t.group() for t in tokens[max(0, i - reach):i + reach + 1]}))
    return best / len(words)


def question_words(case: Case) -> set[str]:
    return content_words(case.question)


def title_key(title: str, doc_id: str) -> str:
    """The same for the copies of one article (a wire story in several papers); without a title, the id. The
    texts are compared too (shared/pool/documents.py)."""
    return re.sub(r"\W+", " ", title.lower()).strip() or doc_id


def same_text(a: str, b: str) -> bool:
    """Are the texts of two documents with one title copies? At least ``COPY_SHARE`` of the words of the shorter are
    in the other. A column has one title every week ("Match report & highlights") and another text each time."""
    x, y = (set(WORD.findall((t or "").lower())) for t in (a, b))
    return len(x & y) >= COPY_SHARE * min(len(x), len(y))


def excerpt(text: str, words: set[str], max_chars: int, cues=cue_count) -> str:
    """The text a judge reads: all of it when short, else the best paragraphs in document order: those with
    the most ``words`` and cues (``cues(paragraph)``; default: expectation words; None: ``words`` only)."""
    text = (text or "").strip()
    if len(text) <= max_chars:
        return text
    paras = [p.strip() for p in re.split(r"\n\s*\n|\n", text) if p.strip()]
    scored = sorted(range(len(paras)), key=lambda i: -(2 * (cues(paras[i]) if cues else 0)
                                                        + len(words & set(WORD.findall(paras[i].lower())))
                                                        + (1 if i == 0 else 0)))
    keep, used = set(), 0
    for i in scored:
        if used + len(paras[i]) > max_chars and keep:
            continue
        keep.add(i)
        used += len(paras[i]) + 9   # with the "[...]" that may come before it
        if used >= max_chars:
            break
    out, last = [], -2
    for i in sorted(keep):
        if i != last + 1 and out:
            out.append("[...]")
        out.append(paras[i][:max_chars])
        last = i
    return "\n\n".join(out)
