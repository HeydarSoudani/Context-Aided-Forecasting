"""The text of a document, as the stages compare it: its words, and whether two texts are copies."""

import re

WORD = re.compile(r"[a-z0-9]{4,}")
STOP = set("what will which when that this with from their there have been were would could should about "
           "between after before than into over under more less does year years month months week weeks "
           "quarter percent".split())
COPY_SHARE = 0.8   # on the dev pool, texts of one title share either more (wire copies) or less (weekly columns)


def content_words(text: str) -> set[str]:
    """The words of a text that say what it is about."""
    return {w for w in WORD.findall(text.lower()) if w not in STOP}


def title_key(title: str, doc_id: str) -> str:
    """The same for the copies of one article (a wire story in several papers); without a title, the id. The
    texts are compared too (shared/pool/documents.py)."""
    return re.sub(r"\W+", " ", title.lower()).strip() or doc_id


def words_of(text: str) -> set[str]:
    return set(WORD.findall((text or "").lower()))


def same_words(x: set[str], y: set[str]) -> bool:
    """Are two texts with one title copies, by their words? At least ``COPY_SHARE`` of the words of the shorter are
    in the other. A column has one title every week ("Match report & highlights") and another text each time."""
    return len(x & y) >= COPY_SHARE * min(len(x), len(y))
