"""Stage human: the questions of an item, and the answers of people.

An answer is a line of src/dataset_creation/annotations/human/<name>.jsonl, a file per person: {"item", "q", "answer", "comment", "seconds",
"mode", "time"}. Only ids and clicks, no text of a document. A later line on the same question replaces an earlier one.
``q``: which question of the item: "grade", "leak", "expected", "open", "K1.stated", "K1.type", "K1.D1.leads".
"""

import re
from datetime import datetime, timezone
from pathlib import Path

import yaml

from utils.io import append_jsonl, iter_appended
from utils.paths import ANNOTATION_ROOT

QUESTIONS = yaml.safe_load((Path(__file__).parent / "questions.yaml").read_text(encoding="utf-8"))
CANT_TELL = "cant_tell"
TIEBREAK = "tiebreak"   # mode of an answer given in the section "Disagreements"


def steps(item: dict) -> list[tuple[str, str]]:
    """(q, its entry of questions.yaml) of every question about an item, in order."""
    if item["kind"] == "pair":
        return [("grade", "pair.grade"), ("leak", "pair.leak")]
    if item["kind"] == "article":
        return [("grade", "article.grade")]
    out = [("expected", "case.expected"), ("open", "case.open")]
    for c in item["causes"]:
        out += [(f"{c['id']}.stated", "cause.stated"), (f"{c['id']}.type", "cause.type")]
        out += [(f"{d['id']}.leads", "development.leads") for d in c["developments"]]
    return out


def values(question: str) -> list[str]:
    return [o["value"] for o in QUESTIONS[question]["options"]]


def person(name: str) -> str:
    """The name as it is stored: "Teo", "teo" and " TEO " are one person. Empty when nothing is left."""
    return re.sub(r"[^\w]+", "-", name.strip().lower()).strip("-_")[:40]


def people() -> list[str]:
    return sorted(p.stem for p in ANNOTATION_ROOT.glob("*.jsonl"))


def read(name: str) -> dict[tuple[str, str], dict]:
    """(item, q) -> the last answer of a person."""
    path = ANNOTATION_ROOT / f"{name}.jsonl"
    return {(r["item"], r["q"]): r for r in iter_appended(path)} if path.is_file() else {}


def read_all() -> dict[str, dict[tuple[str, str], dict]]:
    return {name: read(name) for name in people()}


def add(name: str, item: str, q: str, answer: str, comment: str = "", seconds: float = 0, mode: str = "") -> dict:
    row = {"item": item, "q": q, "answer": answer, **({"comment": comment} if comment else {}), "seconds": round(seconds, 1),
           **({"mode": mode} if mode else {}), "time": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    append_jsonl(ANNOTATION_ROOT / f"{name}.jsonl", row)
    return row


def register(name: str) -> None:
    """A new person has a file, so the name is in the list from the start."""
    ANNOTATION_ROOT.mkdir(parents=True, exist_ok=True)
    (ANNOTATION_ROOT / f"{name}.jsonl").touch()


def disagreements(item: dict, everyone: dict[str, dict]) -> list[str]:
    """The questions of an item on which two people gave different answers ("can't tell" is no other answer)."""
    return [q for q, _ in steps(item)
            if len({a[item["id"], q]["answer"] for a in everyone.values() if (item["id"], q) in a} - {CANT_TELL}) > 1]
