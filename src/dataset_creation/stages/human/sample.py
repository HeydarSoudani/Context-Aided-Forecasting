"""Stage human, step sample: which items people check, and what they see of each.

The files of the earlier stages (cases/<case>.json of causes and relevance, judge.jsonl of reference) hold what the LLM saw and answered. An item is made of
them once, whole, and kept in human.jsonl: it does not change when an earlier stage runs again.
"""

import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from dataset_creation.shared.passages import at_place
from dataset_creation.shared.pool.documents import Lookup
from dataset_creation.pipeline.paths import DatasetPaths, case_name
from dataset_creation.pipeline.state import StageState
from dataset_creation.schema import KEPT
from utils.io import iter_jsonl, read_json

KINDS = ("pair", "article", "case")   # in the order they are shown
STRATA = ("gold", "3", "2", "1", "0")  # what the LLM said: gold (a 3 that counts), a 3 whose quote is not in the text, 2, 1, 0
FIRST = {"pair": 40, "article": 10, "case": None}   # how many are drawn when no number is given (None: all)
AROUND = 600                          # characters shown before and after a quote


@dataclass
class State(StageState):
    items: list[dict] = field(default_factory=list)               # human.jsonl
    llm: dict[str, dict] = field(default_factory=dict)            # item id -> its row of llm.jsonl
    population: dict[str, dict] = field(default_factory=dict)     # kind -> stratum -> how many there are


def files(paths: DatasetPaths) -> dict[str, Path]:
    folder = paths.stage_dir("human")
    return {"items": paths.stage_file("human"), "llm": folder / "llm.jsonl", "population": folder / "population.json",
            "disagreements": folder / "disagreements.jsonl"}


def rows(path: Path) -> list[dict]:
    return list(iter_jsonl(path)) if path.is_file() else []


def digest(*parts) -> str:
    return hashlib.sha1(json.dumps(parts, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def draw(candidates: dict[str, list[str]], have: Counter, wanted: int | None, seed: int) -> list[tuple[str, str]]:
    """(stratum, key) of the items to add until there are ``wanted`` (None: all), as many of each stratum as of any
    other while it lasts. Within a stratum the order is random and always the same, so a larger number adds to a smaller."""
    left = {s: sorted(keys, key=lambda k: digest(seed, k), reverse=True) for s, keys in candidates.items()}
    have, out = Counter(have), []
    while any(left.values()) and (wanted is None or sum(have.values()) < wanted):
        s = min((s for s in left if left[s]), key=lambda s: (have[s], STRATA.index(s) if s in STRATA else 0))
        out.append((s, left[s].pop()))
        have[s] += 1
    return out


def around(quote: str, title: str, text: str) -> dict:
    """The quote in its text: {"title", "before", "quote", "after"}. Found by its words, whatever the signs and spaces
    between them; one that leaves words out ("the ramp ... was closed") is shown with them."""
    text = "".join(c for c in unicodedata.normalize("NFKC", text or "") if unicodedata.category(c) != "Cf")
    parts = [r"\W+".join(re.findall(r"\w+", p)) for p in re.split(r"\[?(?:\.{3,}|…)\]?", unicodedata.normalize("NFKC", quote or ""))]
    found = re.search(r"\b" + ".{0,400}?".join(p for p in parts if p), text, re.S | re.I) if any(parts) else None
    if not found:   # in the title, or not a text (the prices of a market)
        return {"title": title, "before": "", "quote": quote, "after": text[:AROUND] + ("…" if len(text) > AROUND else "")}
    a, b = found.span()
    return {"title": title, "before": ("…" if a > AROUND else "") + text[max(0, a - AROUND):a], "quote": text[a:b],
            "after": text[b:b + AROUND] + ("…" if len(text) > b + AROUND else "")}


class Sources:
    """The files of the earlier stages about the cases of one dataset."""

    def __init__(self, ctx):
        self.ctx, self._lookup = ctx, None
        # what its row leaves out (stages/reference/report.py ``row``): a date that is T0, and an empty quote
        self.y_hats = {r["case_id"]: {"date": r.get("t0"), "quote": "", **r["y_hat"]} for r in ctx.paths.rows("reference") if r.get("y_hat")}
        self.judged = {r["case_id"]: r.get("passages", []) for r in rows(ctx.paths.judge_file("reference"))}

    def folder(self, stage: str) -> list[Path]:
        return sorted(self.ctx.paths.cases_dir(stage).glob("*.json"))

    def of(self, stage: str, case_id: str) -> dict:
        path = self.ctx.paths.cases_dir(stage) / f"{case_name(case_id)}.json"
        return read_json(path) if path.is_file() else {}

    @property
    def lookup(self) -> Lookup:
        if self._lookup is None:
            self._lookup = Lookup(self.ctx.read_documents())
        return self._lookup

    def find(self, places: set[str]) -> None:
        """Looks the documents of some passages up, all at once: every look-up reads the index of every day."""
        self.lookup.find({at_place(p, lambda _: "")[0] for p in places})

    def document(self, doc_id: str) -> tuple[str, str]:
        """(title, text) of a document, the dataset's own or an article; empty when neither has it."""
        self.lookup.find({doc_id})
        if doc_id not in self.lookup:
            return "", ""
        row = self.lookup.row(doc_id)
        return row["title"] or "", (row["content"] or "").strip()

    def passage(self, place: str, stage: str) -> dict:
        """A passage the files to read only name (shared/passages.py ``below``), as the judge read it."""
        doc_id, text = at_place(place, lambda i: self.document(i)[1])
        if not text:
            raise RuntimeError(f"no text of {place}, which stage {stage} judged: were the articles read again? Run {stage} again")
        return {"doc_id": doc_id, "title": self.document(doc_id)[0], "text": text}


def stratum(grade: int, counts: bool) -> str:
    return "gold" if counts else str(grade)


# ── candidates: key -> where it is, by stratum ──────────────────────────────────
def judged(shown: list[dict], others: dict[str, list[str]], counts: str) -> list[tuple[str, str, int | None]]:
    """(stratum, place, its number in ``shown``) of the passages of a file to read: those with their text (``shown``), and those named
    by grade (``others``; without those whose call failed). ``counts``: the ``used`` of one that counts."""
    return [(stratum(d["answer"]["grade"], d["used"] == counts), d["place"], j) for j, d in enumerate(shown)] + \
           [(grade, place, None) for grade, places in others.items() if grade != "failed" for place in places]


def pair_candidates(src: Sources) -> dict[str, dict[str, tuple]]:
    """Every judged pair: a target and a document. Two targets of a case in the same words were judged once. A case that
    stage causes has no file of (it ran again without it) is left out: the outcome is read there."""
    out, seen = defaultdict(dict), set()
    for path in src.folder("relevance"):
        view = read_json(path)
        if not src.of("causes", view["case"]["case_id"]):
            continue
        for i, t in enumerate(view["targets"]):
            for grade, place, j in judged(t["documents"], t["others"], "gold"):
                key = digest(view["case"]["case_id"], t["text"], place)
                if key not in seen:
                    seen.add(key)
                    out[grade][key] = (path, i, j, place)
    return out


def article_candidates(src: Sources) -> dict[str, dict[str, tuple]]:
    out = defaultdict(dict)
    for path in src.folder("causes"):
        view = read_json(path)
        for grade, place, j in judged(view["passages"], view["others"], "cause"):
            out[grade][digest(view["case"]["case_id"], place)] = (path, j, place)
    return out


def case_candidates(src: Sources) -> dict[str, dict[str, tuple]]:
    """The cases with a cause, and with a y_hat still (stage reference may have run again and found none)."""
    return {"case": {digest(view["case"]["case_id"]): (path,) for path in src.folder("causes")
                     for view in (read_json(path),) if view["causes"] and view["decision"]["status"] == KEPT and view["case"]["case_id"] in src.y_hats}}


# ── what is shown of an item, and what the LLM said ─────────────────────────────
def pair_item(src: Sources, path: Path, i: int, j: int | None, place: str, grade: str) -> tuple[dict, dict]:
    view = read_json(path)
    target, case_id = view["targets"][i], view["case"]["case_id"]
    d = src.passage(place, "relevance") if j is None else target["documents"][j]
    shown = {"case_id": case_id, "question": view["case"]["question"], "statement": target["text"], "title": d["title"], "text": d["text"],
             "outcome": src.of("causes", case_id)["case"]["happened"]}
    return shown, {"doc_id": d["doc_id"], "target_id": target["target_id"], "origin": target["origin"], **(d.get("answer") or {"grade": int(grade)})}


def article_item(src: Sources, path: Path, j: int | None, place: str, grade: str) -> tuple[dict, dict]:
    view = read_json(path)
    p, case = src.passage(place, "causes") if j is None else view["passages"][j], view["case"]
    shown = {"case_id": case["case_id"], "question": case["question"], "outcome": case["happened"], "title": p["title"], "text": p["text"]}
    return shown, {"doc_id": p["doc_id"], **(p.get("answer") or {"grade": int(grade)})}


def case_item(src: Sources, path: Path, _stratum: str) -> tuple[dict, dict]:
    """The causes are shown in a random order: stage causes puts those it finds best first."""
    view = read_json(path)
    case, texts = view["case"], {}
    for p in view["passages"]:   # the parts of a document together
        texts[p["doc_id"]] = (p["title"], "\n".join(filter(None, (texts.get(p["doc_id"], ("", ""))[1], p["text"]))))

    def expectation(e: dict) -> dict:
        """The quote of y_hat; of a market without one, its price; when the judge of stage reference read it, the passage it read."""
        if e["quote"]:
            return quote(e)
        if e["kind"] == "market":
            return {"date": e["date"], "title": "", "before": "", "quote": f"{e['doc_id']}, {e['date']}: {e['value']} {e['support']:.3f}", "after": ""}
        place = next((p["place"] for p in src.judged.get(case["case_id"], []) if p.get("used") == "statement" and at_place(p["place"], lambda _: "")[0] == e["doc_id"]), e["doc_id"])
        p = src.passage(place, "reference")
        return {"date": e["date"], "title": p["title"], "before": "", "quote": "", "after": p["text"]}

    def quote(e: dict) -> dict:
        return {"date": e["date"], **around(e["quote"], *(texts.get(e["doc_id"]) or src.document(e["doc_id"])))}
    causes = sorted(view["causes"], key=lambda c: digest(case["case_id"], c["text"]))
    shown = {"case_id": case["case_id"], "question": case["question"], "outcome": case["happened"], "expected": case["expected"],
             "expected_from": case["expected_from"], "t0": case["t0"], "outcome_known_date": case["outcome_known_date"], "evidence": expectation(src.y_hats[case["case_id"]]),
             "causes": [{"id": c["cause_id"], "text": c["text"], "evidence": [quote(e) for e in c["evidence"]],
                         "developments": [{"id": d["development_id"], "text": d["text"]} for d in c["developments"]]} for c in causes]}
    return shown, {"explains_deviation": {c["cause_id"]: c["explains_deviation"] for c in causes}}


SOURCES = {"pair": (pair_candidates, pair_item), "article": (article_candidates, article_item), "case": (case_candidates, case_item)}


def run(ctx) -> State:
    cfg, src, at = ctx.cfg["human"], Sources(ctx), files(ctx.paths)
    if not src.folder("causes") and not ctx.paths.stage_file("causes").is_file():   # it ran, and no case was left: an empty sample
        raise FileNotFoundError(f"{ctx.paths.cases_dir('causes')}: no cases: run stage causes first")
    state = State(ctx, cfg, [], [], items=rows(at["items"]), llm={r["id"]: r for r in rows(at["llm"])},
                  population=read_json(at["population"]) if at["population"].is_file() else {})
    batch = 1 + max((i["batch"] for i in state.items), default=0)   # items added later come after the others
    counts, warned = {}, False
    for kind, (find, make) in SOURCES.items():
        have = [r for r in state.llm.values() if r["kind"] == kind]
        found, keys, strata = find(src), {k for r in have for k in (r["key"], *r.get("same", []))}, Counter(r["stratum"] for r in have)
        wanted = cfg.get(f"{kind}s")
        if wanted is None:   # no number given: the sample there is, or the first one
            wanted = len(have) or FIRST[kind]
        while new := draw({s: [k for k in c if k not in keys] for s, c in found.items()}, strata, wanted, int(cfg["seed"])):
            if not warned:
                ctx.warn_outdated(("reference", "causes", "relevance"))
                warned = True
            if kind != "case":
                src.find({found[s][key][-1] for s, key in new if len(found[s][key]) > 1 and found[s][key][-2] is None})   # their texts are not in the files
            for s, key in new:
                keys.add(key)
                shown, answer = make(src, *found[s][key], s)
                item = {"id": digest(kind, shown)[:12], "kind": kind, "dataset": ctx.dataset, "batch": batch, **shown}
                if item["id"] in state.llm:   # the same article under another id: once is enough, and another is drawn for it
                    state.llm[item["id"]].setdefault("same", []).append(key)
                    continue
                strata[s] += 1
                state.items.append(item)
                state.llm[item["id"]] = {"id": item["id"], "kind": kind, "case_id": shown["case_id"], "key": key, "stratum": s, "llm": answer}
            # what the sample stands for, when it was last added to
            state.population[kind] = {s: len(found[s]) for s in (*STRATA, "case") if found.get(s)}
        counts[kind] = {"kept": len(have), "new": sum(i["kind"] == kind and i["batch"] == batch for i in state.items),
                        "by_llm_grade": {s: n for s in STRATA if (n := sum(r["kind"] == kind and r["stratum"] == s for r in state.llm.values()))},
                        "of": state.population.get(kind, {})}
    order = {i["id"]: (KINDS.index(i["kind"]), i["batch"], digest(cfg["seed"], i["id"])) for i in state.items}
    state.items.sort(key=lambda i: order[i["id"]])   # not by grade
    state.steps["sample"] = {f"{k}s": {x: v for x, v in c.items() if v or x == "new"} for k, c in counts.items()}
    return state
