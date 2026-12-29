"""Stage human, step sample: which items people check, and what they see of each.

The files to read of the earlier stages (cases/<case>.json) hold what the LLM saw and answered. An item is made of
them once, whole, and kept in human.jsonl: it does not change when an earlier stage runs again.
"""

import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from dataset_creation.shared.pool.store import Texts, pool_index
from dataset_creation.shared.text import content_words, excerpt
from dataset_creation.pipeline.paths import DatasetPaths, case_name
from dataset_creation.pipeline.state import StageState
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
        self.ctx, self.docs, self.index = ctx, None, {}
        self.y_hats = {r["case_id"]: r["y_hat"] for r in rows(ctx.paths.stage_file("reference")) if r.get("y_hat")}

    def folder(self, stage: str) -> list[Path]:
        return sorted(self.ctx.paths.cases_dir(stage).glob("*.json"))

    def of(self, stage: str, case_id: str) -> dict:
        path = self.ctx.paths.cases_dir(stage) / f"{case_name(case_id)}.json"
        return read_json(path) if path.is_file() else {}

    def find(self, doc_ids: set[str]) -> None:
        """Looks documents up in the pool, all at once: every look-up reads its whole index. A document can be another
        dataset's: a selected article stands for a copy of it (``target``, stages/articles/build.py)."""
        self.index |= pool_index({i for i in doc_ids if i not in self.own()} - set(self.index))

    def own(self) -> dict:
        if self.docs is None:
            self.docs = self.ctx.read_documents()
        return self.docs

    def document(self, doc_id: str) -> tuple[str, str]:
        """(title, text) of a document, the dataset's own or one of the pool; empty when neither has it."""
        if doc_id in self.own():
            return self.docs[doc_id].title, self.docs[doc_id].text.strip()
        self.find({doc_id})
        if doc_id not in self.index:
            return "", ""
        texts = Texts(self.index)
        try:
            return self.index[doc_id].title, texts(doc_id).strip()
        finally:
            texts.close()


def stratum(grade: int, counts: bool) -> str:
    return "gold" if counts else str(grade)


# ── candidates: key -> where it is, by stratum ──────────────────────────────────
def pair_candidates(src: Sources) -> dict[str, dict[str, tuple]]:
    """Every judged pair: a target and a document. Two targets of a case in the same words were judged once. A case that
    stage causes has no file of (it ran again without it) is left out: the outcome is read there."""
    out, seen = defaultdict(dict), set()
    for path in src.folder("relevance"):
        view = read_json(path)
        if not src.of("causes", view["case"]["case_id"]):
            continue
        for i, t in enumerate(view["targets"]):
            for j, d in enumerate(t["documents"]):
                key = digest(view["case"]["case_id"], t["text"], d["doc_id"])
                if d["answer"] and key not in seen:
                    seen.add(key)
                    out[stratum(d["answer"]["grade"], d["used"] == "gold")][key] = (path, i, j, d["doc_id"])
    return out


def article_candidates(src: Sources) -> dict[str, dict[str, tuple]]:
    out = defaultdict(dict)
    for path in src.folder("causes"):
        view = read_json(path)
        for j, p in enumerate(view["passages"]):
            if p["answer"]:
                out[stratum(p["answer"]["grade"], p["used"] == "cause")][digest(view["case"]["case_id"], p["doc_id"])] = (path, j)
    return out


def case_candidates(src: Sources) -> dict[str, dict[str, tuple]]:
    """The cases with a cause, and with a y_hat still (stage reference may have run again and found none)."""
    return {"case": {digest(view["case"]["case_id"]): (path,) for path in src.folder("causes")
                     for view in (read_json(path),) if view["causes"] and not view["decision"]["task2_excluded"] and view["case"]["case_id"] in src.y_hats}}


# ── what is shown of an item, and what the LLM said ─────────────────────────────
def pair_item(src: Sources, path: Path, i: int, j: int, _doc_id: str) -> tuple[dict, dict]:
    view = read_json(path)
    target, d = view["targets"][i], view["targets"][i]["documents"][j]
    case_id = view["case"]["case_id"]
    text = d.get("text")
    if text is None:   # the file leaves out the text of a 0: made again as the judge read it (stages/relevance/prepare.py)
        limit = int(src.ctx.cfg["relevance"]["max_doc_chars"])
        text = excerpt(src.document(d["doc_id"])[1], content_words(target["text"]), limit, None)
        if not text:
            raise RuntimeError(f"{case_id}: no text of {d['doc_id']}, which stage relevance judged: was the pool built again? Run relevance again")
    shown = {"case_id": case_id, "question": view["case"]["question"], "statement": target["text"], "title": d["title"], "text": text,
             "outcome": src.of("causes", case_id)["case"]["happened"]}
    return shown, {"doc_id": d["doc_id"], "target_id": target["target_id"], "origin": target["origin"], **d["answer"]}


def article_item(src: Sources, path: Path, j: int) -> tuple[dict, dict]:
    view = read_json(path)
    p, case = view["passages"][j], view["case"]
    shown = {"case_id": case["case_id"], "question": case["question"], "outcome": case["happened"], "title": p["title"], "text": p["text"]}
    return shown, {"doc_id": p["doc_id"], **p["answer"]}


def case_item(src: Sources, path: Path) -> tuple[dict, dict]:
    """The causes are shown in a random order: stage causes puts those it finds best first."""
    view = read_json(path)
    case, texts = view["case"], {p["doc_id"]: (p["title"], p["text"]) for p in view["passages"]}
    reference = src.of("reference", case["case_id"])
    texts |= {p["doc_id"]: (p["title"], p["text"]) for p in reference.get("passages") or []}

    def quote(e: dict) -> dict:
        return {"date": e["date"], **around(e["quote"], *(texts.get(e["doc_id"]) or src.document(e["doc_id"])))}
    causes = sorted(view["causes"], key=lambda c: digest(case["case_id"], c["text"]))
    shown = {"case_id": case["case_id"], "question": case["question"], "outcome": case["happened"], "expected": case["expected"],
             "expected_from": case["expected_from"], "t0": case["t0"], "known": case["known"], "evidence": quote(src.y_hats[case["case_id"]]),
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
            if kind == "pair":
                src.find({found[s][key][3] for s, key in new if s == "0"})   # their texts are not in the files
            for s, key in new:
                keys.add(key)
                shown, answer = make(src, *found[s][key])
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
