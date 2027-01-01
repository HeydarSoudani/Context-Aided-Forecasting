"""Stage human, step sample: which items people check, and what they see of each.

The files of the earlier stages (their rows, and judge.jsonl of reference, causes and relevance) say what the LLM decided and which passages it read. An
item is made of them once, whole, with the texts, and kept in human.jsonl: it does not change when an earlier stage runs again.
"""

import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

from dataset_creation import registry
from dataset_creation.shared.passages import at_place
from dataset_creation.shared.pool.documents import Lookup
from dataset_creation.pipeline.paths import DatasetPaths
from dataset_creation.pipeline.state import StageState
from dataset_creation.schema import Case
from dataset_creation.stages.causes.contract import Hooks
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


def by_case(found) -> dict[str, dict]:
    return {r["case_id"]: r for r in found}


def doc_of(place: str) -> str:
    """The id of the document of a passage."""
    return at_place(place, lambda _: "")[0]


class Sources:
    """The files of the earlier stages about the cases of one dataset."""

    def __init__(self, ctx):
        self.ctx, self.hooks, self._lookup = ctx, Hooks.of(ctx.dataset), None
        self.judged = {stage: by_case(rows(ctx.paths.judge_file(stage))) for stage in ("reference", "causes", "relevance")}

    @cached_property
    def cases(self) -> dict[str, Case]:
        """The cases stage causes worked on, as it left them. Without those that have no y_hat now: stage reference may have run again and found
        none, and nobody can be shown what was expected."""
        reference, causes = (by_case(self.ctx.paths.rows(stage)) for stage in ("reference", "causes"))
        out = {}
        for raw in iter_jsonl(self.ctx.paths.stage_file("questions")) if causes else ():
            if raw["case_id"] in causes and reference.get(raw["case_id"], {}).get("y_hat"):
                case = out[raw["case_id"]] = Case.from_dict(raw)
                for stage, found in (("reference", reference), ("causes", causes)):
                    registry.stage(stage).apply(case, found[case.case_id])
        return out

    @property
    def lookup(self) -> Lookup:
        if self._lookup is None:
            self._lookup = Lookup(self.ctx.read_documents())
        return self._lookup

    def find(self, doc_ids: set[str]) -> None:
        """Looks documents up, all at once: every look-up reads the index of every day."""
        self.lookup.find(doc_ids)

    def document(self, doc_id: str) -> tuple[str, str]:
        """(title, text) of a document, the dataset's own or an article; empty when neither has it."""
        self.lookup.find({doc_id})
        if doc_id not in self.lookup:
            return "", ""
        row = self.lookup.row(doc_id)
        return row["title"] or "", (row["content"] or "").strip()

    def passage(self, place: str, stage: str) -> dict:
        """A passage as the judge of a stage read it."""
        doc_id, text = at_place(place, lambda i: self.document(i)[1])
        if not text:
            raise RuntimeError(f"no text of {place}, which stage {stage} judged: were the articles read again? Run {stage} again")
        return {"doc_id": doc_id, "title": self.document(doc_id)[0], "text": text}


# ── candidates: key -> what its item is made of, the case first and the place of the passage last; by stratum ──
def graded(said: dict, counts: str) -> list[tuple[str, str]]:
    """(stratum, place) of what a judge read, without those whose call failed. ``said``: ``passages`` and ``others`` of judge.jsonl; ``counts``:
    the ``used`` of a passage that counts."""
    return [("gold" if p.get("used") == counts else str(p["grade"]), p["place"]) for p in said.get("passages", ())] + \
           [(grade, place) for grade, places in said.get("others", {}).items() if grade != "failed" for place in places]


def pair_candidates(src: Sources) -> dict[str, dict[str, tuple]]:
    """Every judged pair: a target and a document. Two targets of a case in the same words were judged once."""
    out, seen = defaultdict(dict), set()
    for case_id, said in src.judged["relevance"].items():
        for target in said.get("targets", ()) if case_id in src.cases else ():
            for grade, place in graded(target, "gold"):
                key = digest(case_id, target["text"], place)
                if key not in seen:
                    seen.add(key)
                    out[grade][key] = (case_id, target, place)
    return out


def article_candidates(src: Sources) -> dict[str, dict[str, tuple]]:
    out = defaultdict(dict)
    for case_id, said in src.judged["causes"].items():
        for grade, place in graded(said, "cause") if case_id in src.cases else ():
            out[grade][digest(case_id, place)] = (case_id, place)
    return out


def case_candidates(src: Sources) -> dict[str, dict[str, tuple]]:
    """The cases with a cause."""
    return {"case": {digest(case_id): (case_id,) for case_id, case in src.cases.items() if case.kept and case.causes}}


# ── what is shown of an item, and what the LLM said ─────────────────────────────
def answer_of(said: dict, place: str, grade: str) -> dict:
    """What a judge said of a passage, as it is kept in llm.jsonl."""
    row = next((p for p in said.get("passages", ()) if p["place"] == place), None) or {"grade": int(grade)}   # one of the ``others``
    return {k: row[k] for k in ("reason", "grade", "quote", "causes") if k in row}


def pair_item(src: Sources, case_id: str, target: dict, place: str, grade: str) -> tuple[dict, dict]:
    case, d = src.cases[case_id], src.passage(place, "relevance")
    shown = {"case_id": case_id, "question": case.question, "statement": target["text"], "title": d["title"], "text": d["text"],
             "outcome": src.hooks.miss(case).happened}
    return shown, {"doc_id": d["doc_id"], "target_id": target["target_id"], **answer_of(target, place, grade)}


def article_item(src: Sources, case_id: str, place: str, grade: str) -> tuple[dict, dict]:
    said = src.judged["causes"][case_id]
    miss, p = src.hooks.miss(src.cases[case_id]), annotation(said, place) or src.passage(place, "causes")
    shown = {"case_id": case_id, "question": miss.question, "outcome": miss.happened, "title": p["title"], "text": p["text"]}
    return shown, {"doc_id": p["doc_id"], **answer_of(said, place, grade)}


def annotation(said: dict, place: str) -> dict | None:
    """A passage of stage causes that is the dataset's own statement of why, no document: judge.jsonl has its text."""
    return next(({"doc_id": doc_of(place), "title": p["title"], "text": p["text"]} for p in said.get("passages", ()) if p["place"] == place and "text" in p), None)


def documents_of_case(src: Sources, case_id: str) -> set[str]:
    """The documents a case's item quotes."""
    case = src.cases[case_id]
    return {case.reference.doc_id, *(e.doc_id for c in case.causes for e in c.evidence)}


def case_item(src: Sources, case_id: str, _stratum: str) -> tuple[dict, dict]:
    """The causes are shown in a random order: stage causes puts those it finds best first."""
    case = src.cases[case_id]
    miss, y_hat, said = src.hooks.miss(case), case.reference, src.judged["causes"].get(case_id, {})

    def quote(doc_id: str, day: str | None, words: str) -> dict:
        noted = annotation(said, doc_id)
        return {"date": day, **around(words, *((noted["title"], noted["text"]) if noted else src.document(doc_id)))}

    def expectation() -> dict:
        """The quote of y_hat; of a market without one, its price; when the judge of stage reference read it, the passage it read."""
        if y_hat.quote:
            return quote(y_hat.doc_id, y_hat.date, y_hat.quote)
        if y_hat.kind == "market":
            return {"date": y_hat.date, "title": "", "before": "", "quote": f"{y_hat.doc_id}, {y_hat.date}: {y_hat.value} {y_hat.support:.3f}", "after": ""}
        read = src.judged["reference"].get(case_id, {}).get("passages", [])
        place = next((p["place"] for p in read if p.get("used") == "statement" and doc_of(p["place"]) == y_hat.doc_id), y_hat.doc_id)
        p = src.passage(place, "reference")
        return {"date": y_hat.date, "title": p["title"], "before": "", "quote": "", "after": p["text"]}

    causes = sorted(case.causes, key=lambda c: digest(case_id, c.text))
    shown = {"case_id": case_id, "question": miss.question, "outcome": miss.happened, "expected": miss.expected,
             "expected_from": miss.expected_from, "t0": case.t0, "outcome_known_date": case.meta["reference"]["outcome_known_date"], "evidence": expectation(),
             "causes": [{"id": c.cause_id, "text": c.text, "evidence": [quote(e.doc_id, e.date, e.quote) for e in c.evidence],
                         "developments": [{"id": d.development_id, "text": d.text} for d in c.developments]} for c in causes]}
    return shown, {"explains_deviation": {c.cause_id: c.explains_deviation for c in causes}}


SOURCES = {"pair": (pair_candidates, pair_item), "article": (article_candidates, article_item), "case": (case_candidates, case_item)}


def run(ctx) -> State:
    cfg, src, at = ctx.cfg["human"], Sources(ctx), files(ctx.paths)
    if not ctx.paths.stage_file("causes").is_file():
        raise FileNotFoundError(f"{ctx.paths.stage_file('causes')} missing: run stage causes first")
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
            chosen = [found[s][key] for s, key in new]
            src.find(set().union(*(documents_of_case(src, *c) for c in chosen)) if kind == "case" else {doc_of(c[-1]) for c in chosen})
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
