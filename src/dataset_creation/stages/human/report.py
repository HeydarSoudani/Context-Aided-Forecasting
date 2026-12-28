"""Stage human, step write: the sample, and what the answers so far say.

Three comparisons per question, on the same answers:
  people with each other   Krippendorff's alpha and Gwet's AC1, any number of people; kappa with exactly two. Answers of
                           the section "Disagreements" are left out: they were asked only where people differed
  people with the LLM      where both answered the same question blind: the grades, and whether a cause explains the
                           surprise. Kappa per person and of the majority; how much of the LLM's gold people confirm;
                           and, weighted by how many there are of each grade, the share of all gold it finds
  share confirmed          where the LLM gives only what it found (y_hat, T0, quotes, developments): how much of it
                           holds, with a 95% interval over cases

Dr-CiK has a section of its own and is not in the numbers of all datasets (``APART``).

"Can't tell" is counted and left out of the rest. The majority answer: the one most people gave; none in a tie, until
someone settles it in the section "Disagreements".
"""

from collections import Counter, defaultdict

from dataset_creation import registry
from dataset_creation.pipeline.funnel import StageResult, prune
from dataset_creation.pipeline.paths import DatasetPaths, stage_root
from dataset_creation.stages.human import answers
from dataset_creation.stages.human.agreement import ac1, alpha, interval, kappa, wilson
from dataset_creation.stages.human.sample import STRATA, State, files, rows
from utils.io import read_json, write_json, write_jsonl

APART = {"drcik": "Not in the numbers above: its tasks are made, and its causes and its gold documents come from the same documents."}
GRADED = {"pair.grade": "The document reports the statement (stage relevance)", "article.grade": "The document states a cause (stage causes)"}
CONFIRMED = {"case.expected": "ŷ was expected, as the text says", "case.open": "The outcome was still open on T0", "cause.stated": "The text states the cause",
             "development.leads": "The development could have led to the cause"}
TITLES = {**GRADED, "pair.leak": "The document reveals the outcome", **CONFIRMED, "cause.type": "What the cause is"}


def majority(given: list[str]) -> str | None:
    top = Counter(given).most_common(2)
    return top[0][0] if top and (len(top) == 1 or top[0][1] > top[1][1]) else None


def collect(datasets, everyone: dict) -> dict[str, list[dict]]:
    """question -> one row per answered unit: {"item", "case", "stratum", "dataset", "q", "llm", "given" (person -> answer),
    "blind" (the same without the answers of Disagreements), "cant_tell", "answer" (the majority)}."""
    out = defaultdict(list)
    for d in datasets:
        at = files(DatasetPaths(d))
        llm = {r["id"]: r for r in rows(at["llm"])}
        for item in rows(at["items"]):
            for q, question in answers.steps(item):
                all_given = {name: a[item["id"], q] for name, a in everyone.items() if (item["id"], q) in a}
                given = {n: r["answer"] for n, r in all_given.items() if r["answer"] != answers.CANT_TELL}
                if not all_given:
                    continue
                row, said = llm[item["id"]], None
                if question in GRADED:
                    said = str(row["llm"]["grade"])
                elif question == "cause.type":
                    said = row["llm"]["explains_deviation"][q.split(".")[0]]
                out[question].append({"item": item, "case": item["case_id"], "dataset": d, "q": q, "stratum": row["stratum"], "llm": said, "given": given,
                                      "blind": {n: x for n, x in given.items() if all_given[n].get("mode") != answers.TIEBREAK},
                                      "cant_tell": len(all_given) - len(given), "answer": majority(list(given.values()))})
    return out


def by_case(units: list[dict]) -> list[list[dict]]:
    groups = defaultdict(list)
    for u in units:
        groups[u["case"]].append(u)
    return list(groups.values())


def people(units: list[dict], question: str) -> dict:
    """How far people agree with each other."""
    both, categories, grades = [u["blind"] for u in units if len(u["blind"]) > 1], answers.values(question), question in GRADED
    if not both:
        return {"units": 0}
    labels = [list(b.values()) for b in both]
    names = sorted({n for b in both for n in b})
    out = {"units": len(both), "people": len(names), "same": sum(len(set(x)) == 1 for x in labels),
           "alpha": alpha(labels, categories, ordinal=grades), "ac1": ac1(labels, categories)}
    if len(names) == 2:
        pairs = [(b[names[0]], b[names[1]]) for b in both]
        out |= {"kappa": kappa(pairs, categories), **({"kappa_weighted": kappa(pairs, categories, "quadratic")} if grades else {})}
    return out


def share(units: list[dict], yes) -> dict:
    """How many of the units with an answer ``yes(unit)`` holds for, and its interval."""
    units = [u for u in units if u["answer"] is not None]
    if not units:
        return {"of": 0}

    def rate(us):
        return sum(map(yes, us)) / len(us) if us else None
    n = sum(map(yes, units))
    return {"yes": n, "of": len(units), "share": rate(units), "interval": interval(by_case(units), rate) if 0 < n < len(units) else wilson(n, len(units))}


def recall(units: list[dict], population: dict) -> float | None:
    """The share of all gold documents (people: a 3) that the LLM has as gold. The sample has as many of each grade as of
    any other, the whole has not: each counts for as many as it stands for. None while a grade that exists has no answer."""
    drawn, gold = Counter(), Counter()
    for u in units:
        drawn[u["dataset"], u["stratum"]] += 1
        gold[u["dataset"], u["stratum"]] += u["answer"] == "3"
    total = {}
    for d in {u["dataset"] for u in units}:
        for s, n in population.get(d, {}).items():
            if not drawn[d, s]:
                if s == "3":   # rare: a 3 whose quote was not in the text
                    continue
                return None
            total[d, s] = n * gold[d, s] / drawn[d, s]
    everything = sum(total.values())
    return sum(v for (_, s), v in total.items() if s == "gold") / everything if everything else None


def with_llm(units: list[dict], question: str, population: dict) -> dict:
    grades = question in GRADED
    units = [u for u in units if u["llm"]]   # a cause stage causes left without a label has none

    def compare(pairs: list[tuple[str, str]], gold: list[tuple[bool, bool]]) -> dict:
        return {"units": len(gold), **({"same": sum(a == b for a, b in pairs), "kappa": kappa(pairs, answers.values(question)),
                                        "kappa_weighted": kappa(pairs, answers.values(question), "quadratic")} if grades else {}),
                "same_yes_no": sum(a == b for a, b in gold), "kappa_yes_no": kappa(gold, (True, False))}

    def positive(u: dict) -> bool:
        return u["stratum"] == "gold" if grades else u["llm"] == "yes"

    def means_yes(answer: str) -> bool:
        return answer == ("3" if grades else "explains")
    out = {}
    names = sorted({n for u in units for n in u["blind"]})
    for who in (*names, "majority"):
        mine = [(u, u["answer"] if who == "majority" else u["blind"].get(who)) for u in units]
        mine = [(u, a) for u, a in mine if a is not None]
        if mine:
            out[who] = compare([(u["llm"], a) for u, a in mine], [(positive(u), means_yes(a)) for u, a in mine])
    result = {"by_person": out, "confirmed": share([u for u in units if positive(u)], lambda u: means_yes(u["answer"])),
              "missed": share([u for u in units if not positive(u)], lambda u: means_yes(u["answer"]))}
    if grades:
        settled = [u for u in units if u["answer"] is not None]
        result["finds"] = {"share": recall(settled, population), "interval": interval(by_case(settled), lambda us: recall(us, population), part=lambda us: us[0]["dataset"])}
        result["table"] = {s: dict(Counter(u["answer"] for u in settled if u["stratum"] == s)) for s in STRATA if any(u["stratum"] == s for u in settled)}
    return result


def measure(found: dict[str, list[dict]], populations: dict[str, dict]) -> dict:
    """question -> its numbers."""
    out = {}
    for question in TITLES:
        units = found.get(question)
        if not units:
            continue
        r = {"answered": len(units), "cant_tell": sum(u["cant_tell"] for u in units), "no_majority": sum(u["answer"] is None and bool(u["given"]) for u in units),
             "answers": dict(Counter(u["answer"] for u in units if u["answer"] is not None).most_common()), "people": people(units, question)}
        if question in GRADED or question == "cause.type":
            r["llm"] = with_llm(units, question, {d: p.get(question.split(".")[0], {}) for d, p in populations.items()})
        elif question in CONFIRMED:
            r["confirmed"] = share(units, lambda u: u["answer"] == "yes")
        out[question] = r
    return out


# ── report.md ───────────────────────────────────────────────────────────────────
def number(x: float | None) -> str:
    return "-" if x is None else f"{x:.2f}"


def rate(s: dict) -> str:
    if not s.get("of"):
        return "-"
    return f"{s['yes']} of {s['of']} ({s['share']:.0%}{between(s)})"


def between(s: dict) -> str:
    return f", 95%: {s['interval'][0]:.0%} to {s['interval'][1]:.0%}" if s.get("interval") else ""


def table(head: list[str], body: list[list]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(map(str, r)) + " |" for r in body), ""]


def section(title: str, m: dict, code: dict[str, str], note: str = "") -> list[str]:
    out = [f"## {title}", "", *([note, ""] if note else [])]
    confirmed = [q for q in m if q in CONFIRMED]
    if confirmed:
        out += ["### What people confirm", "", *table(["", "Confirmed", "Answers", "Can't tell"], [
            [CONFIRMED[q], rate(m[q]["confirmed"]), ", ".join(f"{k} {n}" for k, n in m[q]["answers"].items()), m[q]["cant_tell"]] for q in confirmed])]
    for q in (*GRADED, "cause.type"):
        if q not in m:
            continue
        llm, graded = m[q]["llm"], q in GRADED
        out += [f"### {TITLES[q]}", ""]
        if graded:
            out += table(["Against the LLM", "Units", "Same grade", "Kappa", "Weighted kappa", "Same on gold", "Kappa on gold"], [
                [code.get(who, who), r["units"], r["same"], number(r["kappa"]), number(r["kappa_weighted"]), r["same_yes_no"], number(r["kappa_yes_no"])]
                for who, r in llm["by_person"].items()])
            found = llm["finds"]["share"]
            out += [f"- The LLM's gold that people confirm: {rate(llm['confirmed'])}",
                    f"- Of all gold, the LLM finds about: {'-' if found is None else f'{found:.0%}'}{between(llm['finds']) if found is not None else ''} (weighted by how many there are of each grade)", ""]
            out += table(["The LLM said", *(f"People: {g}" for g in answers.values(q))], [
                ["gold" if s == "gold" else f"{s}{', without its quote' if s == '3' else ''}", *(t.get(g, 0) for g in answers.values(q))] for s, t in llm["table"].items()])
        else:
            out += ["Answers: " + ", ".join(f"{k} {n}" for k, n in m[q]["answers"].items()), ""]
            out += table(["Against the LLM (explains the surprise or not)", "Units", "Same", "Kappa"], [
                [code.get(who, who), r["units"], r["same_yes_no"], number(r["kappa_yes_no"])] for who, r in llm["by_person"].items()])
            out += [f"- The LLM said yes, people confirm: {rate(llm['confirmed'])}", f"- The LLM said no, people say it does explain: {rate(llm['missed'])}", ""]
    if "pair.leak" in m:
        a = m["pair.leak"]["answers"]
        out += [f"Documents that reveal the outcome: {a.get('yes', 0)} of {sum(a.values())} in the sample (listed in disagreements.jsonl).", ""]
    out += ["### People with each other", "", *table(["", "Units", "All the same", "Alpha", "AC1", "Kappa (two people)", "No majority"], [
        [TITLES[q], p["units"], p.get("same", "-"), number(p.get("alpha")), number(p.get("ac1")), number(p.get("kappa")), m[q]["no_majority"]]
        for q in m for p in (m[q]["people"],)])]
    return out


def to_look_at(found: dict[str, list[dict]]) -> list[dict]:
    """The answers to read by hand: people differ, the LLM is not confirmed, or a document reveals the outcome."""
    out = []
    for question, units in found.items():
        for u in units:
            why = ["people differ"] if len(set(u["given"].values())) > 1 else []
            a = u["answer"]
            if a is not None:
                if question in GRADED and a != u["llm"] or question == "cause.type" and u["llm"] and (a == "explains") != (u["llm"] == "yes"):
                    why.append("not as the LLM")
                elif question in CONFIRMED and a != "yes":
                    why.append("not confirmed")
                elif question == "pair.leak" and a == "yes":
                    why.append("reveals the outcome")
            if why:
                item, part = u["item"], u["q"].rsplit(".", 1)[0]
                texts = {x["id"]: x["text"] for c in item.get("causes", []) for x in (c, *c["developments"])}
                out.append({"why": why, "question": question, "q": u["q"], "given": u["given"], "llm": u["llm"], "case_id": u["case"], "item": item["id"],
                            "about": texts.get(part) or item.get("statement") or item.get("expected") or item.get("title"), "title": item.get("title")})
    return out


def write(state: State) -> StageResult:
    ctx, at = state.ctx, files(state.ctx.paths)
    write_jsonl(at["items"], state.items)
    write_jsonl(at["llm"], (state.llm[i["id"]] for i in state.items))
    write_json(at["population"], state.population)
    everyone = {n: a for n, a in answers.read_all().items() if a}
    began = {n: min(r["time"] for r in a.values()) for n, a in everyone.items()}
    code = {n: f"A{i}" for i, n in enumerate(sorted(everyone, key=lambda n: began[n]), 1)}   # as they go into a paper
    datasets = [d for d in registry.DATASETS if files(DatasetPaths(d))["items"].is_file()]
    populations = {d: read_json(files(DatasetPaths(d))["population"]) for d in datasets if files(DatasetPaths(d))["population"].is_file()}
    own = collect([ctx.dataset], everyone)
    numbers = measure(own, populations)
    write_jsonl(at["disagreements"], to_look_at(own))
    lines = ["# What people say about the LLM's work", "", "Written by `build_dataset.py --stage human`. The definitions: `src/dataset_creation/stages/human/report.py`.", ""]
    everything = collect(datasets, everyone)
    if everything:
        lines += ["People: " + ", ".join(f"{code[n]} = {n}" for n in sorted(code, key=code.get)), "",
                  "The kappas describe the sample, which has as many pairs of each grade as of any other, and not all pairs.", ""]
        together = {q: kept for q, us in everything.items() if (kept := [u for u in us if u["dataset"] not in APART])}
        if together:
            lines += section("All datasets except Dr-CiK", measure(together, populations), code)
        for d in datasets:
            of_one = {q: [u for u in us if u["dataset"] == d] for q, us in everything.items()}
            if any(of_one.values()):
                lines += section(d, measure(of_one, populations), code, APART.get(d, ""))
    else:
        lines += ["No answers yet: run `python experiments/dataset_creation/annotate.py`.", ""]
    path = stage_root("human") / "report.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    state.steps["write"] = {"folder": str(ctx.paths.stage_dir(ctx.stage)), "items": len(state.items),
                            "answered_questions": sum(map(len, own.values())), "people": len({n for us in own.values() for u in us for n in u["given"]}), "report": str(path)}
    n = len({i["case_id"] for i in state.items})
    return StageResult(n_in=n, n_out=n, task2_in=n, task2_out=n, sample=False, sections=prune({"steps": state.steps, "result": numbers}), config=state.cfg)
