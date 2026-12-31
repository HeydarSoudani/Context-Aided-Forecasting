"""Stage reference, step confirm: a y_hat the judge found in a text counts once a person has confirmed it.

A market's price or an official forecast is a record. What a judge read in an article is a reading, so a person looks at it:
src/dataset_creation/annotations/reference/y_hat_checks/<dataset>.yaml, a list of

    case, question, y       the case (for the reader)
    y_hat, t0, statements   what the stage found: the expectation, its day, how many documents state it
    confirmed               true: used. false: not what was expected. null: not looked at yet, not used
    reason                  why the judge read it so (its own words), in the newest of these documents
    doc_id, title, passage  that document: the text the judge read

This step adds the cases that are new to it and never removes one. When the y_hat, T0 or the document of a case is another one than was
confirmed, it is asked again (null). What a person said is in that file only. Only the last word is a person's: run the stage again after editing the file (the
judge's answers come from the cache).

Excludes: ``y_hat_not_confirmed`` (null) and ``y_hat_rejected`` (false); their row keeps the T0 and y_hat that were proposed.
``reference.unconfirmed_y_hat: true`` uses those not looked at too, for a trial only.
A y_hat of an earlier run that is kept (``Work.saved``) gets what the person has said since (``kept_before``), so this needs no LLM.
Not asked for a dataset with a T0 of its own (Dr-CiK): its forecasts are of a made-up world, stated as such.
"""

import yaml

from dataset_creation.schema import KEPT
from dataset_creation.stages.reference.work import State, Work
from utils.paths import CHECKED_ROOT

FOLDER = CHECKED_ROOT / "reference" / "y_hat_checks"
FOUND = ("y_hat", "t0", "doc_id")   # what a person confirmed: another one is asked again
HEADER = """# What the judge of stage reference found people expected, to be checked by a person.
# See src/dataset_creation/stages/reference/confirm.py. Set "confirmed" of each: true (before the outcome this was the
# prevailing expectation, and the passage says so) or false. Then run stage reference again.
"""


class Dumper(yaml.SafeDumper):
    """Writes a text of several lines as it is read."""


Dumper.add_representer(str, lambda d, s: d.represent_scalar("tag:yaml.org,2002:str", s, style="|" if "\n" in s else None))


def path(dataset: str):
    return FOLDER / f"{dataset}.yaml"


def load(dataset: str) -> dict[str, dict]:
    file = path(dataset)
    rows = yaml.safe_load(file.read_text(encoding="utf-8")) if file.is_file() else None
    return {r["case"]: r for r in rows or []}


def save(dataset: str, rows: list[dict]) -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    body = "\n".join(yaml.dump([r], Dumper=Dumper, sort_keys=False, allow_unicode=True, width=1000) for r in rows)
    path(dataset).write_text(HEADER + "\n" + body, encoding="utf-8")


def proposed(w: Work, p) -> dict:
    """``p``: the passage of y_hat (judge.Passage)."""
    r = w.case.reference
    return {"case": w.case.case_id, "question": w.case.question, "y": w.y, "y_hat": r.value, "t0": w.case.t0,
            "statements": w.day.statements, "confirmed": None, "reason": p.answer.reason, "doc_id": r.doc_id, "title": p.title,
            "passage": "\n".join(line.rstrip() for line in p.text.splitlines())}


def kept_before(state: State, trial: bool) -> list:
    """The cases kept from an earlier run that pass, after what a person has said of them since."""
    works = [w for w in state.todo if w.saved is not None]
    checks = load(state.ctx.dataset) if works else {}
    for w in works:
        case = w.case
        if case.reference is None or case.reference.kind != "statement" or state.hooks.fixed_t0(case) is not None:   # nobody is asked about it
            continue
        now, said = {"y_hat": case.reference.value, "t0": case.t0, "doc_id": case.reference.doc_id}, checks.get(case.case_id) or {}
        ok = said.get("confirmed") if all(said.get(k) == now[k] for k in FOUND) else None
        case.status, case.reason = KEPT, None
        if ok is False or (ok is None and not trial):
            state.exclude(case, "y_hat_rejected" if ok is False else "y_hat_not_confirmed")
    return [w for w in works if w.case.kept]


def run(state: State) -> None:
    trial = bool(state.cfg.get("unconfirmed_y_hat"))
    asked = [w for w in state.kept_works if w.part == "judge" and state.hooks.fixed_t0(w.case) is None]
    counts = state.steps["confirm"] = {"cases": len(state.kept), "found_by_the_judge": len(asked)}
    before = kept_before(state, trial)
    if before:
        counts["kept_from_before"] = len(before)
    decide(state, asked, counts, trial)
    state.kept += [w.case for w in before]
    counts["pass"] = len(state.kept)


def decide(state: State, asked: list[Work], counts: dict, trial: bool) -> None:
    """What a person said of the cases the judge found in this run; the new ones go into the file."""
    dataset = state.ctx.dataset
    if not asked:
        return
    read = {(p.case_id, p.doc_id): p for p in state.passages if p.used == "statement"}
    checks, new = load(dataset), 0
    for w in asked:
        now = proposed(w, read[w.case.case_id, w.case.reference.doc_id])
        before = checks.get(now["case"])
        if before is None or any(before.get(k) != now[k] for k in FOUND):
            checks[now["case"]] = now
            new += 1
    if new:
        save(dataset, list(checks.values()))
    out = set()
    for w in asked:
        said = checks[w.case.case_id]["confirmed"]
        if said is False or (said is None and not trial):
            state.exclude(w.case, "y_hat_rejected" if said is False else "y_hat_not_confirmed")
            out.add(w.case.case_id)
    state.kept = [c for c in state.kept if c.case_id not in out]
    counts.update(new_to_check=new, file=str(path(dataset)))
