"""Stage reference, step confirm: a y_hat the judge found in a text counts once a person has confirmed it.

A market's price or an official forecast is a record. What a judge read in an article is a reading, so a person looks at it:
src/dataset_creation/annotations/reference/y_hat_checks/<dataset>.yaml, a list of

    case, question, y       the case (for the reader)
    y_hat, t0, statements   what the stage found: the expectation, its day, how many documents state it
    quote, title, doc_id    where the newest of them says so
    confirmed               true: used. false: not what was expected. null: not looked at yet, not used

This step adds the cases that are new to it and never removes one. When the y_hat, T0 or the quote of a case is another one than was
confirmed, it is asked again (null). Only the last word is a person's: run the stage again after editing the file (the
judge's answers come from the cache).

Excludes: ``y_hat_not_confirmed`` (null) and ``y_hat_rejected`` (false); their row keeps the T0 and y_hat that were proposed.
``reference.unconfirmed_y_hat: true`` uses those not looked at too, for a trial only.
Not asked for a dataset with a T0 of its own (Dr-CiK): more than half of the statements must agree there (``JUDGE_MAJORITY``).
"""

import yaml

from dataset_creation.stages.reference.work import State, Work
from utils.paths import CHECKED_ROOT

FOLDER = CHECKED_ROOT / "reference" / "y_hat_checks"
FOUND = ("y_hat", "t0", "quote")   # what a person confirmed: another one is asked again
HEADER = """# What the judge of stage reference found people expected, to be checked by a person.
# See src/dataset_creation/stages/reference/confirm.py. Set "confirmed" of each: true (before the outcome this was the
# prevailing expectation, and the quote says so) or false. Then run stage reference again.
"""


def path(dataset: str):
    return FOLDER / f"{dataset}.yaml"


def load(dataset: str) -> dict[str, dict]:
    file = path(dataset)
    rows = yaml.safe_load(file.read_text(encoding="utf-8")) if file.is_file() else None
    return {r["case"]: r for r in rows or []}


def save(dataset: str, rows: list[dict]) -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    body = "\n".join(yaml.safe_dump([r], sort_keys=False, allow_unicode=True, width=1000) for r in rows)
    path(dataset).write_text(HEADER + "\n" + body, encoding="utf-8")


def proposed(w: Work, title: str) -> dict:
    r = w.case.reference
    return {"case": w.case.case_id, "question": w.case.question, "y": w.y, "y_hat": r.value, "t0": w.case.t0,
            "statements": w.day.statements, "quote": r.quote, "title": title, "doc_id": r.doc_id, "confirmed": None}


def run(state: State) -> None:
    dataset, trial = state.ctx.dataset, bool(state.cfg.get("unconfirmed_y_hat"))
    asked = [w for w in state.kept_works if w.part == "judge" and state.hooks.fixed_t0(w.case) is None]
    counts = state.steps["confirm"] = {"cases": len(state.kept), "found_by_the_judge": len(asked)}
    if not asked:
        return
    titles = {(p.case_id, p.doc_id): p.title for p in state.passages}
    checks, new = load(dataset), 0
    for w in asked:
        now = proposed(w, titles.get((w.case.case_id, w.case.reference.doc_id), ""))
        before = checks.get(now["case"])
        if before is None or any(before.get(k) != now[k] for k in FOUND):
            checks[now["case"]] = now
            new += 1
    if new:
        save(dataset, list(checks.values()))
    out = set()
    for w in asked:
        said = checks[w.case.case_id]["confirmed"]
        w.case.meta["reference"]["y_hat_confirmed"] = said
        if said is False or (said is None and not trial):
            state.exclude(w.case, "y_hat_rejected" if said is False else "y_hat_not_confirmed")
            out.add(w.case.case_id)
    state.kept = [c for c in state.kept if c.case_id not in out]
    counts.update(new_to_check=new, **{"pass": len(state.kept)}, file=str(path(dataset)))
