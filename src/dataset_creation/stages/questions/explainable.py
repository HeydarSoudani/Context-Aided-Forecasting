"""Ask an LLM whether the misses of the drawn questions can be explained, and compare it with a person; no step of the stage.
Needs src/ on the path (source scripts/_activate.sh, or PYTHONPATH=src) and the cases of stage questions.

    python -m dataset_creation.stages.questions.explainable ask --llm-model openrouter/qwen/qwen3.8-27b   # those a person has decided
    python -m dataset_creation.stages.questions.explainable ask --llm-model ... --all                       # the others too
    python -m dataset_creation.stages.questions.explainable compare                                         # LLM against person; no LLM call

One call per question, on its text, how it is settled, y_hat and y (prompts/explainable/). The answer goes to ``llm`` and ``llm_why`` of
src/dataset_creation/annotations/questions/question_checks/<dataset>.yaml (shared/question_checks.py) and decides nothing: ``explainable`` is a
person's. Decide first and ask then, so that the LLM does not lead: without ``--all`` only decided questions are asked.
"""

import argparse
from pathlib import Path

from pydantic import BaseModel

from dataset_creation.pipeline import prompts, runner
from dataset_creation.pipeline.llm_calls import LLMCalls
from dataset_creation.schema import Case
from dataset_creation.shared import question_checks
from utils.io import iter_jsonl
from utils.paths import CONFIG_DIR

PROMPT = prompts.single(Path(__file__).parent / "prompts" / "explainable")
MAX_CRITERIA = 3000   # characters of how a question is settled
DATASET = "polymarket"


class Answer(BaseModel):
    reason: str
    explainable: bool


def messages(item: tuple[dict, str]) -> list[dict]:
    row, criteria = item
    return PROMPT.messages(question=row["question"], criteria=criteria[:MAX_CRITERIA] or "not said", y_hat=row["y_hat"], y=row["y"])


def ask(calls: LLMCalls, criteria: dict[str, str], every: bool = False) -> int:
    """Asks the questions that have cases (``criteria``: case id -> how it is settled); returns how many were answered."""
    checks = question_checks.load(DATASET)
    rows = [r for r in checks.values() if r["case"] in criteria and (every or r["explainable"] is not None)]
    answers = calls.run("explainable", [(r, criteria[r["case"]]) for r in rows], messages, Answer)
    # read again: a person may have edited the file while the model was working
    checks, done = question_checks.load(DATASET), 0
    for row, answer in zip(rows, answers):
        now = checks.get(row["case"])
        if answer is not None and now is not None and all(now[k] == row[k] for k in question_checks.SEEN):
            now.update(llm=answer.explainable, llm_why=answer.reason)
            done += 1
    if done:
        question_checks.save(DATASET, list(checks.values()))
    return done


def compare() -> dict:
    """The questions both decided: {n, agree, llm_only (the LLM keeps it, the person does not), person_only, rows: those they differ on}."""
    both = [r for r in question_checks.load(DATASET).values() if r["explainable"] is not None and r.get("llm") is not None]
    differ = [r for r in both if r["llm"] != r["explainable"]]
    return {"n": len(both), "agree": len(both) - len(differ), "llm_only": sum(r["llm"] for r in differ),
            "person_only": sum(r["explainable"] for r in differ), "rows": differ}


def show() -> None:
    c = compare()
    if not c["n"]:
        print("no question has both a decision and an answer of the LLM yet")
        return
    print(f"{c['agree']} of {c['n']} the same ({c['agree'] / c['n']:.0%}); only the LLM would keep {c['llm_only']}, only the person {c['person_only']}")
    for r in c["rows"]:
        print(f"[person {'yes' if r['explainable'] else 'no'}, LLM {'yes' if r['llm'] else 'no'}] {r['question']}\n"
              f"      expected {r['y_hat']}, became {r['y']}\n      LLM: {r['llm_why']}")


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m dataset_creation.stages.questions.explainable", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["ask", "compare"])
    ap.add_argument("--all", action="store_true", help="ask: also the questions no person has decided yet")
    ap.add_argument("--llm-backend", default="api", choices=["api", "vllm"])
    ap.add_argument("--llm-model", default=None, help="ask: the model, by the backend's name for it")
    ap.add_argument("--llm-workers", default=0, type=int, help="calls at once; 0 = auto")
    ap.add_argument("--config", type=Path, default=CONFIG_DIR / "build_dataset.yaml")
    args = ap.parse_args()
    if args.what == "ask":
        if not args.llm_model:
            ap.error("ask needs --llm-model")
        llm = {"backend": args.llm_backend, "model": args.llm_model, "workers": args.llm_workers}
        ctx = runner.context(DATASET, "questions", args.config, overrides={"llm": llm})
        file = ctx.paths.stage_file("questions")
        if not file.is_file():
            ap.error(f"{file} is not there: run stage questions with --source polymarket first")
        criteria = {c.case_id: c.resolution_criteria or "" for c in map(Case.from_dict, iter_jsonl(file))}
        print(f"{ask(LLMCalls(ctx, ctx.cfg['llm']), criteria, args.all)} questions answered, in {question_checks.path(DATASET)}")
    show()


if __name__ == "__main__":
    main()
