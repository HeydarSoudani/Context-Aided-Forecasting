"""Stage causes, step merge: the causes of a case that are one cause, put together (one call per case with
two or more, asked again on what is left while that gets shorter, at most ``ROUNDS`` times: with many
statements a first answer leaves some apart). Step develop uses it (``merged``) for the stated developments of
a cause too.

A statement step (pipeline/prompts.py): the model names groups of ids, and of each the statement that says it
best, which stands for the group. It words nothing itself: asked to, it joined two statements into a relation no
source gives, while a statement of step explain has a quote that says it. That quote comes first; the other
statements stay with the group as ``wordings``. Code makes sure nothing is lost or added: an id it leaves out
keeps a group of its own, one it names twice stays in the first, one that does not exist is ignored. When a
call fails the statements stay apart. The model answers without thinking: over twenty statements it thought
past any budget.
"""

from pathlib import Path

from pydantic import BaseModel

from dataset_creation.pipeline import prompts
from dataset_creation.stages.causes.work import State, Statement, Work

PROMPT = prompts.single(Path(__file__).parent / "prompts" / "merge")
ROUNDS = 3


class Group(BaseModel):
    reason: str | None = None
    ids: list[str]
    best: str | None = None


class Answer(BaseModel):
    groups: list[Group]


def grouped(statements: list[Statement], answer: Answer) -> list[Statement]:
    left = {f"S{i}": s for i, s in enumerate(statements, 1)}
    out = []
    for g in answer.groups:
        ids = sorted(dict.fromkeys(i for i in g.ids if i in left), key=lambda i: i != g.best)   # the best first
        members = [left.pop(i) for i in ids]
        if not members:
            continue
        out.append(Statement(members[0].text, [e for m in members for e in m.evidence], earlier=[x for m in members for x in m.earlier],
                             wordings=[*members[0].wordings, *(x for m in members[1:] for x in [(m.text, m.evidence[0]), *m.wordings])]))
    out += left.values()
    return sorted(out, key=lambda s: -s.sources)


def merged(state: State, sets: list[tuple[Work, list[Statement]]], step: str) -> list[list[Statement]]:
    """Every set of statements with those that say the same put together, the best sourced first."""
    out = [s for _, s in sets]
    ask = [i for i, s in enumerate(out) if len(s) > 1]
    for _ in range(ROUNDS):
        answers = state.calls.run(step, ask, lambda i: PROMPT.messages(
            question=sets[i][0].miss.question,
            statements="\n".join(f'S{n}: {s.text}\n    Quote: "{s.evidence[0].quote}"' for n, s in enumerate(out[i], 1))), Answer)
        again = []
        for i, answer in zip(ask, answers):
            if answer is None:
                sets[i][0].failed += 1
                continue
            before, out[i] = len(out[i]), grouped(out[i], answer)
            if 1 < len(out[i]) < before:
                again.append(i)
        ask = again
    return out


def run(state: State) -> None:
    before = sum(len(w.found) for w in state.todo)
    for w, found in zip(state.todo, merged(state, [(w, w.found) for w in state.todo], "merge")):
        w.found = found
    state.steps["merge"] = {"causes_before": before, "causes": sum(len(w.found) for w in state.todo)}
