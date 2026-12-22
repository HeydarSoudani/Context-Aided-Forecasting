"""The prompts of the LLM steps. A prompt is a folder with ``system.txt`` and ``user.txt``, kept beside
the code that asks it, so that a step and its wording are read together:

    stages/<stage>/prompts/<step>/                 a step every dataset shares (causes: extract, knowable;
                                                   relevance: the judge of r(d, k); filter: the leak judge)
    datasets/<name>/prompts/<stage>_<step>/        a dataset's own task (reference_judge: the closed question
                                                   its judge asks; it never shows y)

``messages(folder, **values)`` fills the ``$name`` placeholders (string.Template; JSON braces need no
escaping) and returns the chat messages. A placeholder without a value is an error.

    HERE = Path(__file__).parent / "prompts"
    calls.run("judge", items, lambda item: prompts.messages(HERE / "reference_judge", question=item.question), Schema)
"""

from functools import lru_cache
from pathlib import Path
from string import Template


@lru_cache(maxsize=None)
def _template(folder: Path, part: str) -> Template:
    return Template((folder / f"{part}.txt").read_text(encoding="utf-8"))


def messages(folder: Path, **values) -> list[dict]:
    return [{"role": "system", "content": _template(folder, "system").substitute(values).strip()},
            {"role": "user", "content": _template(folder, "user").substitute(values).strip()}]
