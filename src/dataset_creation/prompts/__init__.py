"""The prompts of the LLM steps: one folder per step, ``system.txt`` and ``user.txt`` (README.md lists them).

``messages(step, **values)`` fills ``$name`` placeholders (string.Template; JSON braces need no
escaping) and returns the chat messages. A placeholder without a value is an error.
"""

from functools import lru_cache
from pathlib import Path
from string import Template

HERE = Path(__file__).parent


@lru_cache(maxsize=None)
def _template(step: str, part: str) -> Template:
    return Template((HERE / step / f"{part}.txt").read_text(encoding="utf-8"))


def messages(step: str, **values) -> list[dict]:
    return [{"role": "system", "content": _template(step, "system").substitute(values).strip()},
            {"role": "user", "content": _template(step, "user").substitute(values).strip()}]
