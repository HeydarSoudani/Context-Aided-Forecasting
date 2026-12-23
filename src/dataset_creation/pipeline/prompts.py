"""The prompts of the LLM steps. A prompt is a folder with ``system.txt`` and ``user.txt``, kept beside
the code that asks it, so that a step and its wording are read together:

    stages/<stage>/prompts/<step>/        (reference: judge; causes: extract, knowable; relevance: the
                                          judge of r(d, k); filter: the leak judge)

Two kinds of folder:

  plain      ``messages(folder, **values)`` fills the ``$name`` placeholders of both files
             (string.Template; JSON braces need no escaping) and returns the chat messages.

  variants   one task, worded once, with a file per variant (a dataset) beside the two:

                 system.txt     the task, with ``{placeholder}`` lines the variant fills
                 user.txt       the user message, with ``$name`` placeholders
                 <variant>.txt  ``---name---`` sections: those of ``fills`` go into the system prompt
                                (``- `` lines numbered after its last numbered rule), the others are
                                parts the code fills itself (``Variant.part``: ``$name`` placeholders)

             ``variants(folder, ...)`` builds every variant when it is called, at import of the step,
             and fails there on a file with text before its first section, a section it does not
             know, a missing required one, or a placeholder nothing fills. A placeholder whose
             section is absent is removed with its line.

A ``$name`` without a value is an error. A literal dollar sign is written ``$$`` in user.txt and in the
parts, and as it is in system.txt and in the sections that fill it.
"""

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from string import Template

_SECTION = re.compile(r"^---(\w+)---$", re.MULTILINE)
_RULE_NUMBER = re.compile(r"^(\d+)\. ", re.MULTILINE)


@lru_cache(maxsize=None)
def _template(folder: Path, part: str) -> Template:
    return Template((folder / f"{part}.txt").read_text(encoding="utf-8"))


def messages(folder: Path, **values) -> list[dict]:
    return [{"role": "system", "content": _template(folder, "system").substitute(values).strip()},
            {"role": "user", "content": _template(folder, "user").substitute(values).strip()}]


def sections(path: Path) -> dict[str, str]:
    """The ``---name---`` sections of a file."""
    parts = _SECTION.split(path.read_text(encoding="utf-8"))
    if parts[0].strip():
        raise ValueError(f"{path}: text before the first ---section---")
    names = parts[1::2]
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: a section is there twice")
    return {name: body.strip("\n").rstrip() for name, body in zip(names, parts[2::2])}


@dataclass(frozen=True)
class Variant:
    """The prompt of one variant: its system prompt, the user template, and its parts."""

    name: str
    system: str
    user: Template
    parts: dict[str, Template]

    def part(self, name: str, **values) -> str:
        return self.parts[name].substitute(values).strip()

    def messages(self, **values) -> list[dict]:
        return [{"role": "system", "content": self.system},
                {"role": "user", "content": self.user.substitute(values).strip()}]


def _numbered(core: str, placeholder: str, body: str) -> str:
    """The ``- `` lines of ``body`` numbered after the last numbered rule of ``core`` before the placeholder."""
    numbers = _RULE_NUMBER.findall(core[:core.index("{" + placeholder + "}")])
    if not numbers:
        return body
    n, lines = int(numbers[-1]), body.split("\n")
    for i, line in enumerate(lines):
        if line.startswith("- "):
            n += 1
            lines[i] = f"{n}. {line[2:]}"
    return "\n".join(lines)


def variants(folder: Path, fills: dict[str, str], required: tuple[str, ...] = (), parts: tuple[str, ...] = (),
             skip: tuple[str, ...] = ()) -> dict[str, Variant]:
    """Every variant of a folder. ``fills``: section name -> the ``{placeholder}`` of system.txt it fills;
    ``required``: sections every variant has; ``parts``: the names (or ``<name>_<kind>``) of the sections
    the code fills itself; ``skip``: files of the folder that are no variant."""
    core = (folder / "system.txt").read_text(encoding="utf-8").strip()
    user = Template((folder / "user.txt").read_text(encoding="utf-8"))
    for placeholder in fills.values():
        if "{" + placeholder + "}" not in core:
            raise ValueError(f"{folder}/system.txt: no {{{placeholder}}}")
    out = {}
    for path in sorted(folder.glob("*.txt")):
        if path.stem in ("system", "user", *skip):
            continue
        found = sections(path)
        missing = [name for name in required if name not in found]
        if missing:
            raise ValueError(f"{path}: no section " + ", ".join(f"---{m}---" for m in missing))
        system, own = core, {}
        for name, body in found.items():
            if name in fills:
                continue
            if not any(name == p or name.startswith(p + "_") for p in parts):
                raise ValueError(f"{path}: unknown section ---{name}---")
            own[name] = Template(body)
        for name, placeholder in fills.items():
            body = found.get(name, "")
            if not body:
                system = system.replace("{" + placeholder + "}\n", "")
            system = system.replace("{" + placeholder + "}", _numbered(system, placeholder, body) if body else "")
        out[path.stem] = Variant(path.stem, system, user, own)
    return out
