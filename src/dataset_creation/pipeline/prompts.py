"""The prompts of the LLM steps, and the check of the quotes they return. A prompt is a folder with ``system.txt`` and ``user.txt``, kept beside
the code that asks it, so that a step and its wording are read together:

    stages/<stage>/prompts/<step>/        (reference: judge; causes: cause_extraction,
                                          cause_selection, development_proposal; relevance: judge;
                                          filter: the leak judge)

Every system.txt has the same parts in the same order: the task in one sentence, ``== Grades ==`` or
``== Definitions ==``, ``== Rules ==``, ``== Output ==``, ``== Examples ==``. There are two kinds of step:

  a passage judge     reads one passage per call, grades it 0 to 3 (only a 3 counts) and must quote it: code
                      checks the quote (``quoted``)
  a statement step    works on the statements a passage judge gave (causes: cause_selection,
                      development_proposal); cause_selection names the ids of those it used

and one order of the reply's keys: what is judged (the ids of a statement step), the reason, the quote,
then the grade or the decisions, then the value. Wording for several prompts can be written once, in
shared_prompt_parts.txt (now used by the judge of stage relevance only), and named in a system.txt as ``{shared_<section>}`` (the judge of stage reference
is older than it and has its own wording: a changed prompt would be asked, and paid, again).

The task is worded once, with a file per variant (a dataset) beside the two:

    system.txt     the task, with ``{placeholder}`` lines the variant fills
    user.txt       the user message, with ``$name`` placeholders
    <variant>.txt  ``---name---`` sections: those of ``fills`` go into the system prompt as they are, the
                   others are parts the code fills itself (``Variant.part``: ``$name`` placeholders)

``variants(folder, ...)`` builds every variant when it is called, at import of the step, and fails there on
a file with text before its first section, a section it does not know, a missing required one, or a
placeholder nothing fills. A placeholder whose section is absent is removed with its line.

A ``$name`` without a value is an error. A literal dollar sign is written ``$$`` in user.txt and in the
parts, and as it is in system.txt and in the sections that fill it.

``quoted``: is a quote in the text it is said to come from? Every step that reads a passage must quote it,
and code checks the quote here, the same way in every stage.
"""

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from string import Template

_SECTION = re.compile(r"^---(\w+)---$", re.MULTILINE)
SHARED = Path(__file__).with_name("shared_prompt_parts.txt")   # its sections fill {shared_<name>} of a system.txt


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


def _core(folder: Path) -> str:
    """The folder's system.txt with the shared parts it names (``{shared_<name>}``) filled in."""
    text = (folder / "system.txt").read_text(encoding="utf-8").strip()
    shared = sections(SHARED)
    for name in set(re.findall(r"\{shared_(\w+)\}", text)):
        if name not in shared:
            raise ValueError(f"{folder}/system.txt: {SHARED.name} has no section ---{name}---")
        text = text.replace("{shared_" + name + "}", shared[name])
    return text


def single(folder: Path) -> Variant:
    """The prompt of a folder without variants: system.txt and user.txt."""
    return Variant(folder.name, _core(folder), Template((folder / "user.txt").read_text(encoding="utf-8")), {})


def variants(folder: Path, fills: dict[str, str], required: tuple[str, ...] = (), parts: tuple[str, ...] = (),
             skip: tuple[str, ...] = ()) -> dict[str, Variant]:
    """Every variant of a folder. ``fills``: section name -> the ``{placeholder}`` of system.txt it fills;
    ``required``: sections every variant has; ``parts``: the names (or ``<name>_<kind>``) of the sections
    the code fills itself; ``skip``: files of the folder that are no variant."""
    core = _core(folder)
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
            system = system.replace("{" + placeholder + "}", body)
        out[path.stem] = Variant(path.stem, system, user, own)
    return out


# ── quotes ──────────────────────────────────────────────────────────────────────
MAX_LEFT_OUT = 400   # more, and it is put together from two places of the text
_LEFT_OUT = re.compile(r"\[?(?:\.{3,}|…)\]?")
_SIGNS = str.maketrans("‘’“”‐‑‒–—−", "''\"\"------")


def plain(text: str) -> str:
    """The text without what does not matter in a comparison: case, spaces, invisible characters, the kind
    of quotation marks and dashes, and full stops and quotation marks at the ends."""
    text = unicodedata.normalize("NFKC", text or "").translate(_SIGNS)
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")   # zero-width characters of web pages
    return re.sub(r"\s+", " ", text).strip(" .…\"'").lower()


def quoted(quote: str | None, text: str) -> bool:
    """Is the quote in the text (compared as ``plain``)? One that leaves words out ("the ramp ... was closed") is when
    its parts are there in that order, each at most ``MAX_LEFT_OUT`` characters after the one before it."""
    q, text = plain(quote or ""), plain(text)
    if not q or q in text:
        return bool(q)
    parts = [p for p in map(plain, _LEFT_OUT.split(quote)) if p]
    if len(parts) < 2:
        return False
    between = ".{0,%d}?" % MAX_LEFT_OUT
    return re.search(between.join(map(re.escape, parts)), text, re.S) is not None
