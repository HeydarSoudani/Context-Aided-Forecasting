"""JSON / JSONL reading and writing. Writes are atomic (temp file, then rename), but for the files that grow a row
at a time (``append_jsonl``): a run that is killed can leave half a row in those. ``iter_appended`` reads them."""

import json
import os
from pathlib import Path
from typing import Any, BinaryIO, Iterable, Iterator

from utils import console


def iter_jsonl(path: Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


_BROKEN: set[tuple[Path, int]] = set()   # the broken rows already named in a warning


def iter_appended(path: Path) -> Iterator[dict]:
    """The rows of a file written by ``append_jsonl``. One that was cut off is left out, with a warning: what it
    held is done again, as if it had never been written."""
    with open(path, "rb") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:   # also bytes that are no text: cut within a letter
                if (path, n) not in _BROKEN:
                    _BROKEN.add((path, n))
                    console.say(f"    WARNING: {path}: line {n} is broken (a run was stopped while writing it?) and left out")
                continue
            yield row


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    n = 0
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    os.replace(tmp, path)
    return n


def open_to_append(path: Path) -> BinaryIO:
    """The file, open at its end, on a new line also when its last row was cut off."""
    path.parent.mkdir(parents=True, exist_ok=True)
    f = open(path, "ab+")
    if f.seek(0, os.SEEK_END):
        f.seek(-1, os.SEEK_END)
        if f.read(1) != b"\n":
            f.write(b"\n")
    return f


def append_row(f: BinaryIO, row: dict) -> None:
    f.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
    f.flush()


def append_jsonl(path: Path, row: dict) -> None:
    with open_to_append(path) as f:
        append_row(f, row)


def read_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def readable(obj: Any, width: int = 110, indent: int = 1, level: int = 0) -> str:
    """JSON to read by hand: indented, but a dict or list that fits in ``width`` characters stays on
    one line (a row of a timeline, a few counts)."""
    flat = json.dumps(obj, ensure_ascii=False)
    if not isinstance(obj, (dict, list)) or not obj or len(flat) <= width:
        return flat
    pad, end = " " * indent * (level + 1), " " * indent * level
    if isinstance(obj, dict):
        items = [f"{pad}{json.dumps(str(k), ensure_ascii=False)}: {readable(v, width, indent, level + 1)}" for k, v in obj.items()]
        return "{\n" + ",\n".join(items) + f"\n{end}}}"
    return "[\n" + ",\n".join(pad + readable(v, width, indent, level + 1) for v in obj) + f"\n{end}]"


def write_readable(path: Path, obj: Any) -> None:
    """``write_json`` for a file to read by hand (``readable``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(readable(obj) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def file_signature(path: Path) -> list | None:
    """[modification time, size] of a file, to tell whether it changed; None when it is missing."""
    if not path.is_file():
        return None
    st = path.stat()
    return [int(st.st_mtime), st.st_size]
