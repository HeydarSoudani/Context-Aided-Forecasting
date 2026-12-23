"""JSON / JSONL reading and writing. Writes are atomic (temp file, then rename)."""

import json
import os
from pathlib import Path
from typing import Any, Iterable, Iterator


def iter_jsonl(path: Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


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


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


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
