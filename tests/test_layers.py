"""The layers of src/dataset_creation, checked on the imports of its files (also those inside functions). No code is run.

    python -m unittest discover tests
"""

import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "src" / "dataset_creation"
BASE = {"registry", "schema", "windows"}
#: What each part may import, besides itself. The runner reaches the stages and the datasets by name (registry.py).
MAY = {
    **{m: BASE for m in BASE},
    "pipeline": BASE,
    "external": BASE,
    "shared": BASE | {"pipeline"},
    "stages": BASE | {"pipeline", "external", "shared"},
    "datasets": BASE | {"external", "shared", "stages"},
}
#: What a dataset uses of a stage: its contract, and for the rules of stage reference the helpers made for them.
FOR_DATASETS = {"contract", "markets", "values"}


def imports(path: Path) -> set[tuple[str, ...]]:
    """The modules of dataset_creation a file imports, as parts: ("shared", "pool", "store"); a name imported from a
    module counts as a part of it."""
    out = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        names = []
        if isinstance(node, ast.ImportFrom) and node.module:
            names = [f"{node.module}.{a.name}" for a in node.names]
        elif isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        out |= {tuple(n.split(".")[1:]) for n in names if n.startswith("dataset_creation.")}
    return out


class Layers(unittest.TestCase):
    def test_each_part_imports_only_what_it_may(self):
        wrong = []
        for path in sorted(ROOT.rglob("*.py")):
            here = path.relative_to(ROOT).with_suffix("").parts
            if here == ("__init__",):
                continue
            for there in imports(path):
                ok = there[0] == here[0] or there[0] in MAY[here[0]]
                if there[0] == "stages" and here[0] == "datasets":
                    ok = bool(FOR_DATASETS & set(there[2:3]))
                elif there[0] == here[0] == "stages" and there[1] != here[1]:
                    ok = there[2:3] == ("contract",)      # of another stage only what it asks of a dataset
                elif there[0] == here[0] == "datasets":
                    ok = there[1] in (here[1], "common")
                if not ok:
                    wrong.append(f"{'/'.join(here)}.py imports {'.'.join(there)}")
        self.assertEqual(wrong, [])


if __name__ == "__main__":
    unittest.main()
