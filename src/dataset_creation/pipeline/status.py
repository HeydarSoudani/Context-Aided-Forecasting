"""``build_dataset.py --status``: how far every stage is, without running anything."""

from pathlib import Path

from dataset_creation import registry
from dataset_creation.pipeline import funnel
from dataset_creation.pipeline.paths import DatasetPaths, stage_root
from utils import console


def show(stages: list[str], config: Path) -> None:
    for name in stages:
        print(f"{name}   ({stage_root(name)})")
        module = registry.stage(name)
        if hasattr(module, "status"):   # the shared stages describe their own steps
            module.status(config)
        rows = []
        for dataset in registry.DATASETS:
            paths = DatasetPaths(dataset)
            entry = funnel.read(paths, name)
            if entry is None or (name not in registry.NO_CASES and not paths.stage_file(name).is_file()):
                rows.append([dataset, "not run", "", "", "", "", ""])
            else:
                rows.append([dataset, entry["finished"][:16].replace("T", " "),
                             "-" if not entry.get("input") else "CHANGED: run again" if funnel.stale(entry) else "current",
                             entry["n_out"], (entry.get("progress") or {}).get("left") or "-", entry["task2_out"],
                             ", ".join(f"{n} {r}" for r, n in {**entry["removed"], **entry["excluded"]}.items()) or "-"])
        if all(r[1] == "not run" for r in rows):
            print("  not run")
        else:
            console.table(["dataset", "last run (UTC)", "input", "cases", "left", "task 2", "removed / excluded"], rows)
        print()
