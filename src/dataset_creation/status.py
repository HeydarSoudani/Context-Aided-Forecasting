"""``build_dataset.py --status``: how far every stage is, without running anything."""

from pathlib import Path

from dataset_creation import registry
from dataset_creation.pipeline import console, runner
from utils.io import read_json


def show(stages: list[str], config: Path) -> None:
    for name in stages:
        print(f"{name}")
        module = registry.stage(name)
        if hasattr(module, "status"):   # the shared stages describe their own steps
            module.status(config)
        rows = []
        for dataset in registry.DATASETS:
            ctx = runner.context(dataset, name, config)
            funnel = ctx.paths.build / "funnel.json"
            entry = read_json(funnel).get(name) if funnel.is_file() else None
            if entry is None or not ctx.paths.stage_file(name).is_file():
                rows.append([dataset, "not run", "", "", ""])
            else:
                rows.append([dataset, entry["finished"][:16].replace("T", " "), entry["n_out"], entry["task2_out"],
                             ", ".join(f"{n} {r}" for r, n in {**entry["removed"], **entry["excluded"]}.items()) or "-"])
        if all(r[1] == "not run" for r in rows):
            print("  not run")
        else:
            console.table(["dataset", "last run (UTC)", "cases", "task 2", "removed / excluded"], rows)
        print()
