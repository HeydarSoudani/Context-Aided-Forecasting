"""The source datasets: one package each, named in ``registry.DATASETS``.

    <name>/__init__.py    what the release is and gives; INFO, RAW
    <name>/source/        for stage source: download.py, load.py, optionally complete.py, and their helpers
                          (stages/source/contract.py)
    <name>/reference.py   for stage reference: rules, a judge, how its values compare
                          (stages/reference/contract.py)

A stage a dataset has nothing special for needs no module: the contract's defaults apply. ``common.py``:
helpers of the loaders.
"""
