"""The source datasets: one package each, named in ``registry.DATASETS``.

    <name>/__init__.py    what the release is and gives; INFO, RAW
    <name>/questions.py   for stage questions: the release, downloaded and in our format; complete.py, optional:
                          what it withholds of its questions; their helpers beside them (stages/questions/contract.py)
    <name>/texts.py       for stage articles, optional: the text of documents it names by URL only (stages/articles/contract.py)
    <name>/reference.py   for stage reference: rules, a judge, how its values compare
                          (stages/reference/contract.py)
    <name>/causes.py      for stage causes: how a miss is worded, its passages (stages/causes/contract.py)

A stage a dataset has nothing special for needs no module: the contract's defaults apply. ``common.py``:
helpers of the loaders.
"""
