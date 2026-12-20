"""The source datasets: one package each, named in ``registry.DATASETS``.

    <name>/__init__.py   what the release is and gives; INFO, RAW
    <name>/download.py   download(cfg) -> str              step 1 of stage source
    <name>/load.py       load(cfg) -> (cases, documents)   step 2: the release as it is, in our format
    <name>/complete.py   optional, step 4: what the release withholds, fetched and verified
                         (DEFAULTS, fetch, apply, report, summary)
    <name>/<stage>.py    optional: this dataset's own version of a later stage (run(ctx))
"""
