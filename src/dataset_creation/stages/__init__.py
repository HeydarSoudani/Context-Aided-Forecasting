"""The stages, in the order of ``registry.STAGES`` (the one list of them, with what each does).

A stage is a package: its ``__init__`` is its spec (its steps, its exclusion reasons, its metrics, what
its sample shows) and runs the steps in order; each step is a module of the same name; ``contract.py``
says what a dataset provides for it; ``report.py`` holds what it prints and its part of ``--status``.
``source`` and ``corpus`` run on all datasets at once (``run_all(run)``), the others per dataset
(``run(ctx)``). causes, relevance, filter and export are specs only so far, one module each.
"""
