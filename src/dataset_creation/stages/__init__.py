"""The stages, in the order of ``registry.STAGES`` (the one list of them, with what each does).

A stage is a package: its ``__init__`` is its spec (its steps, its exclusion reasons, its metrics, what
its sample shows) and runs the steps in order; a step is a module of the same name, or, when it is a few
lines, a function beside a neighbour (the spec says where); ``contract.py`` says what a dataset provides for
the stage; ``report.py`` holds what it prints and writes, and its part of ``--status``.
``source`` and ``corpus`` run on all datasets at once (``run_all(run)``), the others per dataset
(``run(ctx)``). relevance, filter and export are specs only so far, one module each.
"""
