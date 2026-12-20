"""The stages, in the order of ``registry.STAGES``. Each one's docstring is its spec: its steps,
its exclusion reasons, its metrics and what its sample shows.

    source/      every dataset in our format, completed, checked      (all datasets at once)
    corpus/      the merged corpus and each case's coverage            (all datasets at once)
    reference    y_hat, T0, y != y_hat                                 (per dataset; stub)
    causes       causes of the deviation, from post-T0 material        (per dataset; stub)
    relevance    pre-T0 documents per cause                            (per dataset; stub)
    filter       validity and difficulty rules                         (per dataset; stub)
    export       the Task-1 and Task-2 releases                        (per dataset; stub)
"""
