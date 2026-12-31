"""The framework the stages run in. It knows no stage and no dataset: it reads their names from the registry.

    runner.py      runs the stages in order; what a shared stage (all datasets at once) works with; the step
                   loop of the others; ``build_dataset.py --status``
    context.py     what a stage gets: its dataset, config, paths, and the cases of the stage before it
    funnel.py      what a stage did to the cases of a dataset (funnel.json); quartiles of a metric
    samples.py     what a stage leaves to read by hand: a file per case, or a sample (articles)
    paths.py       the stage folders of data_build/
    llm_calls.py   the LLM calls of a stage, cached
    state.py       what the stages per dataset have in common: the state their steps hand on, the last step
    prompts.py     the prompts of those calls, kept beside the code that asks them; the check of a quote
"""
