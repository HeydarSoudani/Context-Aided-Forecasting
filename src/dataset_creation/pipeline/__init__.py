"""The framework the stages run in. It knows no stage and no dataset: it reads their names from the registry.

    runner.py      runs the stages in order; what a shared stage (all datasets at once) works with
    context.py     what a stage gets: its dataset, config, paths, and the cases of the stage before it
    funnel.py      what a stage did to the cases of a dataset (funnel.json); quartiles of a metric
    sample.py      the cases a stage leaves to read by hand (sample.jsonl)
    paths.py       the stage folders of data_build/
    status.py      ``build_dataset.py --status``
    llm_calls.py   the LLM calls of a stage, cached
    prompts.py     the prompts of those calls, kept beside the code that asks them
"""
