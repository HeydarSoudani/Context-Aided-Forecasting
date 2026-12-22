"""External corpora and what the stages share about them.

    forecast_news.py    HF shash42/forecast-news: the days the cases need, downloaded by stage source
    lookup.py           documents looked up by URL in that download (no network)
    keys.py             when two documents are the same (URL, else text)
    language.py         fastText language identification

Downloads live under CAF_CORPUS_ROOT. The merged corpus is built by stage corpus (``stages/corpus/``).
"""
