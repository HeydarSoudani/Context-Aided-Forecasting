"""External corpora and what the stages share about them.

    forecast_news.py    HF shash42/forecast-news: the days the cases need, downloaded by stage source
    lookup.py           when two documents are the same (URL, else text); documents looked up by URL in
                        that download (no network)
    merged.py           the merged pool: its files, its documents and their excerpts
    pool.py             the documents of a case between two days, for the stages after pool
    language.py         fastText language identification

Downloads live under CAF_CORPUS_ROOT. The merged pool is built by stage pool (``stages/pool/``)
and read through merged.py and pool.py.
"""
