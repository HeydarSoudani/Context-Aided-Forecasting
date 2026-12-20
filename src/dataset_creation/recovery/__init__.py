"""Recovering text a release names by URL only: what the ``complete`` step of the datasets shares.

    web.py      fetching: throttle, retries, Wayback captures, URL forms, which services answer
    extract.py  the text of a fetched page (HTML, PDF), and whether it is the document looked for
    state.py    what earlier runs recovered (articles.jsonl, log.jsonl): runs resume and add up
    passes.py   one pass over the documents to do, with a thread pool, a bar and a time budget
    lookup.py   the same documents looked up by URL in our forecast-news download (no network)

What is specific to a dataset is in ``datasets/<name>/complete.py``: which documents, how a
fetched page is verified, and which passes run.
"""
