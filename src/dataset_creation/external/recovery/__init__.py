"""Recovering text a release names by URL only: what the datasets share in step ``complete`` of stage questions.

    wayback.py  the Wayback captures of a page: the CDX index, else the availability API
    extract.py  the text of a fetched page (HTML, PDF), and whether it is the document looked for
    passes.py   one pass over the documents to do, with a thread pool, a bar and a time budget; what earlier
                runs recovered (articles.jsonl, log.jsonl): runs resume and add up

The requests themselves (throttle, retries, URL forms): utils/web.py. The same documents looked up in
our forecast-news download, without network: external/lookup.py. What is specific to a dataset is in
``datasets/<name>/complete.py``: which documents, how a fetched page is verified, which passes run.
"""
