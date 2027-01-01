"""The articles of the cases, read. Every stage and dataset reads them through these modules only, never through those that
write them (external/news.py, which stage corpus runs, and stage reference for what that missed).

    store.py       the usable articles on disk, a day at a time, and the text of one
    documents.py   the documents of a case between two days
"""
