"""What several stages use about a case and its documents. It knows no stage.

    pool/         the merged pool as the stages after articles read it (built by stages/articles/): store.py, its files and
                  the text of a document; documents.py, the documents of a case between two days
    text.py       words, expectation words, copies, the excerpt a judge reads
    passages.py   a document as a passage judge reads it, and what came of it
    leads.py      the datasets' own annotations, in one form
"""
