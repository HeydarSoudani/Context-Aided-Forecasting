"""Search-space reduction: which of the articles of a case's days an LLM judges. The searching itself is src/retriever/, which knows no
case and no stage; here is what belongs to the pipeline:

  select.py       ``open_search(ctx)``, ``Search.select``: the only part the stages use
  news_index.py   the one index of every stored article: where it is, and how the store (shared/pool/store.py) fills it

Built by step index of stage corpus, checked by src/retriever/indexing/index_test.py. Java is started only when something is indexed or
searched: a run without the search needs neither Pyserini nor Java.
"""
