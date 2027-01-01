"""Retrieval component: every index and every search of the project goes through here. It stands beside ``generator``, and like it knows
nothing of the dataset pipeline: rows go in (``{"id", "text", "day"}``), ids with their scores come out.

  base.py      ``BaseRetriever``: what every retriever does, ``search(query, days, k)``
  factory.py   ``create_retriever("bm25", folder)``
  bm25.py      ``BM25Retriever``
  java.py      Java 21 and the Java library of Pyserini, which BM25 runs on
  indexing/    building an index and adding to it: bm25_index.py

The setup is that of DRA_Uncertainty's ``searcher_component`` and ``data_component/indexing``, with two differences. A search is always
limited to some days, so that nobody sees by mistake what was published later. And there is one file per retriever, imported when it is asked
for: BM25 needs neither PyTorch nor FAISS. A new retriever is one file here, one in indexing/ and its name in factory.py.

Who uses it: dataset_creation/shared/search_space/, which chooses the articles an LLM judges.
"""

from .base import BaseRetriever
from .factory import RETRIEVERS, create_retriever

__all__ = ["BaseRetriever", "RETRIEVERS", "create_retriever"]
