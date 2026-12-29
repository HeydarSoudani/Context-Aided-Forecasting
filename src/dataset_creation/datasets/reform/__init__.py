"""ReFoRM (finance forecasting with causal graphs; ICAIF 2026), release data files in data_raw/reform/data/.

300 questions about a financial quantity over a target period, in two splits:
  - test (100):   two evidence sets per question, ``evidence/e0`` (small) and ``evidence/e1``
                  (larger), each a SQLite file of dated search snippets collected before the
                  forecast cutoff. No relevance label: role "unlabelled", note e0 / e1 / e0+e1.
  - memory (200): a hindsight causal graph per question (``dags/<id>/graph.json``), and for
                  95 of them the evidence it cites (``evidence.json``: title, URL, date and a
                  short summary, no article text) with its audit.

In stage questions:
  download   nothing: the release is placed by hand (no public download known);
  load       the questions, their snippets or graph, and the documents named by URL;
  complete   nothing.
In stage articles, for the cases with a T0:
  texts      the text of the documents named by URL only (``texts.py``): the SEC filings
             that resolve questions (``filings.py``) and the memory split's evidence; a fetched
             page is judged by ``external/recovery/extract.py``. FRED series pages stay without text and
             the test split's snippets stay as they are.

What the release gives us (checked 2026-12-17):
  - answers are a range label against pre-registered boundaries (190) or yes/no (110);
  - the question date (``estimated_start_time``) and the resolution date are both given;
  - no consensus value: ``consensus_snapshot`` is empty for all 300, so y_hat must come
    from the reference stage;
  - the resolution document (an SEC filing or a data series page) is named with its URL but
    has no text: role "outcome".
"""

from utils.paths import RAW_ROOT

INFO = {"name": "ReFoRM", "license": "see data_raw/reform/LICENSE"}
RAW = RAW_ROOT / "reform" / "data"
OUT = RAW_ROOT / "reform" / "recovered"   # what ``texts`` recovered: articles.jsonl, log.jsonl
