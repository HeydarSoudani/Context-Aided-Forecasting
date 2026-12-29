"""What is fetched from outside the releases, and how it is read back. It knows no stage and no dataset.

    forecast_news.py   HF shash42/forecast-news: the days the cases need, downloaded into data_raw/corpora/ by stage articles (and by stage
                       reference for its judge)
    lookup.py          when two documents are the same (URL, else text); documents looked up by URL in that
                       download (no network)
    language.py        fastText language identification
    expectations/      what people expected: market prices and official forecasts (data_raw/expectations/)
    recovery/          the text of web pages a release names by URL only
"""
