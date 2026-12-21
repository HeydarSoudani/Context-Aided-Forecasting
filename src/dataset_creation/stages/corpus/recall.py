"""Stage corpus, step 3 (with coverage): how much of a case's own material the topic selection finds.

A case's own documents other than the outcome were collected for its question by the dataset's
authors (WorldReasoner's key events and article pool, ReFoRM's evidence and search results). When
forecast-news holds a copy of one, the topic selection could have chosen it for the case; the share
it did choose says whether selecting by the question's words reaches the material a case needs.
It is counted only over the copies the selection could reach: English (P >= ``english_min_prob``),
at least ``min_words`` words, and dated in the case's window [T1 - window_before_days, T1].

``lookup``: the forecast-news copies of a dataset's documents, found by URL (``recovery/lookup.py``)
on the downloaded days [date - own_lookup_days, date + own_lookup_days] around each document's date.
Cached in data_build/1_corpus/own_in_forecast_news/<dataset>.json until the documents, the downloaded
days, the options or the date rule (``schema.DATE_RULE``) change. It looks up the documents of every case of the dataset, also in a
--limit run, so that both share the cache.

``recall``: per role of the case's documents, ``pre_t1`` (dated in its window), ``in_forecast_news``
(of those, with a copy the selection could reach) and ``found`` (of those, selected for the case).
"""

import hashlib
import json
from collections import defaultdict
from datetime import date, timedelta

from dataset_creation.corpora import forecast_news
from dataset_creation.pipeline import console
from dataset_creation.recovery import lookup as url_lookup
from dataset_creation.schema import DATE_RULE, Case, Doc
from utils.io import read_json, write_json
from utils.paths import MERGED_CORPUS

CACHE_DIR = MERGED_CORPUS / "own_in_forecast_news"
SKIP_ROLES = ("outcome",)   # reports the answer: not material to select before it


def _wanted_docs(cases: list[Case], docs: dict[str, Doc]) -> list[Doc]:
    ids = {r.doc_id for c in cases for r in c.docs if r.role not in SKIP_ROLES}
    return [docs[i] for i in sorted(ids) if i in docs and docs[i].available and docs[i].url]


def lookup(dataset: str, cases: list[Case], docs: dict[str, Doc], opts: dict) -> dict[str, list]:
    """doc_id -> its forecast-news copies [[fn_id, date, words, P(English)], ...] (only documents with one)."""
    wanted_docs = _wanted_docs(cases, docs)
    local = forecast_news.local_days()
    h = hashlib.sha1(json.dumps([len(local), local[:1], local[-1:], opts["own_lookup_days"], DATE_RULE]).encode())
    for d in wanted_docs:
        h.update(f"{d.doc_id}\t{d.url}\t{d.available}\n".encode())
    signature = h.hexdigest()
    cache = CACHE_DIR / f"{dataset}.json"
    if cache.is_file() and (old := read_json(cache)).get("signature") == signature:
        return old["copies"]

    have, n = set(local), opts["own_lookup_days"]
    wanted: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for d in wanted_docs:
        keys, day0 = url_lookup.keys_of(d.url), date.fromisoformat(d.available)
        for k in range(-n, n + 1):
            day = (day0 + timedelta(k)).isoformat()
            if day in have:
                for key in keys:
                    wanted[day][key].append(d.doc_id)
    console.detail(f"{dataset}: forecast-news lookup of {len(wanted_docs):,} documents, {len(wanted):,} days")
    found: dict[str, dict[str, tuple]] = defaultdict(dict)   # doc_id -> fn_id -> (date, words, text)

    def on_match(doc_id: str, row: dict, day: str) -> None:
        fd = forecast_news.doc_of(row, day)
        found[doc_id][fd.doc_id] = (fd.available or day, len(fd.text.split()), f"{fd.title} {fd.text}")

    url_lookup.scan(wanted, on_match, f"{dataset}: forecast-news lookup",
                    lambda: f"{len(found):,} documents with a copy", columns=forecast_news.COLUMNS)
    copies: dict[str, list] = {}
    if found:
        from dataset_creation.corpora import language

        flat = [(doc_id, fn_id, v) for doc_id, by_fn in found.items() for fn_id, v in by_fn.items()]
        probs = language.english_prob([v[2] for _, _, v in flat])
        for (doc_id, fn_id, (day, words, _)), p in zip(flat, probs):
            copies.setdefault(doc_id, []).append([fn_id, day, words, round(p, 3)])
    write_json(cache, {"signature": signature, "documents_looked_up": len(wanted_docs), "copies": copies})
    return copies


def recall(case: Case, docs: dict[str, Doc], copies: dict[str, list], chosen: set[str], start: str, opts: dict) -> dict:
    """{role: {pre_t1, in_forecast_news, found}} of the case's own documents (outcome left out)."""
    out: dict[str, dict[str, int]] = {}
    for ref in case.docs:
        doc = docs.get(ref.doc_id)
        if ref.role in SKIP_ROLES or doc is None or not doc.available or not start <= doc.available <= case.t1:
            continue
        r = out.setdefault(ref.role, {"pre_t1": 0, "in_forecast_news": 0, "found": 0})
        r["pre_t1"] += 1
        reachable = [fn_id for fn_id, day, words, p in copies.get(ref.doc_id, ())
                     if start <= day <= case.t1 and words >= opts["min_words"] and p >= opts["english_min_prob"]]
        if reachable:
            r["in_forecast_news"] += 1
            r["found"] += ref.doc_id in chosen or any(i in chosen for i in reachable)
    return out


def totals(per_case: list[dict]) -> dict:
    """The funnel's summary: per role, the sums and found / in_forecast_news."""
    out: dict[str, dict] = {}
    for rec in per_case:
        for role, r in rec.items():
            t = out.setdefault(role, {"pre_t1": 0, "in_forecast_news": 0, "found": 0, "cases": 0})
            for k in ("pre_t1", "in_forecast_news", "found"):
                t[k] += r[k]
            t["cases"] += r["in_forecast_news"] > 0
    for t in out.values():
        t["recall"] = round(t["found"] / t["in_forecast_news"], 3) if t["in_forecast_news"] else None
    return out
