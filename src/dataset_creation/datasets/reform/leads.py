"""Leads of ReFoRM (dataset_creation/shared/leads.py). Only the 200 memory questions have annotations: a hindsight graph each, and
about half a written explanation that cites its articles.

  event         the nodes of the graph that are no outcome
  expectation   a sentence of the explanation, or a node, with an expectation word (``text.CUES``: consensus, forecast,
                guidance, ...) and the articles it rests on

The articles of the graphs with an explanation are no documents of the case (the release gives their title, URL and date
only): they are looked for by title among the articles stage articles selected.
"""

import re

from dataset_creation.shared.text import cue_count
from dataset_creation.shared.leads import EVENT, EXPECTATION, Lead
from dataset_creation.schema import Case
from utils.normalize import day

CITED = re.compile(r"\bart_\w+")


def leads(case: Case) -> list[Lead]:
    inter = case.intermediate or {}
    own, titles = set(case.doc_ids()), {a["id"]: a["title"] for a in inter.get("articles") or [] if a.get("title")}

    def rests(ids) -> dict:
        return {"doc_ids": tuple(f"reform/{i}" for i in ids if f"reform/{i}" in own),
                "titles": tuple(titles[i] for i in ids if i in titles)}
    out = []
    for n in (inter.get("graph") or {}).get("nodes") or []:
        if n.get("is_outcome") or n.get("is_actual_outcome"):
            continue
        text, detail, on = n.get("title") or n.get("label") or "", n.get("description") or "", rests(n.get("article_ids") or [])
        out.append(Lead(n["id"], EVENT, text, day(n.get("occurred_date")), detail, **on))
        if cue_count(f"{text}\n{detail}") and any(on.values()):
            out.append(Lead(f"{n['id']}/expectation", EXPECTATION, text, day(n.get("occurred_date")), **on))
    for i, line in enumerate(re.split(r"\n+|(?<=[.!?])\s+(?=[A-Z*-])", inter.get("explanation") or "")):
        on = rests(dict.fromkeys(CITED.findall(line)))
        if cue_count(line) and any(on.values()):
            out.append(Lead(f"explanation/{i}", EXPECTATION, line.strip(" -*"), **on))
    return out
