"""Leads of ReFoRM (dataset_creation/shared/leads.py). Only the 200 memory questions have annotations, a hindsight graph each: its
nodes are the events (questions.py leaves out those that are an outcome).

The articles of some graphs are no documents of the case (the release gives their title, URL and date only): they are looked for by
title among the articles.
"""

from dataset_creation.shared.leads import EVENT, Lead
from dataset_creation.schema import Case
from utils.normalize import day


def leads(case: Case) -> list[Lead]:
    inter = case.intermediate or {}
    own, titles = set(case.doc_ids()), {a["id"]: a["title"] for a in inter.get("articles") or [] if a.get("title")}

    def rests(ids) -> dict:
        return {"doc_ids": tuple(f"reform/{i}" for i in ids if f"reform/{i}" in own),
                "titles": tuple(titles[i] for i in ids if i in titles)}
    out = []
    for n in (inter.get("graph") or {}).get("nodes") or []:
        text, detail, on = n.get("title") or n.get("label") or "", n.get("description") or "", rests(n.get("article_ids") or [])
        out.append(Lead(n["id"], EVENT, text, day(n.get("occurred_date")), detail, **on))
    return out
