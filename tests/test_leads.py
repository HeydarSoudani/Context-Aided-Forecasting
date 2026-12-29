"""Offline tests of the leads (the datasets' own annotations). No LLM, no network, no data.

    python -m unittest discover tests
"""

import json
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dataset_creation.shared import leads  # noqa: E402
from dataset_creation.shared.pool.documents import Document  # noqa: E402
from dataset_creation.shared.leads import CAUSE, EVENT, EXPECTATION, Lead  # noqa: E402
from dataset_creation.schema import Case, Cause, Development, DocRef, Evidence, Reference  # noqa: E402
from dataset_creation.stages.causes import cause_selection, development_proposal, event_link  # noqa: E402
from dataset_creation.stages.causes.contract import Miss  # noqa: E402
from dataset_creation.stages.causes.work import Statement  # noqa: E402
from dataset_creation.stages.causes.work import Work as CausesWork  # noqa: E402
from dataset_creation.stages.reference import candidates  # noqa: E402
from dataset_creation.stages.relevance import judge, prepare, report  # noqa: E402
from dataset_creation.stages.relevance.work import Work  # noqa: E402

T0 = "2024-09-02"


def case(dataset="worldreasoner", causes=(), **intermediate):
    return Case(f"{dataset}/s/1", dataset, "s", "Will the bridge open?", "No", t0=T0, causes=list(causes),
                reference=Reference("Yes", "statement", "d/1", "q", T0), intermediate=intermediate)


def happened(i, day, title="Welders leave the bridge", key=False):
    return {"id": i, "title": title, "description": "", "occurred": day, "is_key_event": key, "doc_ids": [f"worldreasoner/{i}"]}


def work(events=(), causes=("Cracks were found in the ramp.", "The builders lacked welders.")):
    c = case(causes=[Cause(f"K{i}", t, [Evidence("d/2", "q")]) for i, t in enumerate(causes, 1)])
    return CausesWork(c, Miss("Will it open?", "No", "Yes"), "2024-12-31", events=[Lead(f"e{i}", EVENT, t, T0) for i, t in enumerate(events, 1)])


def answer(*causes):
    return event_link.Answer(events=[{"id": f"E{i}", "reason": "r", "cause": c} for i, c in enumerate(causes, 1)])


class Loaders(unittest.TestCase):
    def test_events_only_from_the_window(self):
        c = case(events=[happened("late", "2024-09-03"), happened("t0", T0), happened("first", "2024-08-23"), happened("early", "2024-08-22"),
                         happened("undated", None)])
        self.assertEqual([x.lead_id for x in leads.events_before(c, 10)], ["first", "t0"])

    def test_a_dataset_without_annotations(self):
        for kind in leads.KINDS:
            self.assertEqual(leads.leads_of(case("openforesight"), kind), [])
        with self.assertRaises(ValueError):
            leads.leads_of(case(), "document")

    def test_drcik(self):
        c = case("drcik", gt_evidence=[{"id": "E1", "evidence": "It is a holiday."}])
        self.assertEqual([x.doc_ids for x in leads.leads_of(c, CAUSE)], [("drcik/s/1/gt_evidence",)])
        self.assertEqual(leads.leads_of(case("drcik"), CAUSE), [])

    def test_reform(self):
        nodes = [{"id": "n1", "title": "Traders fear a slump", "occurred_date": "2024-08-01T00:00:00Z", "article_ids": ["ev_1"]},
                 {"id": "n2", "label": "Consensus was 2 percent", "occurred_date": "2024-08-02", "article_ids": ["art_a_1"]},
                 {"id": "n3", "title": "Outcome", "occurred_date": "2024-08-03", "is_outcome": True, "article_ids": []}]
        c = case("reform", graph={"nodes": nodes}, articles=[{"id": "art_a_1", "title": "Analysts see growth of two percent - CNBC"}],
                 explanation="Growth was strong.\n- 2024: analysts had expected 2 percent [art_a_1].\nIt beat the forecast.")
        c.docs = [DocRef("reform/ev_1")]
        self.assertEqual([(x.lead_id, x.date, x.doc_ids) for x in leads.leads_of(c, EVENT)],
                         [("n1", "2024-08-01", ("reform/ev_1",)), ("n2", "2024-08-02", ())])
        said = leads.leads_of(c, EXPECTATION)   # with an expectation word and an article: not the last sentence
        self.assertEqual([x.lead_id for x in said], ["n2/expectation", "explanation/1"])
        self.assertTrue(said[0].rests_on("forecast_news/1", "Analysts see growth of two percent"))
        self.assertFalse(said[0].rests_on("forecast_news/2", "Growth"))


class Link(unittest.TestCase):
    def test_the_prompt(self):
        w = work(["Welders strike"])
        w.events = [Lead("e1", EVENT, "Welders strike", "2024-08-01", "They want more pay.")]
        said = "\n".join(m["content"] for m in event_link.messages(w))
        self.assertIn("E1: Welders strike\n    They want more pay.", said)
        self.assertNotIn("2024-08-01", said)
        self.assertNotIn("$", said)
        for example in re.findall(r"^Output:\n(\{.*?^\})", event_link.PROMPT.system, re.S | re.M):
            event_link.Answer.model_validate(json.loads(example))

    def test_linked_beside_the_proposals_without_a_limit(self):
        w = work(["Shipyard hires welders", "Mayor opens a park", "Inspectors warn of frost", "Defects in welds are reported"])
        w.case.causes[1].developments = [Development("K2.D1", "Wages had been low.", "hypothesised"), Development("K2.D2", "Pay fell.", "hypothesised")]
        event_link.settle(w, answer("C2", "none", "C9", "c2"))
        self.assertEqual([(d.development_id, d.origin, d.lead) for d in w.case.causes[1].developments[2:]],
                         [("K2.D3", "annotated", "e1"), ("K2.D4", "annotated", "e4")])
        self.assertEqual(w.linked, {"e1": "K2.D3", "e2": "none", "e3": "bad_id", "e4": "K2.D4"})

    def test_what_is_there_already(self):
        w = work(["Shipyard hired many welders", "The builders lacked welders", "Shipyard hired many welders."])
        w.case.causes[0].developments = [Development("K1.D1", "A shipyard hired many welders.", "hypothesised")]
        event_link.settle(w, answer("C2", "C1", "C2"))
        d = w.case.causes[0].developments[0]
        self.assertEqual((d.origin, d.lead, w.case.causes[1].developments), ("both", "e1", []))
        self.assertEqual(w.linked, {"e1": "K1.D1", "e2": "repeats_a_cause", "e3": "repeats_an_event"})

    def test_an_event_without_an_answer(self):
        w = work(["Shipyard hires welders", "Mayor opens a park"])
        event_link.settle(w, answer("C1"))
        self.assertEqual(w.linked["e2"], "no_answer")

    def test_it_defines_a_development_as_step_develop_does(self):
        first = "an event or condition that came before the cause and either led to it, directly or indirectly, or was an early sign that it was coming."
        for step in (event_link, development_proposal):
            self.assertIn(first, step.PROMPT.system)


class AnnotatedCauses(unittest.TestCase):
    def settled(self, annotated):
        w = work(causes=())
        w.found = [Statement(f"Cause {x}.", Evidence(x, "q")) for x in "abcd"]
        w.annotated = annotated
        groups = [{"ids": [f"C{i}"], "explains_deviation": e} for i, e in ((1, "yes"), (2, "yes"), (3, "yes"), (4, "no"))]
        cause_selection.settle(w, cause_selection.Answer(groups=groups), {"max_causes": 2})
        return [(c.text[-2], c.annotated) for c in w.case.causes], w.moved_out

    def test_order(self):
        self.assertEqual(self.settled(set()), ([("a", False), ("b", False)], 0))
        self.assertEqual(self.settled({"c", "d"}), ([("c", True), ("a", False)], 1))   # the "no" stays behind every "yes"
        self.assertEqual(self.settled({"a"}), ([("a", True), ("b", False)], 0))


class Reference_(unittest.TestCase):
    def test_read_first(self):
        docs = [Document(i, "2024-08-01", "corpus", "", i, lambda: "", s) for i, s in (("a", 3.0), ("b", 2.0), ("c", 1.0))]
        cfg = {"max_corpus_docs": 2, "recent_share": 0.5, "recent_days": 60, "max_per_month": 4}
        self.assertEqual([d.doc_id for d in candidates.pick_corpus(docs, T0, cfg)], ["a", "b"])
        self.assertEqual([d.doc_id for d in candidates.pick_corpus(docs, T0, cfg, first=lambda d: d.doc_id == "c")], ["c", "a"])


class Relevance(unittest.TestCase):
    def test_the_judge_is_not_told_and_the_report_compares(self):
        developments = [Development("K1.D1", "Welders left.", "annotated", lead="e1"), Development("K1.D2", "Pay fell.", "hypothesised")]
        c = case(causes=[Cause("K1", "The builders lacked welders.", developments=developments)], events=[happened("e1", T0)])
        found = [Document(i, "2024-08-01", "own", role, "t", lambda: "Welders left.") for i, role in (("worldreasoner/e1", "supporting"), ("x", "distractor"))]
        w = Work(c, prepare.pairs(c, found, {"max_doc_chars": 100}))
        said = {p.target.target_id: judge.messages(c.question, p) for p in w.pairs}
        self.assertNotRegex(json.dumps(said), "annotated|hypothesised|e1")
        for p in w.pairs:
            hit = p.target.target_id == "K1.D1"
            p.answer, p.used = judge.Answer(grade=3 if hit else 1, quote="Welders left"), "gold" if hit else ""
        out = report.against_annotations([w])
        self.assertEqual(out["event_articles"], {"3": 1})
        self.assertEqual(out["roles"]["supporting"], {"documents": 1, "gold": 1, "best_grade": {"3": 1}})
        self.assertEqual(out["gold_distractors"], [f"{c.case_id} x"])
        self.assertEqual(w.evidence(c.causes[0]), {"pre_t0": "gold", "by": "annotated"})


if __name__ == "__main__":
    unittest.main()
