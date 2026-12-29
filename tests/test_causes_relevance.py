"""Offline tests of the stages causes and relevance: no LLM, no network, no data.

    python -m unittest discover tests
"""

import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dataset_creation.shared.pool.documents import Document, Pool, without_copies  # noqa: E402
from dataset_creation.pipeline.prompts import quoted  # noqa: E402
from dataset_creation.schema import Case, Cause, Development, Doc, DocRef, Evidence, Reference  # noqa: E402
from dataset_creation.stages.causes import cause_extraction, cause_selection, contract, development_proposal  # noqa: E402
from dataset_creation.stages.causes.contract import Miss  # noqa: E402
from dataset_creation.stages.causes.dates import after_t0  # noqa: E402
from dataset_creation.stages.causes.work import Statement  # noqa: E402
from dataset_creation.stages.causes.work import Work as CausesWork  # noqa: E402
from dataset_creation.stages.relevance import judge, prepare, report  # noqa: E402
from dataset_creation.stages.relevance.work import Work  # noqa: E402

T0 = "2024-09-02"


def case(causes=()):
    return Case("d/s/1", "d", "s", "Will the bridge open?", "No", t0=T0, causes=list(causes),
                reference=Reference("Yes", "statement", "d/1", "q", T0))


class Quotes(unittest.TestCase):
    text = "The ramp of the bridge, built in spring, was closed on Monday. " + "x " * 400 + "Shops complained."

    def test_exact_and_left_out(self):
        self.assertTrue(quoted("the ramp of the bridge", self.text))
        self.assertTrue(quoted("The ramp of the bridge ... was closed on Monday", self.text))
        self.assertTrue(quoted("The ramp of the bridge… was closed", self.text))

    def test_refused(self):
        self.assertFalse(quoted("was closed on Monday ... The ramp of the bridge", self.text))   # order
        self.assertFalse(quoted("The ramp of the bridge ... Shops complained", self.text))       # too far apart
        self.assertFalse(quoted("The ramp ... was opened", self.text))
        self.assertFalse(quoted("...", self.text))
        self.assertFalse(quoted(None, self.text))


class Dates(unittest.TestCase):
    def test_after(self):
        self.assertEqual(after_t0("Cracks were found on November 4, 2024.", T0), "2024-11-04")
        self.assertEqual(after_t0("Cracks were found on 3 September.", T0), "2024-09-03")
        self.assertEqual(after_t0("Cracks were found in October 2024.", T0), "2024-10-01")

        self.assertEqual(after_t0("Workers returned by Wednesday, September 4, 2024.", T0), "2024-09-04")
        self.assertEqual(after_t0("It closed due to frost on December 3, 2024.", T0), "2024-12-03")
        self.assertEqual(after_t0("The Fed announced a rate cut on December 10, 2024.", T0), "2024-12-10")
        self.assertEqual(after_t0("Normal schedules resumed on September 3 and 4, 2024.", T0), "2024-09-03")

    def test_not_after(self):
        for text in ("It closed on September 2, 2024.", "It closed in September 2024.", "Prices may 5 times rise.",
                     "The opening was scheduled for December 24, 2024.", "February 31, 2025 is no day.",
                     "The bridge was due to open on December 3, 2024.", "The report is due on December 3, 2024.",
                     "Legislation had long established September 7 as a holiday.", "The calendar designated the days from September 4 to September 6, 2024, as a holiday.", "The government had declared December 27, 2024, a public holiday.",
                     "The union announced a strike for December 10, 2024.", "The union announced a strike for 10 December 2024.",
                     "It was closed prior to September 5, 2024."):
            self.assertEqual(after_t0(text, T0), "", text)


def document(i, day, title="Welders", text="The builders lacked welders since June.", source="corpus", score=0.0):
    return Document(i, day, source, "", title, lambda: text, score)


class Documents(unittest.TestCase):
    def test_copies(self):
        wire = "ministers agreed late tonight about funding hospitals across northern regions"
        found = without_copies([
            document("b", "2024-08-02", "Weekly column", wire + " (Reuters)", score=9.0), document("a", "2024-08-01", "Weekly column", wire, score=1.0),
            document("c", "2024-08-03", "Weekly column", "gardeners should water tomatoes every morning during hotter summers"),
            document("d", "2024-08-04", "", wire)])
        self.assertEqual([(d.doc_id, [c.doc_id for c in d.copies]) for d in found], [("a", ["b"]), ("c", []), ("d", [])])
        self.assertEqual(found[0].best_score, 9.0)

    def test_the_days_and_the_outcome(self):
        c = case()
        c.docs = [DocRef(i, "outcome" if i == "outcome" else "unlabelled") for i in ("first", "last", "late", "early", "undated", "empty", "outcome")]
        docs = {i: Doc(i, text, i, published=day) for i, text, day in (
            ("first", "text", "2024-06-04"), ("last", "text", "2024-08-31"), ("late", "text", "2024-09-01"), ("early", "text", "2024-06-03"),
            ("undated", "text", None), ("empty", " ", "2024-08-01"), ("outcome", "text", "2024-08-01"))}
        pool = Pool([c], docs, {})
        ids = lambda **more: [d.doc_id for d in pool.own(c, "2024-06-04", "2024-08-31", **more)]   # noqa: E731
        self.assertEqual(ids(), ["first", "last"])
        self.assertEqual(ids(outcome=True), ["first", "last", "outcome"])
        c.question_start = T0
        docs["undated"].available_by_design = True
        self.assertEqual(ids(), ["first", "last", "undated"])


class Extract(unittest.TestCase):
    def settled(self, *causes, limit=2):
        p = contract.Passage("d", T0, "own", "", "title", "one two three")
        p.answer = cause_extraction.Answer(grade=3, causes=[{"quote": q, "cause": q} for q in causes])
        w = CausesWork(case(), Miss("q", "No", "Yes"), "2024-12-31", [p])
        cause_extraction.settle(w, limit)
        return p, [s.text for s in w.found]

    def test_limit_and_bad_quotes(self):
        p, found = self.settled("four", "one", "two", "three")
        self.assertEqual((found, p.used, p.bad_quotes, p.over_limit), (["one", "two"], "cause", 1, 1))
        p, found = self.settled("four")
        self.assertEqual((found, p.used, p.bad_quotes), ([], "cause_quote_missing", 1))


class PromptExamples(unittest.TestCase):
    def test_answers_fit_the_schemas(self):
        for step in (cause_extraction, cause_selection, development_proposal):
            answers = re.findall(r"Output:\n(\{.*?\n\})", step.PROMPT.system.split("== Examples ==")[1], re.S)
            self.assertGreater(len(answers), 1)
            for a in answers:
                step.Answer.model_validate_json(a)

    def test_the_examples_of_the_relevance_judge(self):
        examples = judge.PROMPT.system.split("### Example")[1:]
        self.assertEqual(len(examples), 2)
        for example, grade in zip(examples, (3, 2)):
            shown, answer = example.split("Output:\n")
            answer = judge.Answer.model_validate_json(answer)
            self.assertEqual((answer.grade, quoted(answer.quote, shown.split("Passage: ")[1])), (grade, grade == 3))

    def test_extraction_and_selection_define_a_cause_alike(self):
        one, two = (s.PROMPT.system.split("== Definition ==")[1].split("\n\n")[0] for s in (cause_extraction, cause_selection))
        self.assertEqual(one, two)

    def test_selection_uses_every_cause_once(self):
        for example in cause_selection.PROMPT.system.split("### Example")[1:]:
            shown, answer = example.split("Output:\n")
            ids = [i for g in cause_selection.Answer.model_validate_json(answer).groups for i in g.ids]
            self.assertEqual(sorted(ids), re.findall(r"^(C\d+):", shown, re.M))


class SelectAndDevelop(unittest.TestCase):
    def settle(self, developments=(), **group):
        w = CausesWork(case(), Miss("q", "No", "Yes"), "2024-12-31")
        w.found = [Statement("The ramp cracked in frost.", Evidence("x", "q1")), Statement("The ramp cracked on November 4, 2024.", Evidence("y", "q2"))]
        g = {"ids": ["C1"], "explains_deviation": "yes", **group}
        cfg = {"max_causes": 1, "max_developments": 2}
        cause_selection.settle(w, cause_selection.Answer(groups=[g]), cfg)
        self.assertIn(w.case.causes[0].text, development_proposal.messages(w, cfg)[1]["content"])
        development_proposal.settle(w, development_proposal.Answer(causes=[{"id": "c1", "developments": list(developments)}, {"id": "C9"}]), cfg)
        return w

    def test_ids_and_limits(self):
        w = self.settle(ids=["c1", "C9", "C1"], developments=[{"development": "A"}, {"development": "a."}, {"development": "B"}, {"development": "C"}])
        self.assertEqual([d.text for d in w.case.causes[0].developments], ["A", "B"])
        self.assertEqual(w.found[1].became, "over_limit")

    def test_a_statement_left_out_is_kept_last_without_a_label(self):
        w = CausesWork(case(), Miss("q", "No", "Yes"), "2024-12-31")
        w.found = [Statement(t, Evidence("x", t)) for t in ("Left out.", "Money came.", "Welders were missing.")]
        groups = [{"ids": ["C2"], "explains_deviation": "no"}, {"ids": ["C3"], "explains_deviation": "yes"}]
        cause_selection.settle(w, cause_selection.Answer(groups=groups), {"max_causes": 3})
        self.assertEqual([(c.text, c.explains_deviation) for c in w.case.causes],
                         [("Welders were missing.", "yes"), ("Money came.", "no"), ("Left out.", "")])
        self.assertEqual([s.became for s in w.found], ["K3", "K2", "K1"])

    def test_what_the_prompts_see(self):
        w = CausesWork(case([Cause("K1", "The ramp cracked.", [Evidence("x", "cracks", "2025-03-04")])]), Miss("q", "No", "EXPECTED"), "2024-12-31")
        w.found = [Statement("The ramp cracked.", Evidence("x", "cracks", "2025-03-04"))]
        select = cause_selection.messages(w)[1]["content"]
        develop = development_proposal.messages(w, {"max_developments": 2})
        self.assertIn("EXPECTED", select)
        self.assertNotIn("EXPECTED", develop[1]["content"])
        self.assertNotIn("{max_", develop[0]["content"])
        for text in (select, develop[1]["content"]):
            self.assertNotIn(T0, text)
            self.assertNotIn("2025-03-04", text)

    def test_a_cause_that_does_not_explain_is_kept_last(self):
        w = CausesWork(case(), Miss("q", "No", "Yes"), "2024-12-31")
        w.found = [Statement("More money came.", Evidence("x", "q1")), Statement("Welders were missing.", Evidence("y", "q2"))]
        groups = [{"ids": ["C1"], "explains_deviation": "no"}, {"ids": ["C2"], "explains_deviation": "yes"}]
        cause_selection.settle(w, cause_selection.Answer(groups=groups), {"max_causes": 2})
        self.assertEqual([(c.text, c.explains_deviation) for c in w.case.causes], [("Welders were missing.", "yes"), ("More money came.", "no")])

    def test_a_development_that_repeats_the_cause(self):
        w = self.settle(developments=[{"development": "In frost the ramp cracked."}, {"development": "The ramp was built in winter."}])
        self.assertEqual([d.text for d in w.case.causes[0].developments], ["The ramp was built in winter."])

    def test_an_early_sign_with_the_words_of_the_cause_stays(self):
        w = CausesWork(case([Cause("K1", "The Fed raised interest rates.")]), Miss("q", "No", "Yes"), "2024-12-31")
        self.assertFalse(development_proposal.repeats("Fed officials had signalled that interest rates would be raised further.", w))

    def test_a_day_after_t0_is_no_target(self):
        w = self.settle(ids=["C2"], developments=[{"development": "It froze on December 1, 2024."}])
        self.assertEqual(w.case.causes[0].after_t0, "2024-11-04")
        self.assertEqual(w.case.targets(), [])


    def test_the_most_specific_first(self):
        w = self.settle(ids=["C2", "C1"], developments=[
            {"development": "It froze in October 2024."}, {"development": "It rained."}])
        self.assertEqual(w.case.causes[0].text, w.found[1].text)
        self.assertEqual([t.text for t in w.case.targets()], ["It rained."])


class Relevance(unittest.TestCase):
    cfg = {"max_doc_chars": 500}

    def test_the_judge_sees_no_date_and_no_answer(self):
        c = case([Cause("K1", "The builders lacked welders.")])
        p = prepare.pairs(c, [document("g", "2024-08-01", text="Few welders.")], self.cfg)[0]
        text = judge.messages(c.question, p)[1]["content"]
        for shown in (c.question, "The builders lacked welders.", "Few welders."):
            self.assertIn(shown, text)
        for hidden in (T0, "2024-08-01", "K1", "Outcome"):
            self.assertNotIn(hidden, text)

    def test_gold_copies_reach_the_case(self):
        c = case([Cause("K1", "The builders lacked welders.",
                        developments=[Development("K1.D1", "Welders left.", "hypothesised")])])
        documents = without_copies([document("g2", "2024-08-02"), document("g", "2024-08-01", source="own")])
        w = Work(c, prepare.pairs(c, documents, self.cfg))
        self.assertEqual([(p.target.target_id, p.doc_id) for p in w.pairs], [("K1", "g"), ("K1.D1", "g")])
        grades = {"K1": judge.Answer(quote="lacked welders", grade=3), "K1.D1": judge.Answer(grade=1)}
        for p in w.pairs:
            p.answer = grades[p.target.target_id]
            p.used = judge.used(p)
        self.assertEqual((w.pre_t0, w.coverage, w.evidence(c.causes[0])["by"]), ("gold", "all", "cause"))
        report.apply(c, report.row(w))
        self.assertEqual((c.gold_doc_ids, c.gold_copies), (["g"], {"g": ["g2"]}))
        self.assertEqual(c.causes[0].developments, [])   # hypothesised, without a gold document


class Launcher(unittest.TestCase):
    def test_needs_backend(self):
        script = (ROOT / "scripts/experiments/run_build_dataset.sh").read_text().split("if [[ \"$LLM_STAGE\" == 1 && \"$BACKEND\" == vllm")[0]
        script = script.replace('cd "$(dirname "$SCRIPT")/../.." || exit 1', "true")
        for stage, refused in {"all": 1, ":": 1, "causes": 1, "reference:human": 1, "articles:relevance": 1, "relevance:": 1,
                               "questions": 0, "reference": 0, "questions:reference": 0, "human": 0, "corpus": 0, "relevance:corpus": 1}.items():
            code = subprocess.run(["bash", "-c", script], env={"STAGE": stage, "PATH": "/usr/bin:/bin"}, cwd=ROOT, capture_output=True).returncode
            self.assertEqual(code, refused, stage)


if __name__ == "__main__":
    unittest.main()
