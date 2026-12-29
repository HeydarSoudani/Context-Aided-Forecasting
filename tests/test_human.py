"""Offline tests of stage human: the sample, the answers, the page's server, the statistics, the report. No LLM.

    python -m unittest discover tests
"""

import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dataset_creation.pipeline import context, paths, runner  # noqa: E402
from dataset_creation.stages import human  # noqa: E402
from dataset_creation.stages.human import agreement, answers, report, sample, ui  # noqa: E402
from utils.io import iter_jsonl, write_json, write_jsonl  # noqa: E402

CONFIG = ROOT / "experiments/configs/build_dataset.yaml"


class Statistics(unittest.TestCase):
    def test_kappa_is_that_of_the_thesis(self):   # table F.1: 0.80 on the grades, 0.86 on gold
        table = [[32, 4, 0], [3, 25, 3], [0, 3, 30]]
        pairs = [(i, j) for i, row in enumerate(table) for j, n in enumerate(row) for _ in range(n)]
        self.assertAlmostEqual(agreement.kappa(pairs, (0, 1, 2)), .80, 2)
        self.assertAlmostEqual(agreement.kappa([(a == 2, b == 2) for a, b in pairs], (True, False)), .86, 2)
        self.assertGreater(agreement.kappa(pairs, (0, 1, 2), "quadratic"), .85)
        self.assertIsNone(agreement.kappa([(1, 1)], (0, 1)))

    def test_alpha(self):   # Krippendorff (2011), example C: four raters, answers missing. 0.743 nominal, 0.815 ordinal
        raters = [[1, 2, 3, 3, 2, 1, 4, 1, 2, None, None, None], [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, None, 3],
                  [None, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, None], [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, None]]
        units = [[r[i] for r in raters if r[i] is not None] for i in range(12)]
        self.assertAlmostEqual(agreement.alpha(units, (1, 2, 3, 4, 5)), .743, 3)
        self.assertAlmostEqual(agreement.alpha(units, (1, 2, 3, 4, 5), ordinal=True), .815, 3)

    def test_ac1_is_not_misled_by_one_common_answer(self):
        units = [["y", "y"]] * 18 + [["y", "n"], ["n", "y"]]
        self.assertLess(agreement.kappa([tuple(u) for u in units], ("y", "n")), 0)
        self.assertGreater(agreement.ac1(units, ("y", "n")), .85)

    def test_interval(self):
        groups = [[1, 1], [0], [1], [1, 0]]
        low, high = agreement.interval(groups, lambda xs: sum(xs) / len(xs))
        self.assertTrue(0 <= low < 4 / 6 < high <= 1)
        self.assertIsNone(agreement.interval(groups[:1], len))
        parts = [["x"], ["x"], ["y"], ["y"]]   # each draw has both parts
        self.assertEqual(agreement.interval(parts, lambda xs: len(set(xs)), part=lambda g: g[0]), (2, 2))
        self.assertIsNone(agreement.interval(parts[:3], len, part=lambda g: g[0]))
        self.assertEqual([round(x, 2) for x in agreement.wilson(10, 10)], [.72, 1])


class Sampling(unittest.TestCase):
    def test_a_larger_number_adds_to_a_smaller(self):
        found = {"gold": ["a"], "1": [f"b{i}" for i in range(9)], "0": [f"c{i}" for i in range(50)]}
        small, large = sample.draw(found, Counter(), 7, 0), sample.draw(found, Counter(), 20, 0)
        self.assertEqual(large[:7], small)
        self.assertEqual(Counter(s for s, _ in small), {"gold": 1, "1": 3, "0": 3})
        rest = {s: [k for k in keys if (s, k) not in small] for s, keys in found.items()}
        self.assertEqual(small + sample.draw(rest, Counter(s for s, _ in small), 20, 0), large)
        self.assertEqual(len(sample.draw(found, Counter(), None, 0)), 60)

    def test_a_quote_in_its_text(self):
        text = "First. The “southern\n ramp” of the bridge — old as it is — was closed, they said. Last."
        shown = sample.around('the "southern ramp" of the bridge ... was closed', "T", text)
        self.assertEqual((shown["before"], shown["quote"][:3], shown["quote"][-6:], shown["after"]), ("First. ", "The", "closed", ", they said. Last."))
        self.assertEqual(sample.around("not there", "T", text)["quote"], "not there")


class Stage(unittest.TestCase):
    """A build of one dataset with two cases, the page's server, and the report."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        for target, name, value in ((paths, "BUILD_ROOT", root / "build"), (answers, "ANNOTATION_ROOT", root / "annotations"), (runner.funnel, "BUILD_ROOT", root / "build")):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.paths = paths.DatasetPaths("reform")
        docs = [{"doc_id": f"reform/d{i}", "title": f"Title {i}", "text": f"Text {i}. The ramp was cracked."} for i in range(8)]
        write_jsonl(self.paths.docs_file("questions"), docs)
        write_jsonl(self.paths.stage_file("reference"), [{"case_id": f"reform/{c}", "y_hat": {"doc_id": "reform/d0", "date": "2026-01-01", "quote": "The ramp"}} for c in "ab"])
        for c in "ab":
            causes = [{"cause_id": f"K{k}", "text": f"Cause {k}{c}.", "explains_deviation": "yes" if k == 1 else "no", "evidence": [{"doc_id": "reform/d1", "quote": "the ramp was cracked", "date": "2026-02-01"}],
                       "developments": [{"development_id": f"K{k}.D1", "text": f"Development {k}{c}."}]} for k in (1, 2)]
            write_json(self.paths.cases_dir("causes") / f"{c}.json", {
                "case": {"case_id": f"reform/{c}", "question": f"Question {c}?", "happened": "No", "expected": "Yes", "expected_from": "poll", "t0": "2026-01-01", "known": "2026-01-31"},
                "decision": {"task2_excluded": None}, "causes": causes,
                "passages": [{**d, "answer": {"grade": g, "reason": "SECRET"}, "used": "cause" if g == 3 else ""} for d, g in zip(docs, (3, 3, 1, 0))]})
            write_json(self.paths.cases_dir("relevance") / f"{c}.json", {
                "case": {"case_id": f"reform/{c}", "question": f"Question {c}?"},
                "targets": [{"target_id": "K1", "origin": "stated", "text": f"Cause 1{c}.", "documents": [
                    {"doc_id": d["doc_id"], "title": d["title"], "used": "gold" if i < 2 else None, "answer": {"grade": 3 if i < 2 else 0, "quote": "SECRET"},
                     **({"text": d["text"]} if i < 2 else {})} for i, d in enumerate(docs)]}]})

    def run_stage(self, **numbers):
        ctx = runner.context("reform", "human", CONFIG, overrides={"human": numbers})
        runner.finish(ctx, human.run(ctx))
        return list(iter_jsonl(self.paths.stage_file("human")))

    def test_the_sample(self):
        first = self.run_stage(pairs=4, articles=3)
        self.assertEqual(Counter(i["kind"] for i in first), {"pair": 4, "article": 3, "case": 2})
        self.assertNotIn("SECRET", json.dumps(first))
        self.assertFalse([k for i in first for k in i if k in ("grade", "used", "llm", "stratum")])
        self.assertTrue(all(i["text"].startswith("Text") for i in first if i["kind"] == "pair"))   # also of a 0, whose text the file lacks
        self.assertEqual(self.run_stage(), first)                                                  # no numbers: it stays
        more = self.run_stage(pairs=6)
        self.assertEqual([i for i in more if i["batch"] == 1], first)
        self.assertEqual(len(more), len(first) + 2)
        self.assertEqual(self.run_stage(pairs=1), more)                                            # a smaller number removes none
        for f in self.paths.cases_dir("relevance").glob("*"):                                      # an earlier stage started over
            f.unlink()
        self.assertEqual(self.run_stage(pairs=9), more)
        self.assertEqual(sample.read_json(sample.files(self.paths)["population"])["pair"], {"gold": 4, "0": 12})

    def test_an_article_twice_is_drawn_once_and_replaced(self):
        path = self.paths.cases_dir("causes") / "a.json"
        view = sample.read_json(path)
        view["passages"] = [{**view["passages"][0], "doc_id": f"reform/copy{i}"} for i in range(3)] + view["passages"]
        write_json(path, view)
        for wanted in (5, 8, 20):   # eight different ones, of which one four times
            n = sum(i["kind"] == "article" for i in self.run_stage(articles=wanted))
            self.assertEqual(n, min(wanted, 8))
        llm = list(iter_jsonl(sample.files(self.paths)["llm"]))
        self.assertEqual(sum(len(r.get("same", [])) for r in llm), 3)
        with mock.patch.object(sample, "article_item", side_effect=AssertionError), mock.patch.dict(sample.SOURCES, article=(sample.article_candidates, sample.article_item)):
            self.run_stage(articles=20)   # nothing is made again

    def test_a_case_an_earlier_stage_lost(self):
        write_jsonl(self.paths.stage_file("reference"), [r for r in iter_jsonl(self.paths.stage_file("reference")) if r["case_id"] == "reform/a"])
        self.assertEqual([i["case_id"] for i in self.run_stage(pairs=0, articles=0) if i["kind"] == "case"], ["reform/a"])
        (self.paths.cases_dir("causes") / "b.json").unlink()
        self.assertEqual({i["case_id"] for i in self.run_stage(pairs=99) if i["kind"] == "pair"}, {"reform/a"})

    def test_the_text_of_a_document_of_another_dataset(self):   # a selected article can stand for its copy there
        sources = sample.Sources(runner.context("reform", "human", CONFIG))
        entry = mock.Mock(title="Their title")
        with mock.patch.object(sample, "pool_index", lambda ids: {i: entry for i in ids if i == "drcik/d1"}), \
                mock.patch.object(sample, "Texts", lambda index: mock.Mock(return_value=" Their text. ")):
            self.assertEqual(sources.document("drcik/d1"), ("Their title", "Their text."))
            self.assertEqual(sources.document("reform/d1"), ("Title 1", "Text 1. The ramp was cracked."))
            self.assertEqual(sources.document("drcik/gone"), ("", ""))

    def test_no_case(self):
        for f in self.paths.cases_dir("causes").glob("*"):
            f.unlink()
        ctx = runner.context("reform", "human", CONFIG)
        with self.assertRaises(FileNotFoundError):
            human.run(ctx)
        write_jsonl(self.paths.stage_file("causes"), [])
        self.assertEqual(self.run_stage(), [])

    def test_a_new_sample_of_changed_files_is_named(self):
        with mock.patch.object(context.funnel, "outdated", lambda paths, stage: stage == "relevance"), mock.patch.object(context.console, "say") as say:
            self.run_stage()
            self.assertIn("stage relevance worked on files that have changed", " ".join(str(c.args) for c in say.call_args_list))
            say.reset_mock()
            self.run_stage()   # nothing drawn
            self.assertNotIn("WARNING", " ".join(str(c.args) for c in say.call_args_list))

    def test_drcik_is_apart(self):
        def unit(dataset):
            return {"item": {}, "case": dataset, "dataset": dataset, "q": "expected", "stratum": "case", "llm": None, "given": {"a": "yes"}, "blind": {"a": "yes"}, "cant_tell": 0, "answer": "yes"}
        self.run_stage()
        write_json(sample.files(paths.DatasetPaths("drcik"))["population"], {})
        write_jsonl(sample.files(paths.DatasetPaths("drcik"))["items"], [])
        answers.add("a", "x", "expected", "yes")
        for found, together in ((("reform", "drcik"), True), (("drcik",), False)):
            with mock.patch.object(report, "collect", lambda datasets, everyone: {"case.expected": [unit(d) for d in found if d in datasets]}):
                self.run_stage()
            text = (paths.stage_root("human") / "report.md").read_text()
            self.assertEqual("## All datasets except Dr-CiK" in text, together)
            self.assertIn("## drcik\n\nNot in the numbers above", text)
            if together:
                self.assertIn("1 of 1", text.split("## All datasets")[1].split("## reform")[0])

    def test_the_server_and_the_report(self):
        items = self.run_stage(pairs=4, articles=3)
        server = ui.server(("reform",), 0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        base = f"http://127.0.0.1:{server.server_port}"

        def get(path, body=None):
            request = urllib.request.Request(base + path, json.dumps(body).encode() if body else None, {"Content-Type": "application/json"} if body else {})
            with urllib.request.urlopen(request) as r:
                return r.read().decode()
        self.assertIn("What this is about", get("/"))
        self.assertEqual(json.loads(get("/api/work?name=%20Teo"))["name"], "teo")
        self.assertEqual(json.loads(get("/api/people")), ["teo"])
        llm = {r["id"]: r for r in iter_jsonl(sample.files(self.paths)["llm"])}

        def click(name, item, q, answer, **more):
            return get("/api/answer", {"name": name, "item": item["id"], "q": q, "answer": answer, **more})
        for name in ("Teo", "Ann"):
            for i in items:
                for q, question in answers.steps(i):
                    a = answers.values(question)[0]
                    if q == "grade":
                        a = str(llm[i["id"]]["llm"]["grade"])
                    elif question == "cause.type":
                        a = "explains" if q.startswith("K1") or name == "Ann" else "outcome"
                    click(name, i, q, a)
        pair, case = items[0], next(i for i in items if i["kind"] == "case")
        for wrong in ((pair, "grade", "0"), (pair, "leak", "maybe"), (pair, "nothing", "1")):   # final; no such answer; no such question
            with self.assertRaises(urllib.error.HTTPError) as e:
                click("teo", *wrong)
            e.exception.close()
        work = json.loads(get("/api/work?name=Eve"))
        self.assertNotIn("SECRET", json.dumps(work))
        self.assertEqual([s["id"] for s in work["sections"]], ["pair", "leak", "article", "case"])   # what differs shows an outcome: not yet
        self.assertEqual([{q for _, q in s["steps"]} for s in work["sections"][:2]], [{"grade"}, {"leak"}])
        for i in items:
            if i["kind"] == "pair":
                click("Eve", i, "grade", str(llm[i["id"]]["llm"]["grade"]))
        differ = next(s for s in json.loads(get("/api/work?name=Eve"))["sections"] if s["id"] == "tiebreak")["steps"]
        self.assertEqual({q for _, q in differ}, {"K2.type"})
        click("Eve", case, "K2.type", "explains", section="tiebreak")
        click("Eve", case, "K2.type", "outcome", section="case", comment="same words")   # changed in its own section: still no blind answer
        self.assertEqual(answers.read("eve")[case["id"], "K2.type"]["mode"], "tiebreak")
        self.run_stage()
        numbers = runner.funnel.read(self.paths, "human")["result"]
        self.assertEqual((numbers["pair.grade"]["llm"]["by_person"]["teo"]["kappa"], numbers["pair.grade"]["llm"]["finds"]["share"]), (1, 1))
        self.assertEqual((numbers["cause.type"]["no_majority"], numbers["cause.type"]["people"]["people"], numbers["cause.type"]["people"]["same"]), (1, 2, 2))
        self.assertEqual(numbers["case.expected"]["confirmed"]["of"], 2)
        text = (paths.stage_root("human") / "report.md").read_text()
        self.assertIn("A1 = ", text)
        self.assertEqual(sum(r["question"] == "cause.type" for r in iter_jsonl(sample.files(self.paths)["disagreements"])), 2)

    def test_the_share_of_gold_found_counts_each_grade_for_what_it_stands_for(self):
        units = [{"dataset": "d", "stratum": s, "answer": a} for s, a in [("gold", "3")] * 9 + [("gold", "2")] + [("1", "3")] + [("1", "1")] * 9 + [("0", "0")] * 10]
        self.assertAlmostEqual(report.recall(units, {"d": {"gold": 100, "1": 500, "0": 1000}}), 90 / (90 + 50))
        self.assertIsNone(report.recall(units[:10], {"d": {"gold": 100, "1": 500}}))


if __name__ == "__main__":
    unittest.main()
