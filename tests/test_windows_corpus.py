"""Offline tests of the days every stage reads (windows.py), the T0 rule and stage corpus. No LLM, no network.

    python -m unittest discover tests
"""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dataset_creation import windows  # noqa: E402
from dataset_creation.shared.pool import store  # noqa: E402
from dataset_creation.pipeline import context, funnel, paths, runner  # noqa: E402
from dataset_creation.schema import Case, DocRef, Reference  # noqa: E402
from dataset_creation.stages import corpus  # noqa: E402
from dataset_creation.stages.articles import build, select as articles_select  # noqa: E402
from dataset_creation.stages.reference import select, values  # noqa: E402
from dataset_creation.stages.questions import external  # noqa: E402
from dataset_creation.stages.reference.contract import FOUND, Expectation, Found  # noqa: E402
from dataset_creation.windows import Days  # noqa: E402
from utils.io import iter_jsonl, write_json, write_jsonl  # noqa: E402

CONFIG = ROOT / "experiments/configs/build_dataset.yaml"


class Windows(unittest.TestCase):
    def test_the_pool_reaches_the_first_day_of_every_t0(self):
        days = Days(90, 30)
        start, end = days.pool("2026-01-31")
        self.assertEqual((start, end), ("2025-08-04", "2026-03-02"))
        self.assertEqual(windows.shift(windows.shift("2026-01-31", -90), -90), start)   # the earliest T0, and as far again

    def test_check(self):
        built = Days(90, 30).as_dict()
        self.assertEqual(windows.check("relevance", {"days_before": 90}, built), "")
        self.assertIn("less", windows.check("relevance", {"days_before": 7}, built))
        self.assertEqual(windows.check("corpus", {}, None), "")
        for stage, section in (("relevance", {"days_before": 91}), ("reference", {"days_before": 91, "days_after": 30}), ("causes", {"days_after": 31})):
            with self.assertRaisesRegex(RuntimeError, "run stage articles with"):
                windows.check(stage, section, built)
        with self.assertRaisesRegex(RuntimeError, "run stage articles again"):
            windows.check("causes", {"days_after": 30}, None)

    def test_every_stage_gets_its_numbers_and_the_config_sets_none(self):
        for dataset in ("reform", "drcik"):
            plain = runner.context(dataset, "relevance", CONFIG).cfg
            cfg = runner.context(dataset, "relevance", CONFIG, overrides=Days(9, 4).overrides()).cfg
            for stage, names in {"articles": 2, "reference": 2, "causes": 2, "relevance": 1}.items():
                self.assertFalse([k for k in plain[stage] if k in ("days_before", "days_after")])
                self.assertEqual(sum(k in ("days_before", "days_after") for k in cfg[stage]), names)
        self.assertFalse(cfg["articles"]["select"])   # Dr-CiK

    def test_a_pool_of_other_days_is_not_current(self):
        with tempfile.TemporaryDirectory() as folder:
            files = {n: Path(folder) / n for n in ("POOL_FILE", "SELECTED_FILE", "MANIFEST_FILE")}
            for f in files.values():
                f.write_text("")
            write_json(files["MANIFEST_FILE"], {"days": Days(90, 30).as_dict(), "external": [], "inputs": {}, "selection_complete": True})
            with mock.patch.multiple(build, **files), mock.patch.object(build, "inputs", lambda external: {}):
                self.assertTrue(build.is_current([], Days(90, 30)))
                self.assertFalse(build.is_current([], Days(91, 30)))

    def test_the_window_of_a_case(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(paths, "BUILD_ROOT", Path(folder)):
            for d in ("openforesight", "reform", "worldreasoner", "forecast_dojo"):
                write_jsonl(paths.DatasetPaths(d).stage_file("questions"), [Case(f"{d}/1", d, "s", "q", "a", t1="2026-01-31").to_dict()])
            found = articles_select.case_windows(CONFIG, Days(90, 30))
        self.assertEqual({(w.start, w.end) for w in found}, {("2025-08-04", "2026-03-02")})
        self.assertEqual(len(found), 4)

    def test_a_case_that_was_never_wrong_gets_no_articles(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(paths, "BUILD_ROOT", Path(folder)):
            for d in ("openforesight", "reform", "worldreasoner", "forecast_dojo"):
                write_jsonl(paths.DatasetPaths(d).stage_file("questions"),
                            [Case(f"{d}/{n}", d, "s", "q", "a", t1="2026-01-31", meta={"never_wrong": n == 1}).to_dict() for n in (0, 1)])
            found = {w.case_id for w in articles_select.case_windows(CONFIG, Days(90, 30))}
        self.assertNotIn("forecast_dojo/1", found)     # the option is on for this dataset only
        self.assertEqual(len(found), 7)
        cfg = runner.context("forecast_dojo", "questions", CONFIG, overrides=Days(90, 30).overrides()).cfg
        with mock.patch.object(external.forecast_news, "days_needed", lambda windows: list(windows)):
            cases = [Case(f"f/{n}", "forecast_dojo", "s", "q", "a", t1=f"2026-01-3{n}", meta={"never_wrong": n == 1}) for n in (0, 1)]
            self.assertEqual(external.days_of(cases, cfg), [Days(90, 30).pool("2026-01-30")])


class Selection(unittest.TestCase):
    def test_the_first_paragraph_with_words(self):
        self.assertEqual(articles_select.first_paragraph("<ul>\n  <li><b>Source</b>: the draw.</li>\n  <li>More</li>\n</ul>"), "Source : the draw.")
        self.assertEqual(articles_select.first_paragraph("Yes if <5% or >10%.\nElse no."), "Yes if <5% or >10%.")
        self.assertEqual(articles_select.first_paragraph(None), "")

    def test_the_question_outweighs_the_other_words(self):
        tokenizer, index = articles_select.bm25_index(["apple tart recipe", "banana bread recipe", "carrot soup dish"])
        def first(query):
            ids = tokenizer.tokenize([query], update_vocab=False, return_as="ids", show_progress=False)
            return int(index.retrieve(ids, k=1, show_progress=False)[0][0][0])
        self.assertEqual(first("apple\nbanana bread"), 1)
        self.assertEqual(first(articles_select.query_of({"question": "apple", "background": "banana bread"})), 0)

    def test_a_document_is_once_among_the_best_with_its_better_score(self):
        best = []
        for item in [(5.0, "a"), (3.0, "b"), (4.0, "a"), (6.0, "b")] + [(float(i), f"c{i}") for i in range(10, 10 + build.TOP - 1)]:
            build.keep_best(best, item)
        self.assertEqual(len(best), build.TOP)
        self.assertEqual(len({i for _, i in best}), build.TOP)
        self.assertIn((6.0, "b"), best)
        self.assertNotIn("a", {i for _, i in best})

    def test_an_option_is_itself_before_its_name(self):
        options = ["<5%", ">5%", "+25 bps", "-25 bps"]
        self.assertEqual([values.normalize(o, "mcq", options) for o in options], options)


class EarliestT0(unittest.TestCase):
    cfg = {"min_gap_days": 2, "view_days": 30, "min_surprise": None, "timeframe_tolerance_days": 3}

    def pick(self, *expected, **more):
        es = [Expectation(date=day, value=value, source="own", kind="statement", doc_id=f"d{i}", quote="q") for i, (day, value) in enumerate(expected)]
        return select.pick(Found(FOUND, es), "No", "No", "binary", ["Yes", "No"], "2026-01-31", self.cfg, **more)

    def test_a_day_before_it_is_not_taken(self):
        old = [("2025-03-01", "Yes"), ("2025-03-02", "Yes"), ("2025-03-03", "Yes")]   # the strongest view
        self.assertEqual(self.pick(*old, ("2026-01-10", "Yes"))[0].date, "2025-03-03")
        self.assertEqual(self.pick(*old, ("2026-01-10", "Yes"), earliest="2025-11-02")[0].date, "2026-01-10")
        self.assertEqual(self.pick(("2025-11-02", "Yes"), earliest="2025-11-02")[0].date, "2025-11-02")
        day, days, reason = self.pick(*old, earliest="2025-11-02")
        self.assertEqual((day, len(days), reason), (None, 3, "t0_too_early"))

    def test_other_reasons_stay(self):
        self.assertEqual(self.pick(("2025-03-01", "No"), earliest="2025-11-02")[2], "expectation_right_throughout")

    def test_a_fixed_t0_is_exempt(self):
        self.assertIsNotNone(self.pick(("2025-03-01", "Yes"), fixed="2025-03-01", earliest="2025-11-02")[0])


def pool_row(i, date, design=False, part="forecast_news"):
    return {"id": i, "title": f"title {i}", "content": f"text {i}", "date": date, "url": "", "part": part, "available_by_design": design}


class Corpus(unittest.TestCase):
    """Stage corpus on a small build of three cases, T0 2026-01-10 and a window of 10 days with a buffer of 2."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.pool = root / "1_articles"
        patches = [mock.patch.object(m, "BUILD_ROOT", root) for m in (paths, funnel)]
        patches += [mock.patch.object(store, "POOL_FILE", self.pool / "pool.jsonl"), mock.patch.object(store, "MANIFEST_FILE", self.pool / "manifest.json"),
                    mock.patch.object(store, "INDEX_DIR", self.pool / "index"), mock.patch.object(funnel, "POOL_MANIFEST", self.pool / "manifest.json"),
                    mock.patch.object(runner.console, "say"), mock.patch.object(runner.console, "block"), mock.patch.object(runner.console, "Steps")]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.paths = paths.DatasetPaths("reform")
        write_jsonl(self.pool / "pool.jsonl", [pool_row("a", "2026-01-08"), pool_row("b", "2025-12-31"), pool_row("copy", "2026-01-08"),
                                               pool_row("late", "2026-01-09"), pool_row("design", None, True, "reform")])
        write_json(self.pool / "manifest.json", {"version": "v", "datasets": {"reform": {"version": "v"}}, "days": Days(10, 5).as_dict()})
        self.cases = [Case(f"reform/{i}", "reform", "s", "q", "a", t1="2026-01-15", docs=[DocRef("design", "supporting")]) for i in (1, 2, 3)]
        write_jsonl(self.paths.stage_file("questions"), [c.to_dict() for c in self.cases])
        y_hat = Reference("b", "poll", "d", "q", "2026-01-10").__dict__
        write_jsonl(self.paths.stage_file("reference"), [{
            "case_id": c.case_id, "task2_excluded": None, "part": "rules", "y": "a", "known": "2026-01-15", "t0": "2026-01-10",
            "y_hat": y_hat, "deviation": "a != b", "info": {}, "judge": None} for c in self.cases])
        cause = {"cause_id": "K1", "text": "It rained."}
        write_jsonl(self.paths.stage_file("causes"), [{"case_id": c.case_id, "task2_excluded": None, "causes": [cause], "info": {}} for c in self.cases])
        for stage, read in (("reference", "questions"), ("causes", "reference")):
            self.done(stage, read)

    def done(self, stage, read, config=None):
        write_json(self.paths.funnel_file(stage), funnel.make_entry(stage, funnel.StageResult(3, 3), config or {}, self.paths.stage_file(read)))

    def relevance(self, *pools, **info):
        rows = [{"case_id": c.case_id, "task2_excluded": None, "pool": ids, "gold": {"K1": ids[:1]}, "copies": {"a": ["copy"]} if "a" in ids else {},
                 "info": {"pre_t0": "gold", "pairs": len(ids), **info}} for c, ids in zip(self.cases, pools)]
        write_jsonl(self.paths.stage_file("relevance"), rows)
        self.done("relevance", "causes", {"days_before": 10, "buffer_days": 2})

    def run_stage(self):
        ctx = runner.context("reform", "corpus", CONFIG)
        return runner.finish(ctx, corpus.run(ctx))

    def test_each_document_once_and_a_list_per_case(self):
        self.relevance(["a", "b", "design"], ["a"], [])
        entry = self.run_stage()
        rows = {r["case_id"]: r for r in iter_jsonl(self.paths.stage_file("corpus"))}
        self.assertEqual([rows[c.case_id]["docs"] for c in self.cases], [["design", "b", "a"], ["a"], []])
        self.assertEqual([(d["id"], d["content"]) for d in iter_jsonl(self.paths.docs_file("corpus"))],
                         [("a", "text a"), ("b", "text b"), ("design", "text design")])   # not the copy
        self.assertEqual({k: rows["reform/1"]["info"][k] for k in ("documents", "own", "articles", "gold")}, {"documents": 3, "own": 1, "articles": 2, "gold": 1})
        self.assertEqual((entry["result"]["documents"], entry["result"]["documents_of_several_cases"], entry["run"]["pool_version"]), (3, 1, "v"))
        self.assertEqual(len(list(self.paths.cases_dir("corpus").glob("*.json"))), 3)
        after = context.StageContext("reform", "human", "corpus", {}, self.paths).read_input()
        self.assertEqual(after[0].pre_t0_doc_ids, ["design", "b", "a"])

    def test_a_case_with_failed_calls_waits(self):
        self.relevance(["a"], ["a"], ["a"], failed=1)
        self.assertEqual(self.run_stage()["task2"]["excluded"], {"judge_failed": 3})

    def test_errors(self):
        for pools, info, message in ((["late"], {}, "not from 2025-12-31 .. 2026-01-08"), (["a", "copy"], {}, "also a copy"),
                                     (["a"], {"pairs": 5}, "5 judged pairs"), (["gone"], {}, "not in the pool")):
            self.relevance(pools, ["a"], ["a"], **info)
            with self.assertRaisesRegex(RuntimeError, message):
                self.run_stage()


class PoolVersion(unittest.TestCase):
    """Which stages worked on the pool, and that a new version names them instead of stopping."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        p = mock.patch.object(paths, "BUILD_ROOT", Path(folder.name))
        p.start()
        self.addCleanup(p.stop)

    def used_by(self, stage):
        write_json(paths.DatasetPaths("reform").funnel_file(stage), {"run": {"pool_version": "v"}})

    def test_human_does_not_use_the_pool(self):
        self.used_by("human")
        self.assertEqual(build.users(), {})
        self.assertNotIn("pool_version", funnel.make_entry("human", funnel.StageResult(1, 1), {})["run"])
        self.used_by("causes")
        self.assertEqual(build.users(), {"causes": {"reform": "v"}})

    def test_a_new_version_names_the_stages_to_run_again(self):
        self.assertEqual(build.to_run_again({"reform": {"version": "w"}}), "")
        self.used_by("causes")
        self.assertEqual(build.to_run_again({"reform": {"version": "v"}, "polymarket": {"version": "w"}}), "")
        self.assertEqual(build.to_run_again({"reform": {"version": "w"}}), "causes (reform)")


if __name__ == "__main__":
    unittest.main()
