"""Offline tests of stage articles on a small build: a month selected again for new cases only, the version of each dataset's
part of the pool, and the check of the later stages that the pool has their cases. No LLM, no network.

    python -m unittest discover tests
"""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dataset_creation.datasets.reform import guidance  # noqa: E402
from dataset_creation.external import language  # noqa: E402
from dataset_creation.pipeline import funnel, paths  # noqa: E402
from dataset_creation.schema import Case, Doc, DocRef  # noqa: E402
from dataset_creation.shared.pool import store  # noqa: E402
from dataset_creation.stages.articles import build, select  # noqa: E402
from dataset_creation.windows import Days  # noqa: E402
from utils.io import iter_jsonl, read_json, write_jsonl  # noqa: E402

DAYS = Days(5, 5)
WORDS = ("apple", "banana", "carrot", "damson")


def article(i, day, words, text=None):
    return Doc(f"forecast_news/{i}", text or f"{words} news number {i}", title=words, published=day, crawled=day)


NEWS = {f"2026-01-{d:02d}": [article(f"{d}{n}", f"2026-01-{d:02d}", f"{WORDS[(d + n) % 4]} {WORDS[(d * n) % 4]}") for n in range(6)] for d in range(5, 26)}


class Small(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        pool = root / "1_articles"
        files = {"POOL_FILE": pool / "pool.jsonl", "SELECTED_FILE": pool / "selected.jsonl", "MANIFEST_FILE": pool / "manifest.json"}
        self.config = root / "config.yaml"
        self.config.write_text("defaults:\n  articles: {external: [forecast_news], select: true, per_case_per_month: 5, min_words: 1}\ndatasets:\n" + "".join(f"  {d}: {{}}\n" for d in (*paths.with_cases(), *paths.without_cases(), "polymarket")))
        self.english = mock.Mock(side_effect=lambda texts: [1.0] * len(texts))
        self.read = mock.Mock(side_effect=lambda day: iter(NEWS[day]))
        for p in (*(mock.patch.object(m, "BUILD_ROOT", root) for m in (paths, funnel)), mock.patch.object(funnel, "POOL_MANIFEST", files["MANIFEST_FILE"]),
                  mock.patch.multiple(build, **files), mock.patch.multiple(store, **files, INDEX_DIR=pool / "index"),
                  mock.patch.object(guidance, "POOL_ROOT", pool), mock.patch.object(language, "english_prob", self.english),
                  mock.patch.multiple(select, SELECTION_DIR=pool / "selection", ENGLISH_DIR=pool / "english"),
                  mock.patch.object(select.forecast_news, "local_days", lambda: sorted(NEWS)), mock.patch.object(select.forecast_news, "iter_day", self.read),
                  mock.patch.object(select.console, "say"), mock.patch.object(select.console, "step_bar")):
            p.start()
            self.addCleanup(p.stop)
        guidance.statements.cache_clear()
        self.addCleanup(guidance.statements.cache_clear)

    def cases(self, dataset, questions, docs=()):
        write_jsonl(paths.DatasetPaths(dataset).stage_file("questions"), [
            Case(f"{dataset}/{q}", dataset, "s", q, "a", t1="2026-01-15", docs=[DocRef(d.doc_id, "supporting") for d in docs]).to_dict() for q in questions])
        write_jsonl(paths.DatasetPaths(dataset).docs_file("questions"), [d.to_dict() for d in docs])

    def run_stage(self):
        select.run(self.config, DAYS, workers=1)
        return build.build(["forecast_news"], self.config, DAYS)


class Selection(Small):
    def test_new_cases_beside_the_old_ones_give_what_all_at_once_give(self):
        self.cases("reform", ["apple", "banana apple"])
        self.run_stage()
        self.cases("polymarket", ["carrot"])
        self.cases("reform", ["apple", "damson"])   # one gone, one new
        opts = select.options(self.config)
        windows = select.case_windows(self.config, DAYS)
        self.assertEqual(select.month_state(windows, "2026-01", opts), "more_cases")
        self.run_stage()
        added = list(iter_jsonl(select.month_file("2026-01")))
        self.assertEqual(read_json(select.stats_file("2026-01"))["new_cases"], 2)
        self.assertEqual(self.english.call_count, 1)   # the language of the articles is known by now
        self.assertEqual(select.month_state(windows, "2026-01", opts), "done")
        select.month_file("2026-01").unlink()
        self.run_stage()
        whole = list(iter_jsonl(select.month_file("2026-01")))
        self.assertEqual({c for r in whole for c, *_ in r["selected_by"]}, {"reform/apple", "reform/damson", "polymarket/carrot"})
        self.assertEqual(added, whole)

    def test_a_case_that_is_gone_needs_no_reading(self):
        self.cases("reform", ["apple", "banana"])
        self.run_stage()
        self.cases("reform", ["banana"])
        self.read.reset_mock()
        self.run_stage()
        self.read.assert_not_called()
        self.assertEqual({c for r in iter_jsonl(select.month_file("2026-01")) for c, *_ in r["selected_by"]}, {"reform/banana"})

    def test_other_options_select_again_for_all(self):
        self.cases("reform", ["apple"])
        self.run_stage()
        opts, windows = select.options(self.config), select.case_windows(self.config, DAYS)
        self.assertEqual(select.month_state(windows, "2026-01", opts | {"per_case_per_month": 6}), "stale")


class Version(Small):
    def test_a_batch_of_drawn_questions_leaves_the_others_as_they_were(self):
        same = "the very same text " * 15   # over 50 words: two copies of one article, the earlier one selected by polymarket only
        with mock.patch.dict(NEWS, {"2026-01-10": [article("x", "2026-01-10", "carrot", same)], "2026-01-12": [article("y", "2026-01-12", "apple", same)]}):
            self.config.write_text(self.config.read_text().replace("per_case_per_month: 5", "per_case_per_month: 500"))
            self.cases("reform", ["apple"])
            first = self.run_stage()["datasets"]["reform"]
            before = store.selected_for("reform/")
            self.assertIn("forecast_news/y", {d[0] for d in before["reform/apple"]["docs"]})
            self.cases("polymarket", ["carrot"])
            manifest = self.run_stage()
            self.assertEqual(manifest["datasets"]["reform"], first)
            self.assertEqual(store.selected_for("reform/"), before)
            self.assertIn("forecast_news/y", {d[0] for d in store.selected_for("polymarket/")["polymarket/carrot"]["docs"]})   # the copy that is kept
            self.cases("reform", ["apple banana"])
            self.assertNotEqual(self.run_stage()["datasets"]["reform"]["version"], first["version"])


class CheckPool(Small):
    def check(self, dataset="reform"):
        funnel.check_pool(paths.DatasetPaths(dataset))

    def test_cases_that_came_after_the_pool(self):
        self.cases("reform", ["apple"])
        with self.assertRaisesRegex(RuntimeError, "not built"):
            self.check()
        self.run_stage()
        self.check()
        self.cases("polymarket", ["carrot"])
        with self.assertRaisesRegex(RuntimeError, "no part of polymarket"):
            self.check("polymarket")
        self.check()   # the others go on
        self.cases("reform", ["apple", "banana"])
        with self.assertRaisesRegex(RuntimeError, "other cases of reform"):
            self.check()
        self.run_stage()
        self.check(), self.check("polymarket")

    def test_a_dataset_without_cases_does_not_stop_the_others(self):
        self.cases("reform", ["apple"])
        self.assertEqual(paths.with_cases(), ("reform",))
        self.assertEqual(paths.without_cases(), ("openforesight", "worldreasoner", "drcik", "forecast_dojo"))
        self.assertEqual(set(self.run_stage()["datasets"]), {"reform"})


class Guidance(Small):
    def test_only_what_reform_brought_is_read(self):
        def says(i, low):
            return Doc(i, f"Meta expects second quarter total revenue to be in the range of ${low} billion to ${low + 2} billion.", title="Meta results", published="2026-01-10")
        self.cases("reform", ["apple"], [says("reform/d1", 40)])
        self.cases("openforesight", ["banana"], [says("openforesight/d1", 50)])
        self.run_stage()
        self.assertEqual([(s["doc_id"], s["low"]) for s in guidance.statements()], [("reform/d1", 40.0)])


if __name__ == "__main__":
    unittest.main()
