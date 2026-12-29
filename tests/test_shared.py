"""Offline tests of what the stages share: LLM calls, exclusions, stale files, copies. No LLM, no network.

    python -m unittest discover tests
"""

import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pydantic import BaseModel  # noqa: E402

from dataset_creation.external import expectations  # noqa: E402
from dataset_creation.shared.pool.documents import Document  # noqa: E402
from dataset_creation.pipeline import context, funnel, llm_calls, paths  # noqa: E402
from dataset_creation.schema import Case  # noqa: E402
from dataset_creation.stages.reference import candidates  # noqa: E402
from generator import is_item_error  # noqa: E402
from utils.io import iter_jsonl, write_json, write_jsonl  # noqa: E402
from utils.token_meter import TokenMeter  # noqa: E402


class A(BaseModel):
    x: int


class Model:
    """A generator that fails on some items; 10 input tokens a call."""

    server = None

    def __init__(self, bad=(), error=ValueError("no JSON")):
        self.bad, self.error, self.token_meter = set(map(str, bad)), error, TokenMeter()

    def complete_with_structured_output(self, messages, schema):
        self.token_meter.record(10, 1)
        if messages[0]["content"] in self.bad:
            raise self.error
        return schema(x=1)


class Calls(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.ctx = types.SimpleNamespace(stage="s", paths=types.SimpleNamespace(
            llm_cache=lambda s: Path(self.folder.name) / "c.jsonl"))
        for name in ("detail", "worker_bars"):
            p = mock.patch.object(llm_calls.console, name)
            p.start()
            self.addCleanup(p.stop)

    def run_on(self, model, items, step="t"):
        calls = llm_calls.LLMCalls(self.ctx, {"model": "m", "workers": 4})
        with mock.patch("generator.shared", return_value=model):
            answers = calls.run(step, list(items), lambda i: [{"role": "user", "content": str(i)}], A)
        return calls, answers

    def test_items_that_always_fail_do_not_stop_a_rerun(self):
        model = Model(range(30))
        for cached in (0, 70):
            calls, answers = self.run_on(model, list(range(30, 100)) + list(range(30)))
            self.assertEqual((calls.counts["cached"], calls.counts["failed"], sum(a is None for a in answers)), (cached, 30, 30))

    def test_a_service_that_is_down_stops_the_run(self):
        self.run_on(Model(), range(100))   # in the cache
        for n in (5, 200):
            with self.assertRaises(RuntimeError):
                self.run_on(Model(range(1000, 1200), ConnectionError("down")), [*range(100), *range(1000, 1000 + n)])

    def test_a_model_that_never_answers_stops_the_run(self):
        with self.assertRaises(RuntimeError):
            self.run_on(Model(range(500)), range(500))

    def test_tokens_are_those_of_the_step(self):
        model = Model()
        first, _ = self.run_on(model, range(8), "a")
        second, _ = self.run_on(model, range(3), "b")
        self.assertEqual([c.report()["tokens"]["calls"] for c in (first, second)], [8, 3])
        self.assertEqual(second.report()["tokens"]["input_tokens"], 30)
        cached, _ = self.run_on(model, range(3), "b")
        self.assertIsNone(cached.report()["tokens"])

    def test_two_jobs_that_write_one_file_at_once(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "index" / "shared.jsonl"

        def rows(other):
            yield {"n": 1}
            if other:   # the second job writes the whole file while the first is at it
                write_jsonl(path, rows(False))
            yield {"n": 2}
        write_jsonl(path, rows(True))
        self.assertEqual([r["n"] for r in iter_jsonl(path)], [1, 2])
        with self.assertRaises(ZeroDivisionError):
            write_jsonl(path, ({"n": 1 // k} for k in (1, 0)))
        self.assertEqual([r["n"] for r in iter_jsonl(path)], [1, 2])   # the old one stays
        self.assertEqual([f.name for f in path.parent.iterdir()], [path.name])

    def test_steps_with_other_settings_share_the_file(self):
        first = llm_calls.LLMCalls(self.ctx, {"model": "m", "workers": 4})
        second = llm_calls.LLMCalls(self.ctx, {"model": "m", "workers": 4, "max_tokens": 9}, cache_of=first)
        ask = lambda i: [{"role": "user", "content": str(i)}]  # noqa: E731
        with mock.patch("generator.shared", return_value=Model()):
            first.run("a", [1], ask, A), second.run("a", [1], ask, A)   # other settings: another answer
        self.assertEqual((first.counts["called"], second.counts["called"]), (1, 1))
        self.assertEqual(len(llm_calls.LLMCalls(self.ctx, {"model": "m"}).cache), 2)

    def test_an_invalid_reply_is_asked_again_only_when_it_can_differ(self):
        from generator.providers import litellm_client as client
        for temperature, requests in ((0.0, 1), (0.7, 3)):
            reply = types.SimpleNamespace(usage=None, choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="no"), finish_reason="stop")])
            with mock.patch.object(client.litellm, "acompletion", new=mock.AsyncMock(return_value=reply)) as ask:
                c = client.LiteLLMClient({"model": "openai/x", "api_key": "k", "temperature": temperature})
                with self.assertRaises(ValueError):
                    c.complete_with_structured_output([{"role": "user", "content": "q"}], A)
                self.assertEqual(ask.await_count, requests)

    def test_item_errors(self):
        self.assertTrue(is_item_error(ValueError("x")))
        self.assertTrue(is_item_error(RuntimeError("This model's maximum context length is 16384 tokens")))
        self.assertFalse(is_item_error(RuntimeError("Query skipped after 7 attempts")))


class Build(unittest.TestCase):
    """The files of a small build: reference and causes have run."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        for module in (paths, funnel):
            p = mock.patch.object(module, "BUILD_ROOT", self.root)
            p.start()
            self.addCleanup(p.stop)
        for p in (mock.patch.object(funnel, "pool_version", lambda dataset: "v"), mock.patch.object(context.console, "say")):
            self.say = p.start()
            self.addCleanup(p.stop)
        self.paths = paths.DatasetPaths("reform")
        write_jsonl(self.paths.stage_file("questions"), [Case("reform/1", "reform", "s", "q", "a").to_dict()])
        self.reference(None)
        self.done("reference", "questions")
        write_jsonl(self.paths.stage_file("causes"), [{"case_id": "reform/1", "task2_excluded": None, "causes": [], "info": {}}])
        self.done("causes", "reference")

    def reference(self, excluded):
        write_jsonl(self.paths.stage_file("reference"), [{
            "case_id": "reform/1", "task2_excluded": excluded, "part": None, "y": "a", "known": None, "t0": None, "y_hat": None,
            "deviation": None, "info": {}, "judge": None}])

    def done(self, stage, read):
        write_json(self.paths.funnel_file(stage), funnel.make_entry(stage, funnel.StageResult(1, 1), {}, self.paths.stage_file(read)))

    def cases(self):
        return context.StageContext("reform", "relevance", "causes", {}, self.paths).read_input()

    def test_an_exclusion_is_not_undone_by_an_old_row(self):
        self.assertIsNone(self.cases()[0].task2_excluded)
        self.say.assert_not_called()
        self.reference("reference/no_majority_view")
        self.assertEqual(self.cases()[0].task2_excluded, "reference/no_majority_view")
        self.assertIn("causes", self.say.call_args[0][0])

    def test_outdated_reaches_the_later_stages(self):
        write_jsonl(self.paths.stage_file("questions"), [])
        self.assertTrue(funnel.outdated(self.paths, "causes"))
        self.assertFalse(funnel.stale(funnel.read(self.paths, "causes"), "reform"))

    def test_files_are_recorded_from_the_build_root(self):
        file = funnel.read(self.paths, "causes")["run"]["input"]["file"]
        self.assertEqual(file, "2_reference/reform/reference.jsonl")


class Reference(unittest.TestCase):
    def test_the_earliest_copy_with_an_expectation_word_is_read(self):
        a, b, c = (Document(i, f"2024-01-0{n}", "corpus", "", "t", lambda: "x", float(n)) for n, i in enumerate("abc", 1))
        a.copies = [b, c]
        pool = types.SimpleNamespace(index={i: types.SimpleNamespace(cues=n) for i, n in (("a", 0), ("b", 1), ("c", 2))})
        first = candidates.with_expectation(a, pool, 1)
        self.assertEqual((first.doc_id, [d.doc_id for d in first.copies], first.best_score), ("b", ["a", "c"], 3.0))
        self.assertIsNone(candidates.with_expectation(a, pool, 5))

    def test_missing_records_are_an_error(self):
        with mock.patch.object(expectations, "ROOT", Path("/nowhere")), self.assertRaises(FileNotFoundError):
            expectations.check_fetched("reform")


if __name__ == "__main__":
    unittest.main()
