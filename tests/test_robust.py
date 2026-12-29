"""Offline tests of how a run behaves when something goes wrong: a cut-off file, a dataset that fails, a refused range."""

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments" / "dataset_creation")]

import build_dataset  # noqa: E402
from dataset_creation.external.expectations import official  # noqa: E402
from dataset_creation.pipeline import runner  # noqa: E402
from dataset_creation.pipeline.llm_calls import LLMUnavailable  # noqa: E402
from dataset_creation.stages.articles.build import target  # noqa: E402
from utils import console  # noqa: E402
from utils.io import append_jsonl, iter_appended  # noqa: E402


class Appended(unittest.TestCase):
    def test_a_row_that_was_cut_off(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(console, "say") as say:
            path = Path(d) / "new" / "x.jsonl"
            append_jsonl(path, {"a": "é"})
            whole = path.read_bytes()
            path.write_bytes(whole + '{"a": "é'.encode()[:-1])   # cut within a letter
            self.assertEqual(list(iter_appended(path)), [{"a": "é"}])
            append_jsonl(path, {"a": 2})
            append_jsonl(path, {"a": 3})
            self.assertEqual(list(iter_appended(path)), [{"a": "é"}, {"a": 2}, {"a": 3}])
            say.assert_called_once()   # named once, however often the file is read

    def test_only_the_end_of_the_line_is_missing(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.jsonl"
            path.write_text('{"a": 1}')
            append_jsonl(path, {"a": 2})
            self.assertEqual(path.read_text(), '{"a": 1}\n{"a": 2}\n')


class Runs(unittest.TestCase):
    def go(self, error):
        done = []

        def stage(name):
            def run(ctx):
                if (name, ctx.dataset) == ("reference", "b"):
                    raise error
                done.append((name, ctx.dataset))
            return types.SimpleNamespace(run=run)
        with mock.patch.object(runner, "context", lambda d, *a: types.SimpleNamespace(dataset=d)), \
                mock.patch.object(runner, "check_pool"), mock.patch.object(runner, "finish"), \
                mock.patch.object(runner, "describe", return_value=""), mock.patch.object(runner.registry, "stage", stage), \
                contextlib.redirect_stdout(io.StringIO()):
            return runner._run(["reference", "causes"], ("a", "b", "c"), Path(), None, None), done

    def test_a_dataset_that_fails_is_left_out_and_the_others_go_on(self):
        failed, done = self.go(ValueError("no"))
        self.assertEqual(failed, {"b": "reference: ValueError: no"})
        self.assertEqual(done, [("reference", "a"), ("reference", "c"), ("causes", "a"), ("causes", "c")])

    def test_without_the_model_the_run_ends(self):
        with self.assertRaises(LLMUnavailable):
            self.go(LLMUnavailable("down"))


class CommandLine(unittest.TestCase):
    def refused(self, *args):
        err = io.StringIO()
        with mock.patch.object(sys, "argv", ["build_dataset.py", *args]), contextlib.redirect_stderr(err), \
                mock.patch.object(runner, "run") as run, self.assertRaises(SystemExit) as stop:
            build_dataset.main()
        run.assert_not_called()
        self.assertEqual(stop.exception.code, 2)
        return err.getvalue()

    def test_refused(self):
        self.assertIn("unknown stage", self.refused("--stage", "nonsense"))
        self.assertIn("backwards", self.refused("--stage", "causes:reference"))
        self.assertIn("human", self.refused("--stage", "reference:human", "--limit", "1"))


class Launcher(unittest.TestCase):
    def launch(self, stage, backend, **more):
        """(exit code, what sbatch was asked for, the error); sbatch is a stub."""
        with tempfile.TemporaryDirectory() as d:
            stub = Path(d) / "sbatch"
            stub.write_text('#!/bin/bash\necho "$@"\n')
            stub.chmod(0o755)
            env = {"PATH": f"{d}:{os.environ['PATH']}", "STAGE": stage, "BACKEND": backend, **more}
            r = subprocess.run(["bash", "scripts/experiments/run_build_dataset.sh"], cwd=ROOT, env=env, capture_output=True, text=True)
            return r.returncode, r.stdout, r.stderr

    def test_no_gpu_for_questions_and_articles(self):
        for stage in ("all", ":human", "questions:", "articles:relevance", "questions:reference"):
            code, _, err = self.launch(stage, "vllm")
            self.assertEqual(code, 1, stage)
            self.assertIn("would hold a GPU", err)

    def test_a_small_batch_of_questions_asks_for_less_time(self):
        for more, time in (({}, "26:00:00"), ({"SOURCE": "polymarket", "LIMIT": "5"}, "08:00:00")):
            self.assertIn(f"--time={time}", self.launch("questions", "", **more)[1])

    def test_partitions(self):
        for stage, backend, partition in (("reference:human", "vllm", "gpu_h100"), ("relevance", "vllm", "gpu_h100"), ("all", "api", "staging"),
                                          ("questions:articles", "vllm", "staging"), ("corpus:human", "vllm", "staging")):
            code, out, err = self.launch(stage, backend)
            self.assertEqual((code, f"--partition={partition}" in out), (0, True), (stage, out, err))


class Copies(unittest.TestCase):
    def test_what_a_selected_article_stands_for(self):
        article, a, b, undated = ("fn/1", "2024-01-05"), ("d/a", "2024-01-01"), ("d/b", "2024-01-02"), ("d/u", None)
        self.assertEqual(target(article, [], {}), article)
        self.assertEqual(target(article, [a, b], {}), a)
        self.assertEqual(target(article, [a, b], {"d/b": "supporting"}), b)
        self.assertEqual(target(article, [a, b], {"d/a": "supporting", "d/b": "outcome"}), b)
        self.assertEqual(target(article, [undated], {"d/u": "supporting"}), article)
        self.assertEqual(target(article, [undated, a], {"d/u": "outcome"}), undated)   # never read as an article


class Steo(unittest.TestCase):
    def test_an_issue_the_archive_does_not_have_is_no_failure(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(official, "STEO", Path(d)), \
                mock.patch.object(official, "NOWCAST", Path(__file__)), mock.patch.object(official, "Throttle"):
            for status, counts in (("gone", {"absent": 1}), ("error", {"failed": 1})):
                with mock.patch.object(official, "get", return_value=(None, status)):
                    self.assertEqual(official.fetch({"2024-01"}, lambda text: None), counts)


if __name__ == "__main__":
    unittest.main()
