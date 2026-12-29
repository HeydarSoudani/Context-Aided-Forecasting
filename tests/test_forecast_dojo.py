"""Offline tests of the dataset forecast_dojo: loading, what may not leak, its rule. No LLM, no network.

    python -m unittest discover tests
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dataset_creation.datasets.forecast_dojo import questions, reference  # noqa: E402
from dataset_creation.schema import Case  # noqa: E402
from dataset_creation.stages.articles.select import query_of  # noqa: E402
from dataset_creation.stages.questions import check, load  # noqa: E402

CFG = {"min_gap_days": 2}


def event(id_="1", title="Will Acme (ACME) beat quarterly earnings?", label="NO", close="2025-12-04", kind="binary",
          dates=("2025-11-20", "2025-11-25", "2025-12-01"), dists=None):
    dists = dists or [{"YES": 0.6, "NO": 0.4}, {"YES": 0.9, "NO": 0.1}, {"YES": 0.3, "NO": 0.7}]
    return {"event_id": id_, "slug": f"s-{id_}", "belief_kind": kind, "label": label, "prompt": "",
            "metadata": {"start_date": "2025-03-01", "forecast_dates": list(dates), "crowd_probs": [d.get(label) for d in dists if d],
                         "question": {"title": title, "body": "Resolves by December 31.", "close_date": close, "belief_kind": kind},
                         "domain": "finance", "domains": ["finance"], "tags": [], "market_flags": [], "crowd_distributions": dists}}


def loaded(*rows, cfg=None) -> list[Case]:
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "data").mkdir()
        (Path(folder) / "data" / "eval.jsonl").write_text("\n".join(map(json.dumps, rows)))
        with mock.patch.object(questions, "RAW", Path(folder)):
            cases, docs = questions.load({"splits": ["eval"], **(cfg or {})})
    load.consistent(cases, docs)
    return cases


class Loading(unittest.TestCase):
    def test_binary_and_options(self):
        a, b = loaded(event(), event("2", "Who wins?", "Draw", kind="multi", dists=[{"A": .5, "Draw": .2, "B": .3}] * 3))
        self.assertEqual((a.answer, a.answer_type, a.options), ("No", "binary", ["Yes", "No"]))
        self.assertEqual((b.answer, b.answer_type, b.options), ("Draw", "mcq", ["A", "Draw", "B"]))
        self.assertEqual(check.split_valid([a, b])[1], [])

    def test_the_question_tells_neither_outcome_nor_close_date(self):
        [c] = loaded(event())
        text = query_of(vars(c))
        self.assertNotIn("2025-12-04", text)
        self.assertNotIn("0.9", text)
        self.assertEqual(text, "\n".join(["Will Acme (ACME) beat quarterly earnings?"] * 3 + ["Resolves by December 31."]))

    def test_same_title_another_quarter_is_kept(self):
        cases = loaded(event("1"), event("2", close="2026-03-04"), event("3"))
        kept, removed = check.split_valid(cases)
        self.assertEqual([c.meta["qid"] for c in kept], ["1", "2"])
        self.assertEqual([r for _, r in removed], ["duplicate"])

    def test_never_wrong(self):
        right = [{"YES": 0.2, "NO": 0.8}, {"YES": 0.5, "NO": 0.5}, {}]   # a tie is no favourite; a date without prices
        weak = event("3", "Who wins?", "Draw", kind="multi", dists=[{"A": .5, "Draw": .2, "B": .3}] * 3)   # no outcome is likely
        a, b, c = loaded(event(), event("2", dists=right), weak)
        self.assertEqual([x.meta["never_wrong"] for x in (a, b, c)], [False, True, True])
        for x in (b, c):
            self.assertFalse(any(e.wrong for e in reference.rules(x, CFG, {}).expectations))

    def test_series(self):
        a, b, c = loaded(event("1", "Acme buys >1000 BTC January 6-12?"), event("2", "Acme buys >1000 BTC February 3-9?"),
                         event("3", "Will Bravo resign?"), cfg={"also_in_worldreasoner": ["3"]})
        self.assertEqual(a.meta["series"], b.meta["series"])
        self.assertIsNone(c.meta["series"])
        self.assertEqual([x.meta["also_in"] for x in (a, c)], [None, "worldreasoner"])

    def test_prices_must_match_the_dates(self):
        with self.assertRaises(ValueError):
            loaded(event(dates=("2025-11-20",)))


class Rule(unittest.TestCase):
    def test_every_date_has_its_favourite(self):
        [c] = loaded(event())
        found = reference.rules(c, CFG, {})
        self.assertEqual([(e.date, e.value, e.wrong) for e in found.expectations],
                         [("2025-11-20", "Yes", True), ("2025-11-25", "Yes", True), ("2025-12-01", "No", False)])
        self.assertEqual(found.expectations[1].y_probability, 0.1)

    def test_no_date_within_the_gap(self):
        [c] = loaded(event(close="2025-12-02"))
        self.assertEqual([e.date for e in reference.rules(c, CFG, {}).expectations], ["2025-11-20", "2025-11-25"])

    def test_without_prices(self):
        [c] = loaded(event())
        c.meta["market"]["prices"] = {}
        self.assertEqual(reference.rules(c, CFG, {}).reason, "no_market_prices")


if __name__ == "__main__":
    unittest.main()
