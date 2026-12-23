"""Stage reference: the pure parts (no files, no LLM).

    python -m unittest discover -s tests          (or: pytest tests)
"""

import json
import sys
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dataset_creation.expectations.survival import Survival  # noqa: E402
from dataset_creation.pipeline.context import take  # noqa: E402
from dataset_creation.pipeline.funnel import prune  # noqa: E402
from dataset_creation.pipeline.paths import case_name  # noqa: E402
from dataset_creation.stages.reference import candidates, select, values  # noqa: E402
from dataset_creation.stages.reference.candidates import Entry  # noqa: E402
from dataset_creation.stages.reference.contract import FOUND, Expectation, Found  # noqa: E402
from dataset_creation.stages.reference.values import DIFFERENT, SAME, UNCLEAR  # noqa: E402
from utils.io import readable  # noqa: E402

CFG = {"view_days": 30, "min_gap_days": 2, "min_surprise": None, "timeframe_tolerance_days": 3}


class Numbers(unittest.TestCase):
    def test_y_keeps_its_digits(self):
        self.assertEqual(values.normalize("1,234,567", "numeric", []), "1234567")
        self.assertEqual(values.normalize("23241.99", "numeric", []), "23241.99")
        self.assertEqual(values.compare(values.normalize("1234567", "numeric", []), values.in_unit("1,234,567", 1.0), "numeric", CFG),
                         (None, None))

    def test_scale_and_sign(self):
        self.assertEqual(values.number("$1.77 trillion"), 1.77e12)
        self.assertEqual(values.number("minus 0.2%"), -0.2)
        self.assertEqual(values.number("-0.2%"), -0.2)
        self.assertEqual(values.number("a gain of 0.3%"), 0.3)
        self.assertIsNone(values.number("no figure"))

    def test_unit(self):
        self.assertEqual(values.declared_unit("How many thousand barrels a day?"), 1000)
        self.assertEqual(values.declared_unit("What will revenue be?"), 1)
        self.assertEqual(values.in_unit("150", 1000), "150")
        self.assertEqual(values.in_unit("150,000", 1000), "150")
        self.assertEqual(values.in_unit("$1.77 trillion", 1e12), "1.77")
        self.assertEqual(values.in_unit("1,234,567", 1), "1234567")

    def test_deviation(self):
        self.assertEqual(values.compare("12", "10", "numeric", CFG)[0], "y - y_hat = +2 (+20.0%)")
        self.assertIsNone(values.compare("10.4", "10", "numeric", {"min_surprise": 0.05})[0])


class Options(unittest.TestCase):
    def test_whole_words_only(self):
        for said in ("unknown", "None", "Announced", "Not expected"):
            self.assertIsNone(values.normalize(said, "binary", ["Yes", "No"]), said)
        self.assertIsNone(values.normalize("No", "mcq", ["North Carolina", "Texas"]))
        self.assertIsNone(values.normalize("a", "mcq", ["Labour", "Tory"]))
        self.assertIsNone(values.normalize("5", "range", ["Less than 5", "5 to 10"]))

    def test_found(self):
        self.assertEqual(values.normalize("yes", "binary", ["Yes", "No"]), "Yes")
        self.assertEqual(values.normalize("No, not this year", "binary", ["Yes", "No"]), "No")
        self.assertEqual(values.normalize("Donald Trump", "mcq", ["Trump", "Harris"]), "Trump")
        self.assertEqual(values.normalize("Harris", "mcq", ["Donald Trump", "Kamala Harris"]), "Kamala Harris")

    def test_no_form(self):
        self.assertIsNone(values.normalize('["Nuclear", "Tehran"]', "multi", []))
        self.assertIsNone(values.normalize("some text", "text", []))
        self.assertEqual(values.normalize("Arsenal", "entity", []), "Arsenal")


class Names(unittest.TestCase):
    PAIRS = {
        SAME: [("Verstappen", "Max Verstappen"), ("John Mahama", "John Dramani Mahama"), ("UK", "United Kingdom"),
               ("The Netherlands", "Holland"), ("Liverpool", "Liverpool FC"), ("Arsenal", "Arsenal F.C."),
               ("FC Barcelona", "Barcelona"), ("Johnson & Johnson", "Johnson and Johnson"),
               ("Trinidad and Tobago", "Trinidad & Tobago"), ("Labor Party", "Labour Party"),
               ("Paris Saint-Germain", "Paris Saint Germain"), ("Thunder", "Oklahoma City Thunder")],
        UNCLEAR: [("Guinea", "Equatorial Guinea"), ("Guinea", "Papua New Guinea"), ("Ireland", "Northern Ireland"),
                  ("Mexico", "New Mexico"), ("Sudan", "South Sudan"), ("Korea", "South Korea"), ("Milan", "Inter Milan"),
                  ("Madrid", "Real Madrid"), ("Man City", "Manchester City"), ("PSG", "Paris Saint-Germain"),
                  ("Kuwait and Bahrain", "Bahrain"), ("Government", "Iran's government"), ("Muna", "Muna island")],
        DIFFERENT: [("Venus Williams", "Serena Williams"), ("Inter Milan", "AC Milan"), ("Dominica", "Dominican Republic"),
                    ("Manchester City", "Manchester United"), ("", "Arsenal")],
    }

    def test_pairs(self):
        for expected, pairs in self.PAIRS.items():
            for a, b in pairs:
                self.assertEqual(values.names(a, b), expected, (a, b))
                self.assertEqual(values.names(b, a), expected, (b, a))

    def test_groups(self):
        full = values.group_names(["Verstappen", "Max Verstappen", "Max Verstappen", "Norris"])
        self.assertEqual(full["Verstappen"], "Max Verstappen")
        self.assertEqual(full["Norris"], "Norris")
        two = values.group_names(["Williams", "Serena Williams", "Venus Williams"])
        self.assertEqual(two["Williams"], "Williams")   # fits two fuller names: keeps its own

    def test_deviation(self):
        self.assertIsNone(values.compare("Max Verstappen", "Verstappen", "entity", CFG)[0])
        self.assertEqual(values.compare("Lando Norris", "Verstappen", "entity", CFG)[0], "y != y_hat")


class Dates(unittest.TestCase):
    def test_days(self):
        for said in ("2025-03-08", "March 8, 2025", "8 March 2025", "Mar 8 2025", "Mar. 8, 2025", "by March 8th, 2025"):
            self.assertEqual(values.as_date(said), "2025-03-08", said)
        self.assertEqual(values.as_date("Q2 2025"), "2025-06-30")
        for said in ("March 2025", "spring 2025", "2025", "June 30", "next week"):
            self.assertIsNone(values.as_date(said), said)

    def test_month_only_against_a_quarter(self):
        self.assertIsNone(values.stated_date("March 2025", "2025-03-08"))
        self.assertEqual(values.stated_date("February 2024", "Q1 2024"), "2024-02-29")
        self.assertEqual(values.align("2024-02-29", "Q1 2024", "timeframe"), "2024-03-31")

    def test_deviation(self):
        self.assertIsNone(values.compare("2025-03-08", "2025-03-10", "timeframe", CFG)[0])
        self.assertEqual(values.compare("2025-03-19", "2025-03-10", "timeframe", CFG)[0], "+9 days")


def said(day: str, value: str, **more) -> Expectation:
    return Expectation(date=day, value=value, source="corpus", doc_id=f"d/{day}/{value}", **more)


class Select(unittest.TestCase):
    def pick(self, expectations, y, answer_type="binary", options=("Yes", "No"), known="2025-06-30", daily=False, fixed=None):
        return select.pick(Found(FOUND, expectations, daily), y, y, answer_type, list(options), known, CFG, fixed)

    def test_statements_majority(self):
        day, days, reason = self.pick([said("2025-05-01", "Yes"), said("2025-05-10", "No"), said("2025-05-12", "No"),
                                       said("2025-05-20", "No")], "Yes")
        self.assertIsNone(reason)
        self.assertEqual((day.date, day.value), ("2025-05-20", "No"))   # led y by the most statements
        self.assertEqual([d.value for d in days], ["Yes", None, "No", "No"])

    def test_right_throughout(self):
        self.assertEqual(self.pick([said("2025-05-01", "Yes")], "Yes")[2], "expectation_right_throughout")

    def test_split(self):
        self.assertEqual(self.pick([said("2025-05-01", "Yes"), said("2025-05-01", "No")], "Yes")[2], "no_prevailing_view")

    def test_gap_to_the_outcome(self):
        self.assertEqual(self.pick([said("2025-06-29", "No")], "Yes")[2], "no_valid_t0")
        self.assertEqual(self.pick([said("2025-06-28", "No")], "Yes")[0].date, "2025-06-28")

    def test_not_comparable(self):
        self.assertEqual(self.pick([said("2025-05-01", "perhaps")], "Yes")[2], "value_not_comparable")

    def test_numbers_median_latest_day(self):
        day, _, _ = self.pick([said("2025-05-01", "100"), said("2025-05-02", "110"), said("2025-05-03", "130")], "150", "numeric", ())
        self.assertEqual((day.date, day.value), ("2025-05-03", "110"))

    def test_market_day_y_was_least_likely(self):
        es = [Expectation(date=f"2025-05-0{i}", value=v, source="market", doc_id="m", probability=p, y_probability=1 - p, wrong=v != "Yes")
              for i, (v, p) in enumerate([("No", 0.6), ("No", 0.9), ("No", 0.7), ("Yes", 0.8)], 1)]
        day, days, _ = self.pick(es, "Yes", daily=True)
        self.assertEqual(day.date, "2025-05-02")
        self.assertEqual(sum(d.wrong for d in days), 3)

    def test_unclear_name_is_no_t0(self):
        self.assertEqual(self.pick([said("2025-05-01", "Guinea")], "Equatorial Guinea", "entity", ())[2], "name_unclear")

    def test_fixed_t0(self):
        day, days, _ = self.pick([said("2025-05-01", "No"), said("2025-06-30", "No")], "Yes", fixed="2025-06-30")
        self.assertEqual((len(days), day.date), (1, "2025-06-30"))


class Ladder(unittest.TestCase):
    def test_survival(self):
        s = Survival({0.2: 0.8, 0.3: 0.4, 0.4: 0.1})
        self.assertAlmostEqual(s.at_least(0.25), 0.6)
        self.assertAlmostEqual(s.at_least(0.3), 0.4)
        self.assertIsNone(s.at_least(0.1))        # below the first strike, which is not settled
        self.assertIsNone(Survival({}).at_least(0.1))
        self.assertEqual(Survival({0.2: 0.95, 0.3: 0.02}).at_least(0.1), 1.0)
        self.assertEqual(Survival({0.2: 0.95, 0.3: 0.02}).at_least(0.5), 0.0)

    def test_never_rises(self):
        self.assertAlmostEqual(Survival({0.2: 0.5, 0.3: 0.7}).at_least(0.3), 0.5)


class Candidates(unittest.TestCase):
    CFG = {"min_cues": 1, "max_corpus_docs": 4, "recent_share": 0.5, "recent_days": 60, "max_per_month": 1}

    def pick(self, rows, titles, reads=None, counts=None, cues=None):
        index = {i: Entry(0, 0, (cues or {}).get(i, 1), titles.get(i, i)) for i, _, _ in rows}
        return candidates.pick_corpus(rows, index, lambda d: d <= "2025-06-28", set(), "2025-06-30", self.CFG, reads, counts)

    def test_recent_share_and_month_cap(self):
        rows = [("a", "2025-06-01", 9.0), ("b", "2025-06-02", 8.0), ("c", "2025-06-03", 7.0), ("d", "2025-01-05", 6.0),
                ("e", "2025-01-06", 5.0), ("f", "2025-02-01", 4.0), ("late", "2025-06-29", 99.0)]
        self.assertEqual([c.doc_id for c in self.pick(rows, {})], ["a", "b", "d", "f"])

    def test_earliest_copy_at_the_best_score(self):
        rows = [("late", "2025-06-10", 9.0), ("early", "2025-06-02", 3.0), ("other", "2025-06-05", 5.0)]
        counts = Counter()
        got = self.pick(rows, {"late": "Same title", "early": "Same  title!", "other": "Another"}, counts=counts)
        self.assertEqual([(c.doc_id, c.date) for c in got], [("early", "2025-06-02"), ("other", "2025-06-05")])
        self.assertEqual(counts["corpus_copies"], 1)

    def test_dataset_filter_before_the_cap(self):
        rows = [(f"x{i}", "2025-06-01", 10.0 - i) for i in range(6)] + [("mine", "2025-06-02", 1.0)]
        counts = Counter()
        got = self.pick(rows, {}, reads=lambda i: i == "mine", counts=counts)
        self.assertEqual([c.doc_id for c in got], ["mine"])
        self.assertEqual(counts["corpus_not_for_case"], 6)

    def test_without_cues(self):
        self.assertEqual(self.pick([("a", "2025-06-01", 9.0)], {}, cues={"a": 0}), [])

    def test_excerpt(self):
        text = "\n\n".join(["Intro paragraph. " * 20, "Filler. " * 60, "Analysts expect the forecast to hold. " * 8, "More filler. " * 60])
        got = candidates.excerpt(text, {"forecast"}, 700)
        self.assertLessEqual(len(got), 700)
        self.assertIn("Analysts expect", got)
        self.assertEqual(candidates.excerpt("short", set(), 700), "short")


class NextCases(unittest.TestCase):
    """--limit: the next N cases not done yet, added to those done (pipeline/context.py)."""

    def setUp(self):
        self.cases = [SimpleNamespace(case_id=i, task2_excluded="source/no_answer" if i in "bf" else None)
                      for i in "abcdef"]

    def ids(self, done, limit):
        cases, progress = take(self.cases, set(done), limit)
        return "".join(c.case_id for c in cases), progress

    def test_first_run(self):
        self.assertEqual(self.ids("", 1), ("a", {"done": 0, "new": 1, "left": 3}))

    def test_next_ones_are_added(self):
        # b left Task 2 before: it needs no work and comes along, up to the last case taken
        self.assertEqual(self.ids("a", 2), ("abcd", {"done": 1, "new": 2, "left": 1}))

    def test_zero_takes_no_new_case(self):
        self.assertEqual(self.ids("ac", 0), ("abc", {"done": 2, "new": 0, "left": 2}))

    def test_without_limit_all_that_are_left(self):
        self.assertEqual(self.ids("a", None), ("abcdef", {"done": 1, "new": 3, "left": 0}))

    def test_more_than_are_left(self):
        self.assertEqual(self.ids("acd", 5), ("abcdef", {"done": 3, "new": 1, "left": 0}))


class Files(unittest.TestCase):
    def test_case_name(self):
        self.assertEqual(case_name("drcik/test/task_1"), "test_task_1")
        self.assertEqual(case_name("worldreasoner/benchmark/polymarket_0x03f39d85204b2480747e2d199bc38b72"),
                         "benchmark_polymarket_0x03f39d85204b")
        self.assertEqual(case_name("worldreasoner/benchmark/q_tech_20260105_005_62e29e9b"), "benchmark_q_tech_20260105_005_62e29e9b")

    def test_prune_keeps_zeros(self):
        self.assertEqual(prune({"a": 0, "b": {}, "c": {"d": None, "e": []}, "f": {"g": 1}}), {"a": 0, "f": {"g": 1}})

    def test_readable_is_json_with_short_parts_on_a_line(self):
        obj = {"timeline": [["2025-07-26", "Yes", 0.7, False]] * 9, "text": "x" * 300, "none": None}
        text = readable(obj)
        self.assertEqual(json.loads(text), obj)
        self.assertIn('  ["2025-07-26", "Yes", 0.7, false],', text.split("\n"))


if __name__ == "__main__":
    unittest.main()
