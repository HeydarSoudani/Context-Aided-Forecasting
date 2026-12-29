"""Offline tests of the questions drawn from Polymarket: the rules, the draw, the cases, the sources. No LLM, no network.

    python -m unittest discover tests
"""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dataset_creation import registry  # noqa: E402
from dataset_creation.datasets.polymarket import draw, events, questions, reference  # noqa: E402
from dataset_creation.pipeline import paths, runner  # noqa: E402
from dataset_creation.schema import Case  # noqa: E402
from dataset_creation.external.expectations import matches  # noqa: E402
from dataset_creation.stages.reference import markets, select  # noqa: E402
from dataset_creation.stages.questions import check, load, run_all, taken  # noqa: E402
from dataset_creation.windows import Days  # noqa: E402
from utils.io import write_jsonl  # noqa: E402
from utils.normalize import shift  # noqa: E402

CFG = {"min_gap_days": 2, "days_before": 120}
CLOSED = "2026-01-31"


def market(question, last=("1", "0"), names='["Yes", "No"]', item="", volume=20000):
    return {"question": question, "outcomes": names, "clobTokenIds": '["t1", "t2"]', "outcomePrices": str(list(last)).replace("'", '"'),
            "groupItemTitle": item, "volume": volume, "conditionId": f"0x{question}", "description": "How it resolves."}


def raw(id_="1", title="Will Bravo resign?", markets=None, start="2026-01-01", closed=CLOSED, tags=("politics",), neg=False, volume=20000):
    return {"id": id_, "slug": f"s{id_}", "title": title, "description": "D", "startDate": start, "closedTime": closed, "endDate": closed,
            "volume": volume, "negRisk": neg, "tags": [{"slug": t} for t in tags], "markets": markets or [market(title)]}


def several(*won, neg=True):
    return raw(title="Who wins?", neg=neg, markets=[market(f"Will {n} win?", ("1", "0") if n in won else ("0", "1"), item=n) for n in "ABC"])


def yes(price, days=20):
    """Prices of a yes/no event: ``price`` for yes on every day, up to the day it closed."""
    ds = [shift(CLOSED, -i) for i in range(days, -1, -1)]
    return {"Yes": [[d, price] for d in ds], "No": [[d, round(1 - price, 6)] for d in ds]}


class Rules(unittest.TestCase):
    def why(self, event):
        return events.reject(events.slim_event(event))

    def test_what_can_be_a_question(self):
        self.assertIsNone(self.why(raw()))
        self.assertIsNone(self.why(several("B")))
        self.assertIsNone(self.why(raw(title="A vs. B", markets=[market("A vs. B", names='["A", "B"]'), market("A vs. B: O/U 1.5", names='["Over", "Under"]')])))

    def test_what_cannot(self):
        for reason, event in {
            "open_a_week_or_less": raw(start="2026-01-24"), "little_traded": raw(volume=9999),
            "outcomes_not_exclusive": several("A", neg=False), "no_single_winner": several("A", "B"),
        }.items():
            self.assertEqual(self.why(event), reason)
        self.assertEqual(self.why(several()), "no_single_winner")
        self.assertEqual(self.why(raw(markets=[market("Q", ("0.5", "0.5"))])), "no_single_winner")

    def test_category(self):
        self.assertEqual(events.category(["politics", "world", "geopolitics"]), "geopolitics")
        self.assertEqual(events.category(["nothing"]), "other")


class Missed(unittest.TestCase):
    def missed(self, prices, event=None):
        return draw.missed(events.slim_event(event or raw()), prices, CFG)

    def test_wrong_or_not(self):   # y is Yes
        self.assertTrue(self.missed(yes(0.2))[0])
        self.assertEqual(self.missed(yes(0.8)), (False, {"why": "no_clear_wrong_favourite"}))
        self.assertEqual(self.missed(yes(0.2, days=5))[1], {"why": "few_days_with_prices"})
        late = yes(0.8)
        late["Yes"][-1][1], late["No"][-1][1] = 0.1, 0.9   # within the gap before it closed
        self.assertFalse(self.missed(late)[0])

    def test_a_weak_favourite_does_not_count(self):
        days = [shift(CLOSED, -i) for i in range(20, -1, -1)]
        prices = {o: [[d, p] for d in days] for o, p in (("A", 0.4), ("B", 0.35), ("C", 0.25))}
        self.assertEqual(self.missed(prices, several("B"))[1], {"why": "no_clear_wrong_favourite"})
        prices["A"][3][1], prices["B"][3][1], prices["C"][3][1] = 0.6, 0.38, 0.02   # one day with a clear one, y higher than on the others
        found, seen = self.missed(prices, several("B"))
        self.assertEqual((found, seen["day"], seen["wrong_days"]), (True, days[3], 1))

    def test_the_day_is_the_t0_of_stage_reference(self):
        prices = yes(0.4)
        prices["Yes"][5][1], prices["No"][5][1] = 0.1, 0.9
        self.same_day(prices, 0.9)

    def test_the_outcome_is_known_before_the_market_closes(self):
        prices = yes(0.2)
        for i in range(-6, 0):   # known six days before it closed
            prices["Yes"][i][1], prices["No"][i][1] = 0.995, 0.005
        day = self.same_day(prices, 0.8)
        self.assertEqual(day, shift(CLOSED, -8))   # the price settled on the day after it was known, and two days of gap

    def same_day(self, prices, price):
        found, seen = self.missed(prices)
        case = Case("polymarket/events/1", "polymarket", "events", "q", "Yes", "binary", ["Yes", "No"], t1=CLOSED,
                    meta={"category": "politics", "market": {"slug": "s", "one_market": True, "prices": prices}})
        day, _, _ = select.pick(reference.rules(case, CFG, {}), "Yes", "Yes", "binary", ["Yes", "No"], reference.known(case), CFG, earliest=shift(CLOSED, -120))
        self.assertEqual((found, seen["day"], seen["price"]), (True, day.date, price))
        return day.date


class Settled(unittest.TestCase):
    def test_the_day_before_the_price_stays_up(self):
        series = [["2026-01-01", 0.96], ["2026-01-02", 0.5], ["2026-01-03", 0.96], ["2026-01-04", 0.995], ["2026-01-05", 1.0]]
        self.assertEqual([markets.settled(series, level) for level in (0.95, 0.99)], ["2026-01-02", "2026-01-03"])
        self.assertIsNone(markets.settled(series[:2], 0.95))
        self.assertIsNone(markets.settled([], 0.95))

    def test_never_after_it_closed(self):
        self.assertEqual(markets.known_of({"Yes": [["2026-02-03", 1.0]]}, "Yes", CLOSED), CLOSED)
        self.assertEqual(markets.known_of({}, "Yes", CLOSED), CLOSED)


class Draw(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        for module in (draw, events):
            p = mock.patch.object(module, "RAW", Path(folder.name))
            p.start()
            self.addCleanup(p.stop)
        # 60 sports events, 12 of politics, 12 weekly ones of crypto; of each, every third with a wrong crowd
        rows = [(f"s{i}", f"Team{chr(65 + i % 26)}{chr(65 + i // 26)} wins?", "sports") for i in range(60)]
        rows += [(f"p{i}", f"Will {chr(65 + i)}x resign?", "politics") for i in range(12)]
        rows += [(f"c{i}", f"Bitcoin above {i}k on January {i + 1}?", "crypto") for i in range(12)]
        self.events = [events.slim_event(raw(i, t, tags=(c,))) for i, t, c in rows]
        self.fetch = mock.patch.object(draw, "fetch_prices", side_effect=lambda client, e: yes(0.2 if int(e["id"][1:]) % 3 == 0 else 0.8)).start()
        self.addCleanup(mock.patch.stopall)

    def go(self, n, taken=frozenset()):
        return draw.draw(self.events, n, set(taken), CFG, lambda text: None)

    def test_no_category_dominates(self):
        self.assertEqual(self.go(12)["categories"], {"politics": 4, "crypto": 4, "sports": 4})

    def test_batches_give_the_questions_of_one_run(self):
        self.go(3), self.go(0), self.go(5)
        batches = [r["event"]["id"] for r in draw.drawn()]
        (draw.RAW / "drawn.jsonl").unlink()
        self.go(8)
        self.assertEqual([r["event"]["id"] for r in draw.drawn()], batches)
        self.assertEqual(len(set(batches)), 8)

    def test_questions_of_other_datasets_are_not_drawn(self):
        found = self.go(200, taken={"p0", "0xWill Bx resign?"})   # an event and a market
        self.assertEqual((found["in_another_dataset"], found["new"]), (2, 27))   # of 84, a third with a wrong crowd; p0 was one of them
        self.assertFalse({"p0", "p1"} & {r["event"]["id"] for r in draw.drawn()})

    def test_prices_that_were_not_read_are_asked_again(self):
        self.fetch.side_effect = lambda client, e: None
        self.assertEqual((self.go(1)["new"], self.go(1)["prices_not_read"]), (0, 84))

    def test_cases(self):
        self.go(6)
        cases, docs = questions.load({})
        load.consistent(cases, docs)
        self.assertEqual(check.split_valid(cases)[1], [])
        for c in cases:
            self.assertTrue(any(e.wrong for e in reference.rules(c, CFG, {}).expectations))


class Matches(unittest.TestCase):
    def test_accepting_what_is_suggested(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(matches, "FOLDER", Path(folder)):
            self.addCleanup(matches.load.cache_clear)
            matches.save("reform", [{"case": c, "confirmed": given, **more} for c, given, more in (
                ("a", None, {"suggested": True}), ("b", None, {"suggested": False}), ("c", None, {}), ("d", False, {"suggested": True}))])
            self.assertEqual(matches.accept("reform"), (1, 1))
            self.assertEqual({c: m["confirmed"] for c, m in matches.load("reform").items()}, {"a": True, "b": False, "c": None, "d": False})


class Origins(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        p = mock.patch.object(paths, "BUILD_ROOT", Path(folder.name))
        p.start()
        self.addCleanup(p.stop)

    def cases(self, dataset, *qids):
        write_jsonl(paths.DatasetPaths(dataset).stage_file("questions"), [Case(f"{dataset}/{q}", dataset, "s", "q", "a", meta={"qid": q}).to_dict() for q in qids])

    def test_the_stages_after_questions_take_what_has_cases(self):
        existing = registry.SOURCES["existing_datasets"]
        self.assertEqual(paths.with_cases(), existing)
        self.cases("polymarket", "1")
        self.assertEqual(paths.with_cases(), ("polymarket",))
        self.assertEqual(paths.without_cases(), ())
        self.cases("reform", "1")
        self.assertEqual(paths.with_cases(), ("reform", "polymarket"))
        self.assertEqual(paths.without_cases(), tuple(d for d in existing if d != "reform"))

    def test_the_ids_of_the_other_datasets(self):
        found = {"openforesight": {"a": {"event": 5, "confirmed": None}, "b": {"event": "6", "confirmed": False}, "c": {"event": "8", "confirmed": True}}}
        with mock.patch.object(matches, "load", lambda dataset: found.get(dataset, {})):
            self.cases("worldreasoner", "polymarket_0xab", "polymarket_event_12", "news_3")
            self.assertEqual(taken(), ({"0xab", "12", "5", "8"}, ["forecast_dojo"]))
            self.cases("forecast_dojo", "7")
            self.assertEqual(taken(), ({"0xab", "12", "7", "5", "8"}, []))

    def test_without_the_existing_datasets_nothing_is_drawn(self):
        ctx = runner.context("polymarket", "questions", ROOT / "experiments/configs/build_dataset.yaml", overrides=Days().overrides())
        run = runner.Run("questions", ROOT / "experiments/configs/build_dataset.yaml", {"polymarket": ctx}, "polymarket", 5)
        with mock.patch.object(runner.console, "say"), mock.patch.object(runner.console, "table"), mock.patch.object(events, "retrieve") as listing:
            run_all(run)
        listing.assert_not_called()
        self.assertIn("run stage questions for the existing datasets first", run.failed["polymarket"])

    def test_a_drawn_question_gets_articles(self):
        cfg = runner.context("polymarket", "questions", ROOT / "experiments/configs/build_dataset.yaml", overrides=Days().overrides()).cfg
        self.assertFalse(cfg["articles"]["skip_never_wrong"])
        self.assertEqual(len(cfg["period"]), 2)


if __name__ == "__main__":
    unittest.main()
