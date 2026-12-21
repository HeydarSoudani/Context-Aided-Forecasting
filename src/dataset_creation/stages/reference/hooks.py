"""What a dataset can change in stage reference: an optional module ``datasets/<name>/reference.py``.

Each of these, when the module defines it, replaces the default below:

    USE_CORPUS             False: no forecast-news candidates (the dataset selects none)
    latest_date(case, cfg) the last date a candidate document may have (default: T1 - buffer_days)
    fixed_t0(case)         a T0 the dataset sets (default None: chosen by the document counts)
    decide(case, cfg, dates) y_hat and T0 from the dataset's own data, with no LLM (default None: the
                           LLM path). Returns None (the LLM path takes the case), {"reason", "info"}
                           (excluded) or {"best", "info"} (y_hat as an expectation with its "t0")
    framing(case)          how the question is put to the LLM: (answer_type, options, note)
    outcome(case, cfg)     y in the form y_hat is compared with (default: the answer as it is)

On the LLM path only ``outcome`` sees y, and only step deviation calls it. ``decide`` may see y: it
picks, among the expectations the data records (WorldReasoner: the market's favourite each day), a
day the prevailing expectation was not y.
"""

from datetime import date, timedelta
from types import ModuleType

from dataset_creation import registry
from dataset_creation.schema import Case


def shift(day: str, days: int) -> str:
    return (date.fromisoformat(day) + timedelta(days=days)).isoformat()


class Hooks:
    USE_CORPUS = True

    def __init__(self, module: ModuleType | None):
        self.module = module
        if module is not None:
            for name in ("USE_CORPUS", "latest_date", "fixed_t0", "decide", "framing", "outcome"):
                if hasattr(module, name):
                    setattr(self, name, getattr(module, name))

    @classmethod
    def of(cls, dataset: str) -> "Hooks":
        return cls(registry.step(dataset, "reference"))

    @staticmethod
    def latest_date(case: Case, cfg: dict) -> str | None:
        return shift(case.t1, -int(cfg["buffer_days"])) if case.t1 else None

    @staticmethod
    def fixed_t0(case: Case) -> str | None:
        return None

    @staticmethod
    def decide(case: Case, cfg: dict, dates: list[str]) -> dict | None:
        return None

    @staticmethod
    def framing(case: Case) -> tuple[str, list[str], str]:
        return case.answer_type, list(case.options), ""

    @staticmethod
    def outcome(case: Case, cfg: dict) -> str:
        return case.answer
