"""What people expected, as outside sources recorded it: market prices and official forecasts.

The releases say what happened, hardly ever what was expected. These modules fetch that from public
records into data_raw/expectations/ (stage questions, step expectations; or the script below) and read
it back for the rules of stage reference. Nothing here is generated, and no case is changed.

    polymarket.py   the events matched to a case (matches.py) and the daily prices of their outcomes
    kalshi.py       the monthly markets on US data: CPI, core CPI, payrolls, unemployment, Fed funds, gasoline
    official.py     the EIA's Short-Term Energy Outlook, the Cleveland Fed's inflation nowcast
    matches.py      which market is about which question: experiments/configs/market_matches/<dataset>.yaml,
                    proposed by ``propose``, confirmed by hand
    survival.py     P(value at least x) from a ladder of "above x" markets

    python -m dataset_creation.stages.questions.match_markets --help    # fetch the records; propose and review matches
"""

from utils.paths import RAW_ROOT

ROOT = RAW_ROOT / "expectations"


def check_fetched(dataset: str) -> None:
    """Raises when the folder of the records is not there: without it every case that needs one would
    silently stay open."""
    if not ROOT.is_dir():
        raise FileNotFoundError(f"{ROOT} missing: the outside records the cases of {dataset} need (market prices, forecasts). "
                                "Set CAF_RAW_ROOT to the folder stage questions fetched them into, or run stage 'questions'")
