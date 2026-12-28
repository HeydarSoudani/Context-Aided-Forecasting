"""What people expected, as outside sources recorded it: market prices and official forecasts.

The releases say what happened, hardly ever what was expected. These modules fetch that from public
records into data_raw/expectations/ (stage source, step expectations; or this module alone) and read
it back for the rules of stage reference. Nothing here is generated, and no case is changed.

    polymarket.py   the events matched to a case (matches.py) and the daily prices of their outcomes
    kalshi.py       the monthly markets on US data: CPI, core CPI, payrolls, unemployment, Fed funds, gasoline
    official.py     the EIA's Short-Term Energy Outlook, the Cleveland Fed's inflation nowcast
    guidance.py     companies' own revenue guidance, quoted from the merged corpus (nothing fetched)
    matches.py      which market is about which question: experiments/configs/market_matches/<dataset>.yaml,
                    proposed by ``propose``, confirmed by hand
    survival.py     P(value at least x) from a ladder of "above x" markets

    python -m dataset_creation.expectations fetch                    # what is missing (needs internet)
    python -m dataset_creation.expectations propose --dataset openforesight   # look for new matches
    python -m dataset_creation.expectations review --dataset openforesight    # the matches, to confirm by hand
"""

from utils.paths import RAW_ROOT

ROOT = RAW_ROOT / "expectations"


def check_fetched(dataset: str) -> None:
    """Raises when the folder of the records is not there: without it every case that needs one would
    silently stay open."""
    if not ROOT.is_dir():
        raise FileNotFoundError(f"{ROOT} missing: the outside records the cases of {dataset} need (market prices, forecasts). "
                                "Set CAF_RAW_ROOT to the folder stage source fetched them into, or run stage 'source'")
