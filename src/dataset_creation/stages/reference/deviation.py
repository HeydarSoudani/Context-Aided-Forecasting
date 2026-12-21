"""Stage reference, step 5, deviation: does y differ from y_hat? The only step that sees y.

y comes in the form y_hat is compared in (``hooks.outcome``, then ``choose.normalize``):

  binary, mcq, range, time_series (an option)   deviation when the options differ: "y != y_hat"
  entity                                         when the names differ (accents, case, punctuation
                                                 aside) and, with ``entity_judge``, the LLM says they
                                                 are not the same entity: "y != y_hat"
  numeric                                        when |y - y_hat| / |y_hat| > ``min_surprise`` (null:
                                                 any difference): "y - y_hat = +12 (+8.5%)"
  timeframe                                      when the dates are more than ``timeframe_tolerance_days``
                                                 apart: "+9 days"

Returns (deviation text or None when none, reason when y cannot be compared).
"""

from datetime import date

from dataset_creation.stages.reference import choose


def compare(y: str | None, y_hat: str, answer_type: str, cfg: dict, same_entity=None) -> tuple[str | None, str | None]:
    if y is None:
        return None, "answer_not_comparable"
    if answer_type in choose.OPTION_TYPES:
        return ("y != y_hat" if y != y_hat else None), None
    if answer_type == "entity":
        if choose.name_key(y) == choose.name_key(y_hat):
            return None, None
        if same_entity is not None and same_entity(y, y_hat):
            return None, None
        return "y != y_hat", None
    if answer_type == "numeric":
        a, b = float(y), float(y_hat)
        if a == b:
            return None, None
        rel = abs(a - b) / abs(b) if b else float("inf")
        limit = cfg.get("min_surprise")
        if limit is not None and rel <= float(limit):
            return None, None
        return f"y - y_hat = {a - b:+g}" + (f" ({(a - b) / abs(b):+.1%})" if b else ""), None
    if answer_type == "timeframe":
        days = (date.fromisoformat(y) - date.fromisoformat(y_hat)).days
        if abs(days) <= int(cfg.get("timeframe_tolerance_days", 0)):
            return None, None
        return f"{days:+d} days", None
    return None, "answer_not_comparable"
