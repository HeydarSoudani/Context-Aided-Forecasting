"""P(value >= x) from the prices of a ladder of "above <strike>" markets on one day."""

import math

SURE = 0.9   # a threshold past the last strike is decided only when that strike is (nearly) settled


class Survival:
    """``strikes``: {strike: P(value > strike)}. ``step``: the grid the published value is rounded to
    (0: not rounded). ``discrete``: the quantity itself lies on that grid (the unemployment rate), so
    "at least x" means "at least the first grid value from x on"; else the published value is a rounded
    one of a continuous quantity (CPI: "above 0.2%" is 0.25% or more). Linear between the strikes."""

    def __init__(self, strikes: dict[float, float], step: float = 0.0, discrete: bool = False):
        self.step, self.discrete = step, discrete
        self.points = []
        low = 1.0
        for k in sorted(strikes):          # P(above) cannot rise with the strike
            low = min(low, max(0.0, strikes[k]))
            self.points.append((k + step / 2, low))

    def at_least(self, x: float) -> float | None:
        """None: the strikes do not reach x and do not decide it."""
        if self.discrete:
            x = math.ceil(round(x / self.step, 6)) * self.step - self.step / 2
        pts = self.points
        if not pts:
            return None
        if x < pts[0][0] - 1e-9:
            return 1.0 if pts[0][1] >= SURE else None
        if x > pts[-1][0] + 1e-9:
            return 0.0 if pts[-1][1] <= 1 - SURE else None
        for (a, p), (b, q) in zip(pts, pts[1:]):
            if a - 1e-9 <= x <= b + 1e-9:
                return p + (q - p) * min(1.0, max(0.0, (x - a) / (b - a)))
        return pts[0][1]
