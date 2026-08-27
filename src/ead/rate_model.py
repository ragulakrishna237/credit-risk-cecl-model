"""EAD as a rate: exposure / current_balance.

Output is a bounded rate, never a dollar figure. Dollars live on the
balance column; this module refuses to return them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from src.survival.discrete_hazard import add_horizon

RATE_FLOOR = 0.05
RATE_CEILING = 1.50


class EADRateResult:
    def __init__(self, result, bound: tuple[float, float]):
        self.result = result
        self.bound = bound

    def predict_rate(self, frame: pd.DataFrame) -> np.ndarray:
        work = add_horizon(frame)
        raw = np.asarray(self.result.predict(work), dtype=float)
        return np.clip(raw, self.bound[0], self.bound[1])


def observed_ead_rate(panel: pd.DataFrame) -> pd.Series:
    bal = panel["current_balance"].replace(0, np.nan)
    rate = panel["exposure"] / bal
    return rate.clip(lower=RATE_FLOOR, upper=RATE_CEILING)


def fit_ead_rate_model(panel: pd.DataFrame) -> EADRateResult:
    work = add_horizon(panel).copy()
    work["ead_rate"] = observed_ead_rate(work)
    work = work.dropna(subset=["ead_rate", "utilization", "payment_to_balance"])
    formula = "ead_rate ~ utilization + payment_to_balance + C(loan_status) + C(horizon) + C(product_type)"
    result = smf.ols(formula, data=work).fit()
    return EADRateResult(result, bound=(RATE_FLOOR, RATE_CEILING))


def assert_rate_not_dollars(values: np.ndarray) -> None:
    values = np.asarray(values, dtype=float)
    if np.nanmax(values) > RATE_CEILING + 1e-6:
        raise AssertionError(
            f"EAD looks like a dollar figure (max={np.nanmax(values)}). "
            "EAD must always be a rate — stop and ask before returning dollars."
        )
    if np.nanmin(values) < 0:
        raise AssertionError("EAD rate is negative")
