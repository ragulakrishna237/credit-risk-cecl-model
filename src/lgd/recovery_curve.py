"""Marginal recovery curve → discounted, cost-netted LGD.

Incomplete cohorts (observed=0 in the tail) are filled from the completed
cohorts' remaining recovery share, not from a silent zero — zeros would
overstate LGD on exactly the recent vintages CECL cares about.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _completed_curve(recoveries: pd.DataFrame) -> pd.DataFrame:
    done = recoveries.loc[recoveries["observed"] == 1]
    # Loans whose last observed month is the full horizon.
    last = done.groupby("loan_id")["months_since_charge_off"].max()
    horizon = int(recoveries["months_since_charge_off"].max())
    complete_ids = last[last >= horizon].index
    complete = recoveries.loc[recoveries["loan_id"].isin(complete_ids)]
    if complete.empty:
        complete = done
    grp = complete.groupby("months_since_charge_off", as_index=False).agg(
        mean_recovery=("marginal_recovery", "mean"),
        mean_cost=("collection_cost", "mean"),
        mean_balance=("charge_off_balance", "mean"),
    )
    return grp


def marginal_recovery_curve(recoveries: pd.DataFrame) -> pd.DataFrame:
    """Observed means, tail-extrapolated from completed cohorts."""
    horizon = int(recoveries["months_since_charge_off"].max())
    completed = _completed_curve(recoveries)
    completed = completed.set_index("months_since_charge_off")
    rows = []
    for m in range(1, horizon + 1):
        chunk = recoveries.loc[
            (recoveries["months_since_charge_off"] == m) & (recoveries["observed"] == 1)
        ]
        if len(chunk) >= 5:
            rec = float(chunk["marginal_recovery"].mean())
            cost = float(chunk["collection_cost"].mean())
            bal = float(chunk["charge_off_balance"].mean())
            source = "observed"
        else:
            rec = float(completed.loc[m, "mean_recovery"]) if m in completed.index else 0.0
            cost = float(completed.loc[m, "mean_cost"]) if m in completed.index else 0.0
            bal = float(completed.loc[m, "mean_balance"]) if m in completed.index else np.nan
            source = "tail_extrapolated"
        rows.append(
            {
                "months_since_charge_off": m,
                "marginal_recovery": rec,
                "collection_cost": cost,
                "charge_off_balance": bal,
                "source": source,
            }
        )
    return pd.DataFrame(rows)


def lgd_from_curve(
    curve: pd.DataFrame,
    discount_monthly: float | None = None,
) -> dict:
    """LGD = 1 − PV(recoveries − costs) / charge-off balance."""
    if discount_monthly is None:
        discount_monthly = 0.08 / 12
    bal = float(curve["charge_off_balance"].replace(0, np.nan).mean())
    pv = 0.0
    for rec in curve.itertuples(index=False):
        net = rec.marginal_recovery - rec.collection_cost
        pv += net / (1.0 + discount_monthly) ** rec.months_since_charge_off
    recovery_rate = pv / bal if bal else 0.0
    lgd = float(np.clip(1.0 - recovery_rate, 0.05, 0.98))
    return {
        "lgd": lgd,
        "pv_net_recovery": pv,
        "charge_off_balance": bal,
        "recovery_rate": recovery_rate,
        "discount_monthly": discount_monthly,
    }


def lgd_by_segment(recoveries: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for seg, chunk in recoveries.groupby("segment"):
        curve = marginal_recovery_curve(chunk)
        stats = lgd_from_curve(curve, discount_monthly=float(chunk["discount_monthly"].iloc[0]))
        stats["segment"] = seg
        rows.append(stats)
    # Portfolio-level curve too.
    port = lgd_from_curve(marginal_recovery_curve(recoveries))
    port["segment"] = "portfolio"
    rows.append(port)
    return pd.DataFrame(rows)
