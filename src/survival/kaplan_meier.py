"""Kaplan–Meier / life-table baseline hazard by months-on-book × segment.

Cause-specific: default treats prepay and attrition as censoring, and
symmetrically for the other two exits. The discrete hazard at MOB t is

    h(t) = events(t) / at_risk(t)

where at-risk is the number of loans that still have a row at t (they
have not previously exited). That is also the intercept-only MLE of a
logit hazard, which is why the zero-covariate GLM must reproduce this
exactly.
"""

from __future__ import annotations

import pandas as pd

CAUSES = ("default", "prepay", "attrition")
FLAG = {c: f"flag_{c}" for c in CAUSES}


def at_risk_table(panel: pd.DataFrame) -> pd.DataFrame:
    return (
        panel.groupby(["segment", "mob"], as_index=False)
        .agg(
            at_risk=("loan_id", "nunique"),
            defaults=("flag_default", "sum"),
            prepays=("flag_prepay", "sum"),
            attritions=("flag_attrition", "sum"),
        )
        .sort_values(["segment", "mob"])
        .reset_index(drop=True)
    )


def kaplan_meier_hazards(panel: pd.DataFrame) -> pd.DataFrame:
    """Life-table cause-specific hazards + survival through each MOB."""
    tbl = at_risk_table(panel)
    tbl["h_default"] = tbl["defaults"] / tbl["at_risk"].clip(lower=1)
    tbl["h_prepay"] = tbl["prepays"] / tbl["at_risk"].clip(lower=1)
    tbl["h_attrition"] = tbl["attritions"] / tbl["at_risk"].clip(lower=1)
    tbl["h_exit"] = tbl["h_default"] + tbl["h_prepay"] + tbl["h_attrition"]

    parts = []
    for seg, chunk in tbl.groupby("segment", sort=False):
        chunk = chunk.sort_values("mob").copy()
        # S_t = P(still on book at the *start* of MOB t)
        survive = (1.0 - chunk["h_exit"]).shift(1, fill_value=1.0)
        chunk["survival_to_mob"] = survive.cumprod()
        # Product-limit survival *after* the MOB's exits (for plots).
        chunk["survival_through_mob"] = (1.0 - chunk["h_exit"]).cumprod()
        parts.append(chunk)
    return pd.concat(parts, ignore_index=True)
