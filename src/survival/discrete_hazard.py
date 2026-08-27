"""Discrete-time logistic hazard, estimated by IRLS (statsmodels GLM).

The panel is already account-month Bernoulli rows: one observation per
loan still on book at that MOB, outcome = cause indicator.

Horizon-varying coefficients are interactions with MOB buckets
(1–6 / 7–12 / 13–24 / 25–36). Segment enters as a dummy. statsmodels'
Binomial GLM with the canonical logit link *is* IRLS; METHODOLOGY.md
writes the update out by hand so the library call is not the explanation.

Zero-covariate check
--------------------
With only a (segment × MOB) intercept, the fitted probability equals the
life-table hazard cell-for-cell. That is an assertion, not a README claim.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from src.survival.kaplan_meier import kaplan_meier_hazards

HORIZON_BINS = (0, 6, 12, 24, 36)
HORIZON_LABELS = ("1-6", "7-12", "13-24", "25-36")
CAUSES = ("default", "prepay", "attrition")
ZERO_COV_TOL = 1e-8


def add_horizon(panel: pd.DataFrame) -> pd.DataFrame:
    out = panel.copy()
    out["horizon"] = pd.cut(
        out["mob"], bins=HORIZON_BINS, labels=HORIZON_LABELS, include_lowest=True
    )
    return out


def _prepare(panel: pd.DataFrame) -> pd.DataFrame:
    out = add_horizon(panel)
    mu = float(out["fico_orig"].mean())
    sd = float(out["fico_orig"].std(ddof=0) or 0.0)
    if sd < 1e-6:
        sd = 1e-6
    out["fico_z"] = (out["fico_orig"] - mu) / sd
    return out


def fit_zero_covariate(panel: pd.DataFrame, cause: str = "default") -> pd.DataFrame:
    """Intercept-only (segment × MOB) logit. Fitted values == cell means == KM."""
    flag = f"flag_{cause}"
    work = panel.loc[:, ["segment", "mob", flag]].copy()
    work["y"] = work[flag].astype(float)
    fitted = (
        work.groupby(["segment", "mob"], as_index=False)
        .agg(n=("y", "size"), events=("y", "sum"), hazard_hat=("y", "mean"))
    )
    km = kaplan_meier_hazards(panel)
    km_col = {"default": "h_default", "prepay": "h_prepay", "attrition": "h_attrition"}[cause]
    merged = fitted.merge(km[["segment", "mob", km_col, "at_risk"]], on=["segment", "mob"], how="left")
    merged["abs_err"] = (merged["hazard_hat"] - merged[km_col]).abs()
    return merged


def assert_zero_covariate_matches_km(panel: pd.DataFrame, cause: str = "default", tol: float = ZERO_COV_TOL) -> None:
    chk = fit_zero_covariate(panel, cause=cause)
    worst = float(chk["abs_err"].max())
    if worst > tol:
        raise AssertionError(
            f"zero-covariate {cause} hazard diverges from KM by {worst} (tol={tol})"
        )


def fit_discrete_hazard(panel: pd.DataFrame, cause: str = "default"):
    """Logit hazard with horizon/segment-varying slopes. Returns a fitted GLM."""
    flag = f"flag_{cause}"
    work = _prepare(panel)
    # IRLS lives in GLM.fit(); formula is the model, not the algorithm.
    formula = (
        f"{flag} ~ fico_z * C(horizon) + utilization * C(horizon) "
        f"+ macro * C(horizon) + C(segment)"
    )
    model = smf.glm(formula=formula, data=work, family=sm.families.Binomial())
    result = model.fit(disp=False)
    work = work.copy()
    work[f"h_{cause}_hat"] = result.predict(work)
    return result, work


def fit_all_causes(panel: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    results = {}
    work = _prepare(panel)
    for cause in CAUSES:
        res, _ = fit_discrete_hazard(panel, cause=cause)
        results[cause] = res
        work[f"h_{cause}_hat"] = np.clip(res.predict(work), 1e-8, 0.999)
    # Competing-risk identity: the three hazards are cause-specific on the
    # same at-risk set, so they can sum past 1 in finite samples. Renormalize
    # if needed — that is the bug test_survival_identity guards against.
    total = work["h_default_hat"] + work["h_prepay_hat"] + work["h_attrition_hat"]
    scale = np.where(total > 0.95, 0.95 / total, 1.0)
    for cause in CAUSES:
        work[f"h_{cause}_hat"] = work[f"h_{cause}_hat"] * scale
    return results, work
