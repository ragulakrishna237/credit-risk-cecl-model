"""CECL identity: LGD × Σ_T S_T · PD_T · EAD_T

S_T  = competing-risk survival to the *start* of month T
       = Π_{k<T} (1 − h_default_k − h_prepay_k − h_attrition_k)
PD_T = cause-specific default hazard at T (not a cumulative PD)
EAD_T = exposure / current_balance, a rate
LGD  = discounted, cost-netted loss given default

Dropping prepay from S_T is a named mistake: it overstates lifetime EL on
the fast-payoff, high-FICO segments. The three hazards are kept separate
on purpose.

The assembled number is an expected-loss *rate* on current balance. EAD
is never converted back into dollars inside this module.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.ead.rate_model import EADRateResult, assert_rate_not_dollars


def competing_risk_survival(h_default: np.ndarray, h_prepay: np.ndarray, h_attrition: np.ndarray) -> np.ndarray:
    """Survival to the start of each period. Length matches the hazard vectors."""
    h_d = np.asarray(h_default, dtype=float)
    h_p = np.asarray(h_prepay, dtype=float)
    h_a = np.asarray(h_attrition, dtype=float)
    h_exit = np.clip(h_d + h_p + h_a, 0.0, 0.999)
    survive_step = 1.0 - h_exit
    # S_1 = 1; S_t = Π_{k<t} (1-h_k)
    survival = np.ones_like(h_exit)
    survival[1:] = np.cumprod(survive_step[:-1])
    return survival


def term_identity(
    survival: np.ndarray,
    pd_hazard: np.ndarray,
    ead_rate: np.ndarray,
    lgd: float,
) -> tuple[float, np.ndarray]:
    """LGD × Σ S_T · PD_T · EAD_T and the per-T contributions."""
    ead_rate = np.asarray(ead_rate, dtype=float)
    assert_rate_not_dollars(ead_rate)
    density = survival * np.asarray(pd_hazard, dtype=float)
    contrib = lgd * density * ead_rate
    return float(contrib.sum()), contrib


def assert_density_bounds(survival: np.ndarray, pd_hazard: np.ndarray) -> None:
    """S_T × PD_T never exceeds 1, and the cumulative default CIF never exceeds 1.

    This is the hazards-sum-past-1 bug: if someone treats PD_T as a
    cumulative PD while also multiplying by survival, the product walks
    past 1 and CECL prints a 120% lifetime default rate.
    """
    term = np.asarray(survival, dtype=float) * np.asarray(pd_hazard, dtype=float)
    if np.any(term > 1.0 + 1e-9):
        raise AssertionError(f"S_T × PD_T exceeds 1 (max={term.max()})")
    if term.sum() > 1.0 + 1e-8:
        raise AssertionError(f"Σ S_T·PD_T exceeds 1 (sum={term.sum()})")
    if np.any(term < -1e-12):
        raise AssertionError("negative default density")


def curve_for_segment(
    scored: pd.DataFrame,
    segment: str,
    ead_model: EADRateResult,
    lgd: float,
) -> pd.DataFrame:
    chunk = scored.loc[scored["segment"] == segment].copy()
    by_mob = (
        chunk.groupby("mob", as_index=False)
        .agg(
            h_default=("h_default_hat", "mean"),
            h_prepay=("h_prepay_hat", "mean"),
            h_attrition=("h_attrition_hat", "mean"),
            utilization=("utilization", "mean"),
            payment_to_balance=("payment_to_balance", "mean"),
        )
        .sort_values("mob")
    )
    pred_frame = by_mob.copy()
    pred_frame["segment"] = segment
    pred_frame["loan_status"] = chunk["loan_status"].mode().iat[0] if len(chunk) else "current"
    pred_frame["product_type"] = chunk["product_type"].mode().iat[0] if len(chunk) else "installment"
    by_mob["ead_rate"] = ead_model.predict_rate(pred_frame)
    by_mob["survival"] = competing_risk_survival(
        by_mob["h_default"].to_numpy(),
        by_mob["h_prepay"].to_numpy(),
        by_mob["h_attrition"].to_numpy(),
    )
    assert_density_bounds(by_mob["survival"].to_numpy(), by_mob["h_default"].to_numpy())
    el, contrib = term_identity(
        by_mob["survival"].to_numpy(),
        by_mob["h_default"].to_numpy(),
        by_mob["ead_rate"].to_numpy(),
        lgd,
    )
    by_mob["el_contrib"] = contrib
    by_mob["el_rate"] = el
    by_mob["segment"] = segment
    by_mob["lgd"] = lgd
    return by_mob


def assemble_reserve(
    scored_by_scenario: dict[str, pd.DataFrame],
    ead_model: EADRateResult,
    lgd_by_segment: pd.DataFrame,
    weights: dict[str, float],
    segments: list[str] | None = None,
) -> pd.DataFrame:
    """One row per scenario × segment plus a weighted book-level reserve."""
    lgd_map = lgd_by_segment.set_index("segment")["lgd"].to_dict()
    port_lgd = float(lgd_map.get("portfolio", np.mean(list(lgd_map.values()))))
    rows = []
    for scenario, scored in scored_by_scenario.items():
        segs = segments or sorted(scored["segment"].unique())
        el_book = []
        n_book = []
        for seg in segs:
            lgd = float(lgd_map.get(seg, port_lgd))
            curve = curve_for_segment(scored, seg, ead_model, lgd)
            n = int((scored["segment"] == seg).sum())
            el = float(curve["el_rate"].iloc[0]) if len(curve) else 0.0
            rows.append(
                {
                    "scenario": scenario,
                    "segment": seg,
                    "weight": weights[scenario],
                    "el_rate": el,
                    "lgd": lgd,
                    "n_loan_months": n,
                }
            )
            el_book.append(el)
            n_book.append(n)
        # Segment mix by loan-month mass.
        mix = np.array(n_book, dtype=float)
        mix = mix / mix.sum() if mix.sum() else mix
        rows.append(
            {
                "scenario": scenario,
                "segment": "book",
                "weight": weights[scenario],
                "el_rate": float(np.dot(mix, np.array(el_book))),
                "lgd": port_lgd,
                "n_loan_months": int(sum(n_book)),
            }
        )
    table = pd.DataFrame(rows)
    book = table.loc[table["segment"] == "book"].copy()
    weighted = float((book["el_rate"] * book["weight"]).sum())
    table.attrs["weighted_reserve_rate"] = weighted
    return table


def reserve_waterfall(assembly: pd.DataFrame, path: Path | None = None) -> pd.DataFrame:
    """Waterfall: baseline EL, then incremental downside / stagflation, then weighted total."""
    book = assembly.loc[assembly["segment"] == "book"].set_index("scenario")
    baseline = float(book.loc["baseline", "el_rate"]) if "baseline" in book.index else 0.0
    steps = [{"step": "baseline", "el_rate": baseline, "delta": baseline}]
    running = baseline
    for name in ("downside", "stagflation"):
        if name not in book.index:
            continue
        value = float(book.loc[name, "el_rate"])
        steps.append({"step": name, "el_rate": value, "delta": value - baseline})
    weighted = float((book["el_rate"] * book["weight"]).sum())
    steps.append({"step": "weighted_reserve", "el_rate": weighted, "delta": weighted - running})
    out = pd.DataFrame(steps)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(path, index=False)
    return out
