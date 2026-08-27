"""Synthetic loan-month panel with competing-risk exits.

One row per loan per month-on-book until the first of default, prepay, or
attrition. Exit flags are mutually exclusive by construction: at most one
of the three is 1 on a row, and a loan does not continue after an exit.

True generating hazards are the module-level ``TRUE_HAZARDS`` dict — the
point of synthetic data is that later phases can be checked against a
known answer. Nothing here is a real loan tape or a real cut-point.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_LOANS = 450
MAX_MOB = 36
ORIGINATION_START = datetime(2021, 1, 1)
ORIGINATION_END = datetime(2023, 12, 1)

# Documented true monthly cause-specific hazards at the seasoning peak (MOB 7),
# baseline macro. Seasoning and macro multiply these; see `_seasoning` / `_macro`.
TRUE_HAZARDS = {
    "prime": {
        "fico_lo": 720,
        "fico_hi": 850,
        "share": 0.40,
        "default": 0.0018,
        "prepay": 0.0280,
        "attrition": 0.0070,
    },
    "near_prime": {
        "fico_lo": 660,
        "fico_hi": 719,
        "share": 0.35,
        "default": 0.0048,
        "prepay": 0.0180,
        "attrition": 0.0100,
    },
    "subprime": {
        "fico_lo": 500,
        "fico_hi": 659,
        "share": 0.25,
        "default": 0.0120,
        "prepay": 0.0100,
        "attrition": 0.0120,
    },
}

SCENARIO_PATHS = {
    "baseline": 0.0,
    "downside": 0.85,
    "stagflation": 0.55,
}


def _seasoning(mob: np.ndarray) -> np.ndarray:
    """Hump peaked at MOB 7, elevated through MOB 12, then down to a floor."""
    mob = np.asarray(mob, dtype=float)
    hump = np.exp(-0.5 * ((mob - 7.0) / 4.0) ** 2)
    return 0.45 + 1.55 * hump


def _macro_level(scenario: str, mob: int, rs_window: int = 24) -> float:
    """Macro covariate. After the reasonable-and-supportable window, revert toward 0."""
    peak = SCENARIO_PATHS[scenario]
    if mob <= rs_window:
        return peak * min(1.0, mob / 8.0)
    # Reversion: exponential decay back to the long-run mean (0).
    return peak * np.exp(-(mob - rs_window) / 10.0)


def _draw_segment(rng: np.random.Generator, n: int) -> np.ndarray:
    names = list(TRUE_HAZARDS)
    p = np.array([TRUE_HAZARDS[s]["share"] for s in names], dtype=float)
    p = p / p.sum()
    return rng.choice(names, size=n, p=p)


def generate_panel(
    n_loans: int = N_LOANS,
    seed: int = SEED,
    scenario: str = "baseline",
    max_mob: int = MAX_MOB,
) -> pd.DataFrame:
    """Loan-month panel. ``scenario`` selects the macro path used in the hazards."""
    if scenario not in SCENARIO_PATHS:
        raise ValueError(scenario)
    rng = np.random.default_rng(seed)
    segments = _draw_segment(rng, n_loans)

    orig_span = (ORIGINATION_END - ORIGINATION_START).days
    orig_days = rng.integers(0, orig_span + 1, size=n_loans)
    orig_dates = np.array(
        [np.datetime64(ORIGINATION_START, "D") + np.timedelta64(int(d), "D") for d in orig_days]
    )

    fico_orig = np.empty(n_loans, dtype=int)
    for i, seg in enumerate(segments):
        spec = TRUE_HAZARDS[seg]
        fico_orig[i] = int(rng.integers(spec["fico_lo"], spec["fico_hi"] + 1))

    original_balance = rng.lognormal(mean=9.4, sigma=0.55, size=n_loans)
    original_balance = np.clip(original_balance, 2_000, 60_000)
    product = rng.choice(np.array(["installment", "revolving"]), size=n_loans, p=[0.7, 0.3])
    credit_limit = np.where(product == "revolving", original_balance * rng.uniform(1.1, 1.8, n_loans), original_balance)
    # Cross-sectional macro shock so macro is not a function of MOB alone
    # (a deterministic path is collinear with horizon dummies).
    macro_shock = rng.normal(0.0, 0.35, size=n_loans)

    rows: list[dict] = []
    for i in range(n_loans):
        seg = segments[i]
        spec = TRUE_HAZARDS[seg]
        bal = float(original_balance[i])
        util = float(np.clip(rng.beta(2.2, 3.5), 0.05, 0.98))
        fico = float(fico_orig[i])
        exited = False
        for mob in range(1, max_mob + 1):
            macro = _macro_level(scenario, mob) + float(macro_shock[i])
            season = float(_seasoning(np.array([mob]))[0])
            # Covariate tilts around the documented segment base.
            fico_tilt = np.exp(-0.004 * (fico - 0.5 * (spec["fico_lo"] + spec["fico_hi"])))
            util_tilt = np.exp(0.6 * (util - 0.45))
            macro_tilt = np.exp(0.9 * macro)

            h_d = spec["default"] * season * fico_tilt * util_tilt * macro_tilt
            h_p = spec["prepay"] * (0.70 + 0.30 * (fico / 800.0)) * (1.15 - 0.3 * macro)
            h_a = spec["attrition"] * (0.85 + 0.15 * util)
            total = h_d + h_p + h_a
            if total > 0.45:
                scale = 0.45 / total
                h_d, h_p, h_a = h_d * scale, h_p * scale, h_a * scale

            payment = bal * (0.028 if product[i] == "installment" else 0.02 + 0.03 * util)
            payment_to_balance = payment / max(bal, 1.0)
            # Exposure: installment ≈ remaining balance; revolving allows additional draw.
            if product[i] == "revolving":
                add_draw = (credit_limit[i] - bal) * 0.35 * util * (0.5 + 0.5 * macro)
                exposure = min(credit_limit[i], bal + add_draw)
            else:
                exposure = bal
            ead_rate_true = exposure / max(bal, 1.0)

            status = "current"
            if util > 0.85:
                status = "dq30"
            if util > 0.93:
                status = "dq60"

            fico_current = int(np.clip(fico + rng.normal(0, 8) - 15 * (status != "current"), 480, 850))

            u = float(rng.random())
            flag_d = flag_p = flag_a = 0
            if u < h_d:
                flag_d = 1
                exited = True
                status = "charge_off"
            elif u < h_d + h_p:
                flag_p = 1
                exited = True
                status = "prepaid"
            elif u < h_d + h_p + h_a:
                flag_a = 1
                exited = True
                status = "attrited"

            orig_ts = pd.Timestamp(orig_dates[i])
            vintage = f"{orig_ts.year}Q{(orig_ts.month - 1) // 3 + 1}"
            rows.append(
                {
                    "loan_id": i,
                    "origination_date": orig_dates[i],
                    "vintage": vintage,
                    "mob": mob,
                    "segment": seg,
                    "product_type": product[i],
                    "fico_orig": int(fico_orig[i]),
                    "fico_current": fico_current,
                    "utilization": round(util, 4),
                    "original_balance": round(float(original_balance[i]), 2),
                    "current_balance": round(bal, 2),
                    "credit_limit": round(float(credit_limit[i]), 2),
                    "exposure": round(float(exposure), 2),
                    "ead_rate_true": round(float(ead_rate_true), 6),
                    "payment": round(float(payment), 2),
                    "payment_to_balance": round(float(payment_to_balance), 6),
                    "loan_status": status,
                    "macro": round(float(macro), 6),
                    "macro_shock": round(float(macro_shock[i]), 6),
                    "scenario": scenario,
                    "flag_default": flag_d,
                    "flag_prepay": flag_p,
                    "flag_attrition": flag_a,
                    "h_default_true": h_d,
                    "h_prepay_true": h_p,
                    "h_attrition_true": h_a,
                }
            )
            if exited:
                break
            # Amortize / revolve the balance for the next month.
            if product[i] == "installment":
                bal = max(0.0, bal - payment * 0.55)
            else:
                bal = float(np.clip(bal * (1.0 + 0.01 * util - 0.015) + rng.normal(0, 40), 200.0, credit_limit[i]))
            util = float(np.clip(util + rng.normal(0, 0.04), 0.04, 0.99))
            fico = float(fico_current)

    panel = pd.DataFrame(rows)
    panel["origination_date"] = pd.to_datetime(panel["origination_date"])
    panel["n_exits"] = panel["flag_default"] + panel["flag_prepay"] + panel["flag_attrition"]
    return panel


def generate_recovery_cashflows(
    panel: pd.DataFrame,
    seed: int = SEED,
    horizon: int = 24,
    discount_annual: float = 0.08,
    collection_cost_rate: float = 0.12,
) -> pd.DataFrame:
    """Monthly recoveries after charge-off for defaulted loans."""
    rng = np.random.default_rng(seed + 99)
    defaults = panel.loc[panel["flag_default"] == 1]
    monthly_r = (1 + discount_annual) ** (1 / 12) - 1
    rows = []
    for rec in defaults.itertuples(index=False):
        # Incomplete cohort: recent MOB-at-default leaves a shorter observed window.
        observed = max(3, horizon - max(0, rec.mob - 18))
        remaining = float(rec.current_balance)
        for m in range(1, horizon + 1):
            # Marginal recovery share of CO balance, decaying.
            share = 0.11 * np.exp(-0.18 * m) * (1.05 if rec.segment == "prime" else 0.90)
            share *= 1.0 - 0.15 * rec.utilization
            recovered = remaining * share * rng.uniform(0.7, 1.15)
            recovered = min(recovered, remaining * 0.5)
            cost = recovered * collection_cost_rate
            observed_flag = int(m <= observed)
            rows.append(
                {
                    "loan_id": rec.loan_id,
                    "months_since_charge_off": m,
                    "segment": rec.segment,
                    "charge_off_balance": rec.current_balance,
                    "marginal_recovery": round(recovered if observed_flag else 0.0, 2),
                    "collection_cost": round(cost if observed_flag else 0.0, 2),
                    "observed": observed_flag,
                    "discount_monthly": monthly_r,
                }
            )
            remaining = max(0.0, remaining - recovered)
    return pd.DataFrame(rows)


def default_panel_path() -> Path:
    return Path(__file__).resolve().parent / "synthetic_panel.parquet"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=N_LOANS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--scenario", default="baseline", choices=list(SCENARIO_PATHS))
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    panel = generate_panel(n_loans=args.n, seed=args.seed, scenario=args.scenario)
    out = args.out or default_panel_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(out, index=False)
    rec = generate_recovery_cashflows(panel, seed=args.seed)
    rec.to_parquet(out.with_name("synthetic_recoveries.parquet"), index=False)
    print(f"wrote {len(panel)} loan-months ({panel.loan_id.nunique()} loans) to {out}")


if __name__ == "__main__":
    main()
