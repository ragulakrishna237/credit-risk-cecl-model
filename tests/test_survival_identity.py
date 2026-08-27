"""Competing-risk survival identity and the KM = zero-covariate-hazard check."""

from __future__ import annotations

import numpy as np

from data.generate_synthetic_panel import generate_panel
from src.cecl.identity import assert_density_bounds, competing_risk_survival
from src.survival.discrete_hazard import assert_zero_covariate_matches_km, fit_zero_covariate
from src.survival.kaplan_meier import kaplan_meier_hazards


def test_at_most_one_exit_flag_per_row():
    panel = generate_panel(n_loans=200, seed=42)
    n_exits = panel[["flag_default", "flag_prepay", "flag_attrition"]].sum(axis=1)
    assert n_exits.max() <= 1
    assert (n_exits <= 1).all()


def test_subprime_defaults_more_than_prime():
    panel = generate_panel(n_loans=300, seed=42)
    ever = panel.groupby(["loan_id", "segment"], as_index=False)["flag_default"].max()
    rates = ever.groupby("segment")["flag_default"].mean()
    assert rates["subprime"] > rates["prime"]


def test_zero_covariate_hazard_matches_km():
    panel = generate_panel(n_loans=220, seed=7)
    assert_zero_covariate_matches_km(panel, cause="default", tol=1e-10)
    chk = fit_zero_covariate(panel, cause="default")
    assert float(chk["abs_err"].max()) < 1e-10


def test_seasoning_hump_visible_in_km():
    panel = generate_panel(n_loans=300, seed=3)
    km = kaplan_meier_hazards(panel)
    book = km.groupby("mob", as_index=False)["h_default"].mean().sort_values("mob")
    early = book.loc[book["mob"].between(5, 9), "h_default"].mean()
    late = book.loc[book["mob"] >= 24, "h_default"].mean()
    assert early > late


def test_survival_times_pd_never_exceeds_one():
    rng = np.random.default_rng(0)
    h_d = rng.uniform(0.001, 0.03, size=36)
    h_p = rng.uniform(0.005, 0.04, size=36)
    h_a = rng.uniform(0.002, 0.02, size=36)
    # Force a case that would overflow if someone skipped renormalization
    # of a cumulative PD: we still pass the cause-specific hazards.
    s = competing_risk_survival(h_d, h_p, h_a)
    assert_density_bounds(s, h_d)
    assert s[0] == 1.0
    assert (s[1:] <= s[:-1] + 1e-12).all()
