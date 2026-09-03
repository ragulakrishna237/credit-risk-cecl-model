"""VIF after WOE must stay under the measured ceiling, not pin at the 1e-8 floor."""

from __future__ import annotations

from data.generate_synthetic_panel import generate_panel
from src.segmentation.hierarchical_clustering import (
    VIF_CEILING,
    VIF_CHART_FEATURES,
    assert_vif_below_ceiling,
    highest_corr_pair,
    loan_level,
    vif_pre_post_woe,
    with_fico_change,
)


def test_vif_after_woe_is_under_ceiling_on_published_panel():
    panel = generate_panel(n_loans=350, seed=42, scenario="baseline")
    before, after, frame = vif_pre_post_woe(panel, VIF_CHART_FEATURES)
    assert_vif_below_ceiling(before, frame, VIF_CEILING)
    assert_vif_below_ceiling(after, frame, VIF_CEILING)
    assert float(after["vif"].max()) < VIF_CEILING
    assert float(after["vif"].max()) < 1e6


def test_fico_change_is_not_a_near_duplicate():
    panel = generate_panel(n_loans=350, seed=42, scenario="baseline")
    loans = with_fico_change(loan_level(panel))
    a, b, corr = highest_corr_pair(loans[VIF_CHART_FEATURES])
    assert corr < 0.90, f"{a} vs {b} corr={corr:.3f} is too close to a duplicate pair"
