"""Identity assembly: LGD × Σ S·PD·EAD, and weights move the reserve the right way."""

from __future__ import annotations

from data.generate_synthetic_panel import generate_panel, generate_recovery_cashflows
from src.cecl.identity import assemble_reserve, competing_risk_survival, term_identity
from src.ead.rate_model import fit_ead_rate_model
from src.lgd.recovery_curve import lgd_by_segment
from src.scenario.macro_overlay import overlay_macro_on_frame
from src.survival.discrete_hazard import fit_all_causes
from src.survival.score import score_hazards


def test_term_identity_scales_with_lgd():
    h_d = [0.01] * 12
    h_p = [0.02] * 12
    h_a = [0.01] * 12
    s = competing_risk_survival(h_d, h_p, h_a)
    ead = [1.0] * 12
    el_lo, _ = term_identity(s, h_d, ead, lgd=0.4)
    el_hi, _ = term_identity(s, h_d, ead, lgd=0.8)
    assert abs(el_hi - 2 * el_lo) < 1e-12


def test_downside_reserve_exceeds_baseline():
    panel = generate_panel(n_loans=180, seed=11, scenario="baseline")
    recoveries = generate_recovery_cashflows(panel, seed=11)
    results, _ = fit_all_causes(panel)
    ead_model = fit_ead_rate_model(panel)
    lgd_table = lgd_by_segment(recoveries)

    scored = {}
    for name in ("baseline", "downside", "stagflation"):
        framed = overlay_macro_on_frame(panel, name)
        scored[name] = score_hazards(results, framed, panel)

    equal = assemble_reserve(scored, ead_model, lgd_table, {"baseline": 1 / 3, "downside": 1 / 3, "stagflation": 1 / 3})
    stressed = assemble_reserve(scored, ead_model, lgd_table, {"baseline": 0.1, "downside": 0.8, "stagflation": 0.1})
    book_eq = equal.loc[equal["segment"] == "book"].set_index("scenario")["el_rate"]
    assert book_eq["downside"] > book_eq["baseline"]
    assert stressed.attrs["weighted_reserve_rate"] > equal.attrs["weighted_reserve_rate"]


def test_dropping_prepay_overstates_el_on_prime():
    """The named mistake: survival that ignores prepay inflates prime EL."""
    panel = generate_panel(n_loans=200, seed=8)
    recoveries = generate_recovery_cashflows(panel, seed=8)
    results, scored = fit_all_causes(panel)
    ead_model = fit_ead_rate_model(panel)
    lgd = float(lgd_by_segment(recoveries).set_index("segment").loc["prime", "lgd"])

    from src.cecl.identity import curve_for_segment

    honest = curve_for_segment(scored, "prime", ead_model, lgd)
    # Rebuild survival as if prepay and attrition did not exist.
    h_d = honest["h_default"].to_numpy()
    fake_s = competing_risk_survival(h_d, [0.0] * len(h_d), [0.0] * len(h_d))
    naive, _ = term_identity(fake_s, h_d, honest["ead_rate"].to_numpy(), lgd)
    honest_el = float(honest["el_rate"].iloc[0])
    assert naive > honest_el
