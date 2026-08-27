"""Fit PD / EAD / LGD on the synthetic panel and assemble the CECL identity.

    python -m src.pipeline
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from data.generate_synthetic_panel import generate_panel, generate_recovery_cashflows
from src.cecl.identity import assemble_reserve, reserve_waterfall
from src.ead.rate_model import fit_ead_rate_model
from src.lgd.recovery_curve import lgd_by_segment, marginal_recovery_curve
from src.scenario.macro_overlay import DEFAULT_WEIGHTS, overlay_macro_on_frame
from src.segmentation.hierarchical_clustering import (
    cluster_features,
    cut_points,
    prescreen,
    vif_table,
)
from src.survival.discrete_hazard import assert_zero_covariate_matches_km, fit_all_causes
from src.survival.kaplan_meier import kaplan_meier_hazards
from src.survival.score import score_hazards

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "artifacts" / "tables"
FIGURES = ROOT / "artifacts" / "figures"


def run(
    n_loans: int = 350,
    seed: int = 42,
    weights: dict[str, float] | None = None,
) -> dict:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    weights = dict(weights or DEFAULT_WEIGHTS)
    z = sum(weights.values())
    weights = {k: v / z for k, v in weights.items()}

    panel = generate_panel(n_loans=n_loans, seed=seed, scenario="baseline")
    recoveries = generate_recovery_cashflows(panel, seed=seed)
    assert_zero_covariate_matches_km(panel, cause="default")

    km = kaplan_meier_hazards(panel)
    km.to_csv(TABLES / "kaplan_meier.csv", index=False)

    results, scored = fit_all_causes(panel)
    ead_model = fit_ead_rate_model(panel)
    lgd_table = lgd_by_segment(recoveries)
    lgd_table.to_csv(TABLES / "lgd_by_segment.csv", index=False)
    marginal_recovery_curve(recoveries).to_csv(TABLES / "marginal_recovery_curve.csv", index=False)

    screened = prescreen(panel)
    clustered = cluster_features(panel, screened, dendrogram_path=FIGURES / "dendrogram.png")
    reps = clustered.loc[clustered["representative"], "feature"].tolist()
    cuts = cut_points(panel, reps)
    screened.to_csv(TABLES / "risk_factor_prescreen.csv", index=False)
    clustered.to_csv(TABLES / "risk_factor_clusters.csv", index=False)
    cuts.to_csv(TABLES / "risk_factor_cut_points.csv", index=False)
    vif_table(panel, reps).to_csv(TABLES / "vif_representatives.csv", index=False)

    scored_by_scenario = {}
    for name in weights:
        framed = overlay_macro_on_frame(panel, name)
        scored_by_scenario[name] = score_hazards(results, framed, panel)

    assembly = assemble_reserve(scored_by_scenario, ead_model, lgd_table, weights)
    assembly.to_csv(TABLES / "cecl_assembly.csv", index=False)
    waterfall = reserve_waterfall(assembly, path=TABLES / "reserve_waterfall.csv")
    reserve = float(assembly.attrs["weighted_reserve_rate"])
    (TABLES / "reserve.json").write_text(
        json.dumps({"weighted_reserve_rate": reserve, "weights": weights}, indent=2)
    )
    return {
        "weighted_reserve_rate": reserve,
        "waterfall": waterfall.to_dict(orient="records"),
        "n_loan_months": int(len(panel)),
        "n_loans": int(panel["loan_id"].nunique()),
        "representatives": reps,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=350)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    print(json.dumps(run(n_loans=args.n, seed=args.seed), indent=2))


if __name__ == "__main__":
    main()
