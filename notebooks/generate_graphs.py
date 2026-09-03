"""Regenerate every notebook figure from the synthetic panel.

    python notebooks/generate_graphs.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data.generate_synthetic_panel import generate_panel, generate_recovery_cashflows  # noqa: E402
from src.cecl.identity import assemble_reserve, reserve_waterfall  # noqa: E402
from src.ead.rate_model import fit_ead_rate_model  # noqa: E402
from src.lgd.recovery_curve import lgd_by_segment  # noqa: E402
from src.scenario.macro_overlay import DEFAULT_WEIGHTS, overlay_macro_on_frame  # noqa: E402
from src.segmentation.hierarchical_clustering import (  # noqa: E402
    VIF_CEILING,
    VIF_CHART_FEATURES,
    VIF_DIAGNOSTIC_N,
    VIF_DIAGNOSTIC_SEED,
    assert_vif_below_ceiling,
    cluster_features,
    prescreen,
    vif_pre_post_woe,
)
from src.survival.discrete_hazard import fit_all_causes  # noqa: E402
from src.survival.kaplan_meier import kaplan_meier_hazards  # noqa: E402
from src.survival.score import score_hazards  # noqa: E402

FIGURES = ROOT / "artifacts" / "figures"
TABLES = ROOT / "artifacts" / "tables"


def generate(n_loans: int = 350, seed: int = 42) -> dict:
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 120, "font.size": 9})

    panel = generate_panel(n_loans=n_loans, seed=seed, scenario="baseline")
    recoveries = generate_recovery_cashflows(panel, seed=seed)
    km = kaplan_meier_hazards(panel)
    results, scored = fit_all_causes(panel)
    ead_model = fit_ead_rate_model(panel)
    lgd_table = lgd_by_segment(recoveries)

    # 1. KM survival by segment
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for seg, chunk in km.groupby("segment"):
        ax.plot(chunk["mob"], chunk["survival_through_mob"], label=seg)
    ax.set_xlabel("months on book")
    ax.set_ylabel("competing-risk survival")
    ax.set_title("KM / life-table survival by segment")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "km_by_segment.png")
    plt.close(fig)

    # 2. Reserve waterfall
    scored_by = {}
    for name in DEFAULT_WEIGHTS:
        scored_by[name] = score_hazards(results, overlay_macro_on_frame(panel, name), panel)
    assembly = assemble_reserve(scored_by, ead_model, lgd_table, DEFAULT_WEIGHTS)
    waterfall = reserve_waterfall(assembly)
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    ax.bar(waterfall["step"], waterfall["el_rate"], color=["#4c78a8", "#e45756", "#f58518", "#54a24b"])
    ax.set_ylabel("EL rate")
    ax.set_title("CECL reserve by scenario")
    fig.tight_layout()
    fig.savefig(FIGURES / "reserve_waterfall.png")
    plt.close(fig)

    # 3. Dendrogram (cluster_features writes the file)
    screened = prescreen(panel)
    clustered = cluster_features(panel, screened, dendrogram_path=FIGURES / "dendrogram.png")

    # 4. Roll-rate: status transitions
    ordered = ["current", "dq30", "dq60", "charge_off", "prepaid", "attrited"]
    trans = (
        panel.assign(next_status=panel.groupby("loan_id")["loan_status"].shift(-1))
        .dropna(subset=["next_status"])
        .groupby(["loan_status", "next_status"])
        .size()
        .unstack(fill_value=0)
    )
    trans = trans.reindex(index=ordered, columns=ordered, fill_value=0)
    share = trans.div(trans.sum(axis=1).replace(0, np.nan), axis=0)
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    im = ax.imshow(share.to_numpy(), cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(ordered)))
    ax.set_yticks(range(len(ordered)))
    ax.set_xticklabels(ordered, rotation=45, ha="right")
    ax.set_yticklabels(ordered)
    ax.set_title("Roll-rate decomposition (status → next status)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(FIGURES / "roll_rate.png")
    plt.close(fig)

    # 5. VIF before / after WOE — diagnostic panel only, not the published reserve run.
    vif_panel = generate_panel(n_loans=VIF_DIAGNOSTIC_N, seed=VIF_DIAGNOSTIC_SEED, scenario="baseline")
    vif_before, vif_after, vif_feats = vif_pre_post_woe(vif_panel, VIF_CHART_FEATURES)
    assert_vif_below_ceiling(vif_before, vif_feats, VIF_CEILING)
    assert_vif_below_ceiling(vif_after, vif_feats, VIF_CEILING)
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    idx = np.arange(len(VIF_CHART_FEATURES))
    ax.bar(idx - 0.2, vif_before.set_index("feature").loc[VIF_CHART_FEATURES, "vif"], 0.4, label="raw")
    ax.bar(idx + 0.2, vif_after.set_index("feature").loc[VIF_CHART_FEATURES, "vif"], 0.4, label="after WOE")
    ax.axhline(VIF_CEILING, ls="--", c="grey")
    ax.set_xticks(idx)
    ax.set_xticklabels(VIF_CHART_FEATURES, rotation=30, ha="right")
    ax.set_ylabel("VIF")
    ax.set_title("VIF before / after WOE binning")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "vif_pre_post_woe.png")
    plt.close(fig)
    raw_max = float(vif_before["vif"].max())
    woe_max = float(vif_after["vif"].max())
    vif_detail = ", ".join(
        f"{row.feature} {row.vif:.2f}" for row in vif_after.itertuples(index=False)
    )

    captions = {
        "km_by_segment.png": (
            "Prime's competing-risk survival falls faster than subprime after ~month 15 "
            "because prime borrowers exit via prepayment, not because they default more. "
            "That is why S_T keeps prepay in the product."
        ),
        "reserve_waterfall.png": (
            "Reserve by scenario (grouped bars, not a bridge-style waterfall). "
            "Downside sits above baseline; the last bar is the weight-averaged number that goes to unit economics."
        ),
        "dendrogram.png": "Hierarchical clustering of IV-screened candidates. One representative per cluster is what enters the hazard, not the whole correlated block.",
        "roll_rate.png": "Status-to-status roll rates. Charge-off is an absorbing exit; prepaid and attrited are the competing risks the default-only model would ignore.",
        "vif_pre_post_woe.png": (
            f"VIF diagnostic on n={VIF_DIAGNOSTIC_N}, seed={VIF_DIAGNOSTIC_SEED} "
            f"(not the published n=350/seed=42 reserve run). "
            f"`fico_change = fico_current - fico_orig` replaces `fico_orig` so orig/current "
            f"FICO are not a near-duplicate pair. After WOE, max VIF is {woe_max:.2f} "
            f"(raw max {raw_max:.2f}); both sit under {VIF_CEILING:g}. After-WOE by feature: {vif_detail}."
        ),
    }
    (TABLES / "graph_captions.json").write_text(json.dumps(captions, indent=2))
    clustered.to_csv(TABLES / "risk_factor_clusters.csv", index=False)
    waterfall.to_csv(TABLES / "reserve_waterfall.csv", index=False)
    return {"n_loans": int(panel.loan_id.nunique()), "reserve": assembly.attrs["weighted_reserve_rate"]}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=350)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(generate(n_loans=args.n, seed=args.seed), indent=2, default=str))
