"""Risk-factor selection: IV / stability prescreen, hierarchical clustering, one representative per cluster."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.linear_model import LinearRegression

CANDIDATES = [
    "fico_orig",
    "fico_current",
    "utilization",
    "payment_to_balance",
    "macro",
    "original_balance",
    "credit_limit",
    "current_balance",  # ≡ original_balance under loan_level()'s first-MOB snapshot
    "mob",
]

# VIF/WOE chart only. fico_change replaces fico_orig so orig/current FICO are not a
# near-duplicate pair at the first-MOB snapshot (corr 0.9955 on the seed-42 panel).
VIF_CHART_FEATURES = [
    "fico_change",
    "fico_current",
    "utilization",
    "payment_to_balance",
    "macro",
    "original_balance",
]
# Larger, separately-seeded panel used only for the VIF diagnostic — not the
# published n=350 / seed=42 reserve run.
VIF_DIAGNOSTIC_N = 1200
VIF_DIAGNOSTIC_SEED = 99
# Ceiling is set from the B1+B2 diagnostic (raw max ~1.3, after-WOE max ~1.0),
# with headroom under the conventional VIF=5 line. The 1e-8 floor is ~1e8.
VIF_CEILING = 5.0


def _woe_iv(x: np.ndarray, y: np.ndarray, bins: int = 5) -> tuple[float, pd.DataFrame]:
    """Simple equal-count WOE / IV. y is a 0/1 default flag at loan level."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    try:
        bucket = pd.qcut(x, q=bins, duplicates="drop")
    except ValueError:
        return 0.0, pd.DataFrame()
    tab = pd.crosstab(bucket, y)
    if tab.shape[1] < 2:
        return 0.0, pd.DataFrame()
    goods = tab[0].replace(0, 0.5)
    bads = tab[1].replace(0, 0.5)
    dist_g = goods / goods.sum()
    dist_b = bads / bads.sum()
    woe = np.log(dist_g / dist_b)
    iv = float(((dist_g - dist_b) * woe).sum())
    out = pd.DataFrame({"bucket": tab.index.astype(str), "woe": woe.to_numpy(), "n": tab.sum(axis=1).to_numpy()})
    return max(iv, 0.0), out


def _psi(a: np.ndarray, b: np.ndarray, bins: int = 5) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    edges = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    ca, _ = np.histogram(a, bins=edges)
    cb, _ = np.histogram(b, bins=edges)
    ea = np.clip(ca / ca.sum(), 1e-6, None)
    eb = np.clip(cb / cb.sum(), 1e-6, None)
    return float(np.sum((eb - ea) * np.log(eb / ea)))


def loan_level(panel: pd.DataFrame) -> pd.DataFrame:
    """One row per loan, default flag = ever defaulted, features at first MOB."""
    first = panel.sort_values("mob").groupby("loan_id", as_index=False).first()
    ever = panel.groupby("loan_id", as_index=False)["flag_default"].max()
    return first.drop(columns=["flag_default"]).merge(ever, on="loan_id")


def prescreen(panel: pd.DataFrame, iv_floor: float = 0.02, psi_cap: float = 0.25) -> pd.DataFrame:
    loans = loan_level(panel)
    vintages = sorted(loans["vintage"].unique())
    mid = max(1, len(vintages) // 2)
    early = loans.loc[loans["vintage"].isin(vintages[:mid])]
    late = loans.loc[loans["vintage"].isin(vintages[mid:])]
    rows = []
    for col in CANDIDATES:
        if col not in loans.columns:
            continue
        iv, _ = _woe_iv(loans[col].to_numpy(), loans["flag_default"].to_numpy())
        psi = _psi(early[col].to_numpy(), late[col].to_numpy()) if len(early) and len(late) else 0.0
        rows.append(
            {
                "feature": col,
                "iv": iv,
                "psi_early_late": psi,
                "keep": bool(iv >= iv_floor and psi <= psi_cap),
            }
        )
    return pd.DataFrame(rows).sort_values("iv", ascending=False).reset_index(drop=True)


def cluster_features(
    panel: pd.DataFrame,
    screened: pd.DataFrame,
    dendrogram_path: Path | None = None,
) -> pd.DataFrame:
    keep = screened.loc[screened["keep"], "feature"].tolist()
    if len(keep) < 2:
        keep = screened["feature"].head(4).tolist()
    loans = loan_level(panel)
    x = loans[keep].astype(float)
    corr = x.corr().abs().fillna(0.0)
    dist = np.clip(1.0 - corr.to_numpy(), 0.0, 1.0)
    np.fill_diagonal(dist, 0.0)
    condensed = squareform(dist, checks=False)
    z = linkage(condensed, method="average")
    if dendrogram_path is not None:
        dendrogram_path.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(8, 4))
        dendrogram(z, labels=keep, leaf_rotation=45, ax=ax)
        ax.set_title("Hierarchical clustering of candidate risk factors")
        fig.tight_layout()
        fig.savefig(dendrogram_path)
        plt.close(fig)
    k = min(4, len(keep))
    labels = fcluster(z, t=k, criterion="maxclust")
    iv_map = screened.set_index("feature")["iv"]
    rows = []
    for feat, lab in zip(keep, labels):
        rows.append({"feature": feat, "cluster": int(lab), "iv": float(iv_map.get(feat, 0.0))})
    clustered = pd.DataFrame(rows)
    clustered["representative"] = False
    for _, chunk in clustered.groupby("cluster"):
        pick = chunk.sort_values("iv", ascending=False)["feature"].iloc[0]
        clustered.loc[clustered["feature"] == pick, "representative"] = True
    return clustered


def cut_points(panel: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Documented tertile cut-points for the chosen representatives (not proprietary)."""
    loans = loan_level(panel)
    rows = []
    for feat in features:
        q = loans[feat].quantile([0.33, 0.67])
        rows.append(
            {
                "feature": feat,
                "cut_low": float(q.iloc[0]),
                "cut_high": float(q.iloc[1]),
                "note": "synthetic tertiles — not a production scorecard cut",
            }
        )
    return pd.DataFrame(rows)


def with_fico_change(loans: pd.DataFrame) -> pd.DataFrame:
    out = loans.copy()
    out["fico_change"] = out["fico_current"].astype(float) - out["fico_orig"].astype(float)
    return out


def _woe_series(series: pd.Series, y: pd.Series, bins: int = 5) -> pd.Series:
    try:
        bucket = pd.qcut(series, q=bins, duplicates="drop")
    except ValueError:
        return series.rank(pct=True)
    tab = pd.crosstab(bucket, y)
    if tab.shape[1] < 2:
        return series.rank(pct=True)
    goods = tab.iloc[:, 0].replace(0, 0.5)
    bads = tab.iloc[:, 1].replace(0, 0.5)
    woe = np.log((goods / goods.sum()) / (bads / bads.sum()))
    # Map on the Interval index itself. astype(str) keys do not match, so every
    # row became NaN → 0 and VIF pinned at the 1e-8 floor.
    mapped = pd.Series(bucket, index=series.index).map(woe)
    return mapped.astype(float).fillna(0.0)


def highest_corr_pair(frame: pd.DataFrame) -> tuple[str, str, float]:
    cols = list(frame.columns)
    best_a, best_b, best_c = cols[0], cols[min(1, len(cols) - 1)], -1.0
    corr = frame.corr().abs()
    for i, a in enumerate(cols):
        for b in cols[i + 1 :]:
            val = float(corr.loc[a, b])
            if val > best_c:
                best_a, best_b, best_c = a, b, val
    return best_a, best_b, best_c


def vif_frame(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    x = frame[features].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    rows = []
    for feat in features:
        y = x[feat].to_numpy()
        others = x.drop(columns=[feat]).to_numpy()
        if others.shape[1] == 0:
            rows.append({"feature": feat, "vif": 1.0})
            continue
        r2 = LinearRegression().fit(others, y).score(others, y)
        vif = 1.0 / max(1e-8, 1.0 - r2)
        rows.append({"feature": feat, "vif": float(vif)})
    return pd.DataFrame(rows)


def vif_table(panel: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    return vif_frame(loan_level(panel), features)


def vif_pre_post_woe(
    panel: pd.DataFrame,
    features: list[str] | None = None,
    bins: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    loans = with_fico_change(loan_level(panel))
    feats = list(features or VIF_CHART_FEATURES)
    before = vif_frame(loans, feats)
    woe = loans.copy()
    for col in feats:
        woe[col] = _woe_series(loans[col], loans["flag_default"], bins=bins)
    after = vif_frame(woe, feats)
    return before, after, loans[feats]


def assert_vif_below_ceiling(
    vif: pd.DataFrame,
    feature_frame: pd.DataFrame,
    ceiling: float = VIF_CEILING,
) -> None:
    bad = vif.loc[vif["vif"] > ceiling]
    if bad.empty:
        return
    a, b, corr = highest_corr_pair(feature_frame)
    names = ", ".join(bad["feature"].tolist())
    raise AssertionError(
        f"VIF exceeds {ceiling:g} for {names}; highest |corr| pair is {a} vs {b} ({corr:.3f})"
    )
