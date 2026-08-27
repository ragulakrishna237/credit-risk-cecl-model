"""Baseline / downside / stagflation overlay with weights and post-R&S reversion.

Reversion is already baked into the panel generator's `_macro_level`. This
module's job is to *score* a fitted hazard under each path, weight the
three expected-loss rates, and refuse to treat a weight change as a
model-coefficient change.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from data.generate_synthetic_panel import SCENARIO_PATHS, generate_panel
from src.survival.discrete_hazard import add_horizon

DEFAULT_WEIGHTS = {"baseline": 0.50, "downside": 0.35, "stagflation": 0.15}
RS_WINDOW_MOB = 24


@dataclass
class ScenarioSet:
    paths: dict[str, pd.DataFrame]
    weights: dict[str, float]


def scenario_macro_path(max_mob: int = 36, rs_window: int = RS_WINDOW_MOB) -> pd.DataFrame:
    from data.generate_synthetic_panel import _macro_level

    rows = []
    for name in SCENARIO_PATHS:
        for mob in range(1, max_mob + 1):
            rows.append({"scenario": name, "mob": mob, "macro": _macro_level(name, mob, rs_window)})
    return pd.DataFrame(rows)


def build_scenario_panels(
    n_loans: int,
    seed: int,
    weights: dict[str, float] | None = None,
) -> ScenarioSet:
    weights = dict(weights or DEFAULT_WEIGHTS)
    s = sum(weights.values())
    weights = {k: v / s for k, v in weights.items()}
    paths = {
        name: generate_panel(n_loans=n_loans, seed=seed, scenario=name) for name in weights
    }
    return ScenarioSet(paths=paths, weights=weights)


def overlay_macro_on_frame(frame: pd.DataFrame, scenario: str) -> pd.DataFrame:
    """Replace the *path* component of macro; keep the loan-level shock.

    Training identifies the macro slope from cross-sectional shocks. Scoring
    a named scenario then shifts every loan's macro by the path difference.
    """
    path = scenario_macro_path()
    sub = path.loc[path["scenario"] == scenario, ["mob", "macro"]].rename(columns={"macro": "macro_path"})
    out = frame.merge(sub, on="mob", how="left")
    shock = out["macro_shock"] if "macro_shock" in out.columns else 0.0
    out["macro"] = out["macro_path"] + shock
    return add_horizon(out)
