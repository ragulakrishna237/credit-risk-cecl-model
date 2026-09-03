"""Score a frozen discrete-hazard GLM under a new macro path.

``score_hazards`` is load-bearing, not leftover: the reserve waterfall
re-scores one fitted model on baseline / downside / stagflation overlays
instead of refitting three times. Call site: the waterfall step in
``notebooks/generate_graphs.py`` (and the same loop in ``src/pipeline.py``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.survival.discrete_hazard import CAUSES, add_horizon


def score_hazards(results: dict, frame: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    work = add_horizon(frame).copy()
    mu = train["fico_orig"].mean()
    sd = train["fico_orig"].std(ddof=0) or 1.0
    work["fico_z"] = (work["fico_orig"] - mu) / sd
    for cause in CAUSES:
        work[f"h_{cause}_hat"] = np.clip(results[cause].predict(work), 1e-8, 0.999)
    total = work["h_default_hat"] + work["h_prepay_hat"] + work["h_attrition_hat"]
    scale = np.where(total > 0.95, 0.95 / total, 1.0)
    for cause in CAUSES:
        work[f"h_{cause}_hat"] = work[f"h_{cause}_hat"] * scale
    return work
