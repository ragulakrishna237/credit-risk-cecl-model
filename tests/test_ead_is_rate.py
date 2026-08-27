"""EAD is a bounded rate. A dollar figure is a bug, not a unit choice."""

from __future__ import annotations

import numpy as np
import pytest

from data.generate_synthetic_panel import generate_panel
from src.ead.rate_model import (
    RATE_CEILING,
    RATE_FLOOR,
    assert_rate_not_dollars,
    fit_ead_rate_model,
    observed_ead_rate,
)


def test_observed_ead_is_rate_not_dollars():
    panel = generate_panel(n_loans=120, seed=4)
    rate = observed_ead_rate(panel)
    assert rate.min() >= RATE_FLOOR - 1e-9
    assert rate.max() <= RATE_CEILING + 1e-9
    # Current balances are in the thousands; a rate cannot sit in that band.
    assert rate.max() < 10
    assert panel["current_balance"].median() > 100


def test_model_predicts_bounded_rate():
    panel = generate_panel(n_loans=160, seed=5)
    model = fit_ead_rate_model(panel)
    hat = model.predict_rate(panel.head(80))
    assert_rate_not_dollars(hat)
    assert hat.min() >= RATE_FLOOR - 1e-9
    assert hat.max() <= RATE_CEILING + 1e-9


def test_dollar_vector_is_rejected():
    with pytest.raises(AssertionError, match="dollar"):
        assert_rate_not_dollars(np.array([8500.0, 12000.0]))
