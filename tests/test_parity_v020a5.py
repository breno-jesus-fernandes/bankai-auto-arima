"""TDD tests for v0.2.0a5 parity improvements against Nixtla statsforecast."""
from __future__ import annotations

import numpy as np
import pytest

from bankai_auto_arima import AutoARIMA, ndiffs


def test_leading_and_trailing_nans_are_trimmed_cleanly() -> None:
    """Matching statsforecast: leading/trailing NaNs must not break ndiffs/nsdiffs/fit."""
    rng = np.random.default_rng(42)
    core = 50.0 + np.cumsum(rng.normal(0.5, 2.0, size=80))
    y = np.concatenate(([np.nan, np.nan, np.nan], core, [np.nan, np.nan]))

    fc = AutoARIMA(season_length=1).fit(y).predict(5)["mean"]
    assert np.all(np.isfinite(fc))
    # Should stay near the end of core (~90), not NaN or 0
    assert abs(fc[0] - core[-1]) < 20.0


@pytest.mark.parity
def test_ndiffs_kpss_matches_statsforecast_nlags_formula() -> None:
    """Matching statsforecast urca::ur.kpss short lag formula floor(3 * sqrt(n) / 13)."""
    sf_arima = pytest.importorskip("statsforecast.arima")
    sf_ndiffs = sf_arima.ndiffs
    rng = np.random.default_rng(77)
    matches = 0
    total = 60
    for _ in range(total):
        # Mix of stationary AR(1) and weakly trending series of length 170
        phi = rng.uniform(0.3, 0.92)
        eps = rng.normal(0.0, 1.0, size=170)
        y = np.empty(170, dtype=np.float64)
        y[0] = eps[0]
        for t in range(1, 170):
            y[t] = phi * y[t - 1] + eps[t]
        if ndiffs(y, test="kpss", max_d=2) == sf_ndiffs(y, test="kpss", max_d=2):
            matches += 1
    assert matches == total, f"ndiffs(kpss) matched statsforecast on {matches}/{total} series"


def test_joint_constant_mle_improves_likelihood_on_ma1_with_mean() -> None:
    """Jointly optimizing constant with ARMA params must yield finite, accurate forecasts."""
    rng = np.random.default_rng(99)
    n = 120
    eps = rng.normal(0.0, 2.0, size=n + 1)
    # Strong positive MA(1) + mean 100
    y = 100.0 + eps[1:] + 0.85 * eps[:-1]
    model = AutoARIMA(season_length=1).fit(y)
    fc = model.predict(6)["mean"]
    assert np.all(np.isfinite(fc))
    assert abs(float(np.mean(fc)) - 100.0) < 3.0


def test_d2_overdifferenced_long_series_avoids_020_collapse() -> None:
    """Long d=2 series with invertible near-unit MA root must not collapse to ARIMA(0, 2, 0)."""
    rng = np.random.default_rng(12345)
    n = 400
    shocks = rng.normal(2.0, 15.0, size=n)
    shocks[-1] = -250.0
    y = 5000.0 + np.cumsum(shocks)

    model = AutoARIMA(season_length=12, d=2, D=0, approximation=True).fit(y)
    assert model.model_ is not None
    assert (model.model_.order, model.model_.seasonal_order[0], model.model_.seasonal_order[2]) != (
        (0, 2, 0),
        0,
        0,
    )
    fc = model.predict(18)["mean"]
    assert np.all(np.isfinite(fc))
    assert abs(float(fc[-1]) - float(y[-1])) < 800.0
