"""TDD regression tests for high-seasonality (m=52, VN1-like) stability and order clamping."""
from __future__ import annotations

import numpy as np

from bankai_auto_arima import AutoARIMA, nsdiffs


def test_high_seasonality_clamps_max_seasonal_orders_to_n_over_3m() -> None:
    """Matching R forecast::auto.arima & Nixtla statsforecast: max_P, max_Q <= floor(n / (3 * m))."""
    rng = np.random.default_rng(7)
    n = 170
    t = np.arange(n, dtype=np.float64)
    # Seasonal weekly-like intermittent spike pattern (n=170, m=52 => floor(170/156) = 1)
    season = np.where((t % 52 >= 20) & (t % 52 <= 30), 200.0, 2.0)
    y = np.maximum(0.0, season + rng.normal(0.0, 15.0, size=n))

    model = AutoARIMA(season_length=52).fit(y)
    sp, _sd, sq, _s = model.model_.seasonal_order
    assert sp <= 1, f"Expected P <= 1 for n=170, m=52, got P={sp}"
    assert sq <= 1, f"Expected Q <= 1 for n=170, m=52, got Q={sq}"

    fc = model.predict(13)["mean"]
    assert np.all(np.isfinite(fc))
    assert np.max(np.abs(fc)) < 5.0 * np.max(np.abs(y)), f"Forecast exploded: {fc}"


def test_short_seasonal_series_clamps_seasonal_orders_to_zero() -> None:
    """For n=120, m=52: floor(120 / (3 * 52)) = 0 => P=0, Q=0."""
    rng = np.random.default_rng(11)
    n = 120
    t = np.arange(n, dtype=np.float64)
    y = 50.0 + 30.0 * np.sin(2.0 * np.pi * t / 52.0) + rng.normal(0.0, 3.0, size=n)

    model = AutoARIMA(season_length=52).fit(y)
    sp, _sd, sq, _s = model.model_.seasonal_order
    assert sp == 0, f"Expected P == 0 for n=120, m=52, got P={sp}"
    assert sq == 0, f"Expected Q == 0 for n=120, m=52, got Q={sq}"


def test_constant_differenced_series_does_not_fail_or_explode() -> None:
    """Linear ramp y_t = 5 + 2*t has constant first difference; must forecast cleanly."""
    y = 5.0 + 2.0 * np.arange(80, dtype=np.float64)
    model = AutoARIMA(season_length=1).fit(y)
    fc = model.predict(5)["mean"]
    expected = 5.0 + 2.0 * np.arange(80, 85, dtype=np.float64)
    assert np.allclose(fc, expected, atol=1e-4)


def test_nsdiffs_seas_does_not_over_trigger_on_white_noise_m52() -> None:
    """Non-seasonal AR(1) & white noise with n=170, m=52 must not falsely trigger D=1."""
    rng = np.random.default_rng(123)
    false_positives = 0
    for _ in range(50):
        # Non-seasonal AR(1) (phi=0.7) with zero seasonality: classical 2xM MA drops m points
        # leaving only 2 obs per week and inflates seasonal strength > 0.64.
        eps = rng.normal(0.0, 20.0, size=170)
        y = np.empty(170, dtype=np.float64)
        y[0] = 100.0 + eps[0]
        for t in range(1, 170):
            y[t] = 100.0 + 0.7 * (y[t - 1] - 100.0) + eps[t]
        false_positives += nsdiffs(y, m=52, max_D=1, test="seas")
    assert false_positives <= 1, f"nsdiffs(m=52, test='seas') had {false_positives}/50 false positives on non-seasonal AR(1)"


def test_nsdiffs_seas_detects_genuine_strong_seasonality_m52() -> None:
    """Strong weekly seasonality (m=52, n=170) must still return D=1."""
    rng = np.random.default_rng(99)
    t = np.arange(170, dtype=np.float64)
    y = 100.0 + 40.0 * np.sin(2.0 * np.pi * t / 52.0) + rng.normal(0.0, 3.0, size=170)
    assert nsdiffs(y, m=52, max_D=1, test="seas") == 1

