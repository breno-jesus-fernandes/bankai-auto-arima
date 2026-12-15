import numpy as np
import pytest

from bankai_auto_arima import sarima_loglike


def _synthetic_series(n: int = 180, m: int = 12, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)
    seasonal = 12.0 * np.sin(2.0 * np.pi * t / m) + 4.0 * np.cos(4.0 * np.pi * t / m)
    trend = 0.25 * t
    noise = rng.normal(0.0, 2.0, size=n)
    return np.ascontiguousarray(100.0 + trend + seasonal + noise, dtype=np.float64)


@pytest.mark.parity
@pytest.mark.parametrize(
    "order,seasonal_order,ar,ma,sar,sma,sigma2,concentrate_scale",
    [
        # Non-seasonal AR(1)
        ((1, 0, 0), (0, 0, 0, 0), [0.65], [], [], [], 4.0, False),
        # Non-seasonal ARMA(2, 1)
        ((2, 0, 1), (0, 0, 0, 0), [0.5, -0.2], [0.35], [], [], 3.2, False),
        # Non-seasonal ARIMA(1, 1, 1)
        ((1, 1, 1), (0, 0, 0, 0), [0.45], [-0.3], [], [], 2.5, False),
        # Non-seasonal ARIMA(2, 1, 1) concentrated
        ((2, 1, 1), (0, 0, 0, 0), [0.4, -0.15], [0.25], [], [], 1.0, True),
        # Seasonal (0,1,2)(0,1,1)_12 — the exact wineind bottleneck model
        ((0, 1, 2), (0, 1, 1, 12), [], [-0.55, 0.18], [], [-0.42], 5.0, False),
        # Seasonal (0,1,2)(0,1,1)_12 concentrated
        ((0, 1, 2), (0, 1, 1, 12), [], [-0.55, 0.18], [], [-0.42], 1.0, True),
        # Seasonal (1,1,1)(1,1,1)_12
        ((1, 1, 1), (1, 1, 1, 12), [0.35], [-0.45], [0.25], [-0.35], 6.25, False),
        # Seasonal (2,0,1)(1,0,1)_12 stationary
        ((2, 0, 1), (1, 0, 1, 12), [0.4, -0.2], [0.3], [0.5], [-0.2], 4.5, False),
    ],
)
def test_sarima_loglike_matches_statsmodels(
    order, seasonal_order, ar, ma, sar, sma, sigma2, concentrate_scale
):
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    y = _synthetic_series(n=176, m=12, seed=12345)
    params = list(ar) + list(ma) + list(sar) + list(sma)
    if not concentrate_scale:
        params.append(sigma2)
    params_arr = np.asarray(params, dtype=np.float64)

    sm_model = SARIMAX(
        y,
        order=order,
        seasonal_order=seasonal_order,
        trend="n",
        enforce_stationarity=False,
        enforce_invertibility=False,
        concentrate_scale=concentrate_scale,
    )
    expected = float(sm_model.loglike(params_arr))

    actual = float(
        sarima_loglike(
            y,
            order,
            seasonal_order,
            ar,
            ma,
            sar,
            sma,
            sigma2,
            concentrate_scale=concentrate_scale,
        )
    )

    assert np.isfinite(actual)
    assert np.isclose(actual, expected, rtol=1e-8, atol=1e-8), (
        f"Mismatch for {order}x{seasonal_order} (concentrate={concentrate_scale}): "
        f"rust={actual:.12f}, statsmodels={expected:.12f}, diff={abs(actual - expected):.3e}"
    )


@pytest.mark.parity
def test_sarima_loglike_wineind_matches_statsmodels():
    import pmdarima as pm
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    y = np.ascontiguousarray(pm.datasets.load_wineind(), dtype=np.float64)
    order = (0, 1, 2)
    seasonal_order = (0, 1, 1, 12)
    ma = [-0.62, 0.14]
    sma = [-0.48]
    sigma2 = 4.5e6

    sm_model = SARIMAX(
        y,
        order=order,
        seasonal_order=seasonal_order,
        trend="n",
        enforce_stationarity=False,
        enforce_invertibility=False,
        concentrate_scale=False,
    )
    expected = float(sm_model.loglike(np.asarray(ma + sma + [sigma2], dtype=np.float64)))
    actual = float(
        sarima_loglike(
            y,
            order,
            seasonal_order,
            [],
            ma,
            [],
            sma,
            sigma2,
            concentrate_scale=False,
        )
    )

    assert np.isclose(actual, expected, rtol=1e-8, atol=1e-8), (
        f"wineind mismatch: rust={actual:.12f}, statsmodels={expected:.12f}, "
        f"diff={abs(actual - expected):.3e}"
    )
