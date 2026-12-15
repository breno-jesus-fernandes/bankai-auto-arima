import numpy as np
import pytest

import bankai_auto_arima as baa


def _synthetic_exog_series(n: int = 120, seed: int = 99):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = np.linspace(0.0, 1.0, n)
    X = np.ascontiguousarray(np.column_stack([x1, x2]), dtype=np.float64)
    eps = rng.normal(0.0, 0.8, size=n)
    y = np.zeros(n, dtype=np.float64)
    for t in range(1, n):
        y[t] = 0.5 * y[t - 1] + eps[t]
    y = np.ascontiguousarray(y + 2.5 * x1 - 1.5 * x2 + 3.0, dtype=np.float64)
    return y, X


def test_sarimax_fit_basic_unit():
    rng = np.random.default_rng(42)
    n = 100
    eps = rng.normal(0.0, 1.0, size=n)
    y = np.zeros(n, dtype=np.float64)
    for t in range(1, n):
        y[t] = 0.6 * y[t - 1] + eps[t]

    res = baa.sarimax_fit(y, order=(1, 0, 0), seasonal_order=(0, 0, 0, 0), trend="n")
    assert np.isfinite(res["llf"])
    assert np.isfinite(res["aic"])
    assert np.isfinite(res["aicc"])
    assert np.isfinite(res["bic"])
    assert np.isfinite(res["hqic"])
    assert 0.2 < res["ar_params"][0] < 0.9
    assert len(res["residuals"]) == n


@pytest.mark.parity
@pytest.mark.parametrize(
    "dataset,order,seasonal_order,trend",
    [
        ("lynx", (2, 0, 1), (0, 0, 0, 0), "c"),
        ("wineind", (0, 1, 2), (0, 1, 1, 12), "c"),
        ("wineind", (0, 1, 2), (0, 1, 1, 12), "n"),
        ("airpassengers", (1, 1, 1), (0, 1, 1, 12), "n"),
    ],
)
def test_sarimax_fit_and_forecast_parity(dataset, order, seasonal_order, trend):
    import pmdarima as pm
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    loader = getattr(pm.datasets, f"load_{dataset}")
    y = np.ascontiguousarray(loader(), dtype=np.float64)

    sm_model = SARIMAX(y, order=order, seasonal_order=seasonal_order, trend=trend)
    sm_res = sm_model.fit(disp=False)
    rs_res = baa.sarimax_fit(y, order=order, seasonal_order=seasonal_order, trend=trend)

    # 1. Exact log-likelihood evaluation parity at the fitted parameters (< 1e-8)
    rs_params = np.concatenate(
        [
            rs_res["trend_params"],
            rs_res["ar_params"],
            rs_res["ma_params"],
            rs_res["sar_params"],
            rs_res["sma_params"],
            [rs_res["sigma2"]],
        ]
    )
    sm_at_rs = sm_model.filter(rs_params)
    assert np.isclose(rs_res["llf"], sm_at_rs.llf, rtol=1e-8, atol=1e-8), (
        f"Loglike evaluation mismatch at fitted params: rust={rs_res['llf']}, sm={sm_at_rs.llf}"
    )
    assert np.isclose(rs_res["aic"], sm_at_rs.aic, rtol=1e-8, atol=1e-8)
    assert np.isclose(rs_res["aicc"], sm_at_rs.aicc, rtol=1e-8, atol=1e-8)
    assert np.isclose(rs_res["bic"], sm_at_rs.bic, rtol=1e-8, atol=1e-8)
    assert np.isclose(rs_res["hqic"], sm_at_rs.hqic, rtol=1e-8, atol=1e-8)

    # 2. Optimizer quality: Rust MLE must be at least as good as statsmodels (within 1e-5 rel)
    rel_llf_diff = abs(rs_res["llf"] - sm_res.llf) / max(abs(sm_res.llf), 1.0)
    assert rel_llf_diff < 1e-5 or rs_res["llf"] > sm_res.llf, (
        f"{dataset} {order}x{seasonal_order} trend={trend}: "
        f"rust llf={rs_res['llf']:.8f}, sm llf={sm_res.llf:.8f}, rel={rel_llf_diff:.3e}"
    )

    # 3. Exact forecast & confidence interval parity at the fitted parameters (< 1e-7)
    n_periods = 5
    sm_fc = sm_at_rs.get_forecast(steps=n_periods)
    sm_mean = np.asarray(sm_fc.predicted_mean, dtype=np.float64)
    sm_ci = np.asarray(sm_fc.conf_int(alpha=0.05), dtype=np.float64)

    rs_mean, rs_ci = baa.sarimax_predict(rs_res, n_periods=n_periods, alpha=0.05)
    assert rs_mean.shape == (n_periods,)
    assert rs_ci.shape == (n_periods, 2)
    assert np.allclose(rs_mean, sm_mean, rtol=1e-7, atol=1e-7), (
        f"Forecast mean mismatch: rust={rs_mean}, sm={sm_mean}"
    )
    assert np.allclose(rs_ci, sm_ci, rtol=1e-7, atol=1e-7), (
        f"Forecast CI mismatch: rust={rs_ci}, sm={sm_ci}"
    )


@pytest.mark.parity
def test_sarimax_fit_with_exog_parity():
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    y, X = _synthetic_exog_series(n=120, seed=99)
    sm_res = SARIMAX(y, exog=X, order=(1, 0, 0), trend="c").fit(disp=False)
    rs_res = baa.sarimax_fit(y, order=(1, 0, 0), seasonal_order=(0, 0, 0, 0), trend="c", exog=X)

    rel_llf_diff = abs(rs_res["llf"] - sm_res.llf) / max(abs(sm_res.llf), 1.0)
    assert rel_llf_diff < 1e-5, f"exog llf mismatch: rust={rs_res['llf']}, sm={sm_res.llf}"
    assert np.allclose(rs_res["exog_params"], sm_res.params[1:3], rtol=1e-2, atol=1e-2)
