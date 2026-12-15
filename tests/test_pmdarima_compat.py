"""Extended pmdarima compatibility & multi-series parity test suite (Phase 5)."""

from __future__ import annotations

import numpy as np
import pytest

from bankai_auto_arima import ARIMA, AutoARIMA, auto_arima, ndiffs, nsdiffs


def _gen_series_batch(n_series: int = 12, n: int = 96, m: int = 12, seed: int = 2026):
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)
    series = []
    for i in range(n_series):
        amp = 2.0 + (i % 4) * 2.5
        slope = 0.0 if i % 3 == 0 else 0.15 * ((i % 3) + 1)
        phi = 0.25 + 0.1 * (i % 4)
        eps = rng.normal(0.0, 1.0, size=n)
        ar = np.zeros(n, dtype=np.float64)
        for k in range(1, n):
            ar[k] = phi * ar[k - 1] + eps[k]
        y = 40.0 + slope * t + amp * np.sin(2.0 * np.pi * t / m) + ar
        series.append(np.ascontiguousarray(y, dtype=np.float64))
    return series


@pytest.mark.parametrize("order", [(0, 0, 0), (0, 1, 0), (1, 0, 0), (0, 0, 1), (1, 1, 1)])
def test_arima_edge_orders(order):
    rng = np.random.default_rng(10)
    y = np.ascontiguousarray(np.cumsum(rng.normal(0.0, 1.0, size=80)), dtype=np.float64)
    model = ARIMA(order=order, with_intercept=True).fit(y)
    fc, ci = model.predict(n_periods=4, return_conf_int=True, alpha=0.10)
    assert fc.shape == (4,)
    assert ci.shape == (4, 2)
    assert np.all(np.isfinite(fc))
    assert np.all(ci[:, 0] < ci[:, 1])
    assert np.isfinite(model.aic())


def test_arima_roots_and_in_sample_slice():
    rng = np.random.default_rng(20)
    n = 100
    eps = rng.normal(0.0, 1.0, size=n)
    y = np.zeros(n, dtype=np.float64)
    for t in range(1, n):
        y[t] = 0.6 * y[t - 1] + eps[t]

    model = ARIMA(order=(1, 0, 1), with_intercept=False).fit(y)
    assert len(model.arparams()) == 1
    assert len(model.maparams()) == 1
    assert len(model.arroots()) == 1
    assert len(model.maroots()) == 1
    assert np.all(np.abs(model.arroots()) > 1.0)
    assert np.all(np.abs(model.maroots()) > 1.0)

    ins, ci = model.predict_in_sample(start=10, end=29, return_conf_int=True, alpha=0.05)
    assert ins.shape == (20,)
    assert ci.shape == (20, 2)


@pytest.mark.parametrize("ic", ["aic", "aicc", "bic", "hqic"])
def test_auto_arima_information_criteria(ic):
    rng = np.random.default_rng(30)
    y = np.ascontiguousarray(np.cumsum(rng.normal(0.0, 1.0, size=80)), dtype=np.float64)
    model = auto_arima(
        y,
        seasonal=False,
        max_p=2,
        max_q=2,
        information_criterion=ic,
        stepwise=True,
        n_jobs=-1,
    )
    assert np.isfinite(getattr(model, ic)())


def test_auto_arima_quarterly_and_stationary_flags():
    y = _gen_series_batch(n_series=1, n=80, m=4, seed=77)[0]
    m_seas = auto_arima(y, m=4, seasonal=True, max_p=2, max_q=2, max_P=1, max_Q=1, n_jobs=-1)
    assert m_seas.seasonal_order[3] == 4
    assert m_seas.predict(n_periods=4).shape == (4,)

    m_stat = auto_arima(y, stationary=True, seasonal=False, max_p=2, max_q=2)
    assert m_stat.order[1] == 0
    assert m_stat.seasonal_order[1] == 0


def test_auto_arima_params_and_sklearn_contract():
    est = AutoARIMA(max_p=3, max_q=3, seasonal=False, trace=False)
    params = est.get_params()
    assert params["max_p"] == 3
    est.set_params(max_p=2)
    assert est.get_params()["max_p"] == 2


def test_ndiffs_and_nsdiffs_constant_series():
    const = np.full(60, 42.0, dtype=np.float64)
    assert ndiffs(const, test="kpss") == 0
    assert nsdiffs(const, m=12, test="ocsb") == 0
    assert nsdiffs(const, m=12, test="ch") == 0


@pytest.mark.parity
def test_multi_series_parity_vs_pmdarima():
    import pmdarima as pm

    batch = _gen_series_batch(n_series=6, n=84, m=4, seed=2026)
    pm_aics = []
    rs_aics = []
    for y in batch:
        pm_m = pm.auto_arima(
            y,
            m=4,
            seasonal=True,
            max_p=2,
            max_q=2,
            max_P=1,
            max_Q=1,
            stepwise=True,
            suppress_warnings=True,
            error_action="ignore",
        )
        rs_m = auto_arima(
            y,
            m=4,
            seasonal=True,
            max_p=2,
            max_q=2,
            max_P=1,
            max_Q=1,
            stepwise=True,
            n_jobs=-1,
        )
        assert np.isfinite(rs_m.aic())
        assert rs_m.predict(n_periods=4).shape == (4,)
        pm_aics.append(float(pm_m.aic()))
        rs_aics.append(float(rs_m.aic()))

    assert np.mean(rs_aics) <= np.mean(pm_aics) + 2.0, (
        f"Batch mean AIC mismatch: rust={np.mean(rs_aics):.2f}, pm={np.mean(pm_aics):.2f}"
    )
