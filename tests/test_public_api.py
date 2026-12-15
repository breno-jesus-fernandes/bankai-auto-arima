import pickle

import numpy as np
import pytest

import bankai_auto_arima as baa
from bankai_auto_arima import ARIMA, AutoARIMA, Pipeline, StepwiseContext, auto_arima


def _make_series(n: int = 120, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)
    return np.ascontiguousarray(
        50.0 + 0.3 * t + 5.0 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(0.0, 1.0, size=n),
        dtype=np.float64,
    )


def test_arima_fit_predict_update_pickle_and_methods():
    y = _make_series(100, seed=1)
    model = ARIMA(order=(1, 1, 1), seasonal_order=(0, 0, 0, 0), with_intercept=True)
    model.fit(y[:90])

    preds, ci = model.predict(n_periods=5, return_conf_int=True, alpha=0.05)
    assert preds.shape == (5,)
    assert ci.shape == (5, 2)
    assert np.all(ci[:, 0] < preds)
    assert np.all(preds < ci[:, 1])

    in_sample = model.predict_in_sample()
    assert in_sample.shape == (90,)
    assert model.resid().shape == (90,)
    assert np.isfinite(model.aic())
    assert np.isfinite(model.aicc())
    assert np.isfinite(model.bic())
    assert np.isfinite(model.hqic())
    assert len(model.params()) > 0
    assert isinstance(model.to_dict(), dict)

    # Pickle round-trip
    raw = pickle.dumps(model)
    restored = pickle.loads(raw)
    preds_rt = restored.predict(n_periods=5)
    assert np.allclose(preds, preds_rt, rtol=1e-12, atol=1e-12)

    # Update with new observations
    model.update(y[90:95])
    preds_after = model.predict(n_periods=5)
    assert preds_after.shape == (5,)


def test_auto_arima_stepwise_and_context():
    y = _make_series(100, seed=2)
    with StepwiseContext(max_steps=2):
        model = auto_arima(y, seasonal=False, stepwise=True, suppress_warnings=True)
    assert isinstance(model, ARIMA)
    assert np.isfinite(model.aic())
    assert model.predict(n_periods=3).shape == (3,)


def test_auto_arima_return_valid_fits_and_oob():
    y = _make_series(100, seed=3)
    fits = auto_arima(
        y,
        seasonal=False,
        max_p=2,
        max_q=2,
        stepwise=False,
        return_valid_fits=True,
        out_of_sample_size=10,
        information_criterion="oob",
        scoring="mse",
        n_jobs=-1,
    )
    assert isinstance(fits, list)
    assert len(fits) >= 1
    assert all(isinstance(m, ARIMA) for m in fits)


def test_auto_arima_estimator_and_pipeline():
    y = _make_series(90, seed=4)

    class _ScaleByTen:
        def fit(self, y, X=None):
            return self

        def transform(self, y, X=None):
            return np.asarray(y, dtype=np.float64) / 10.0, X

        def inverse_transform(self, y):
            return np.asarray(y, dtype=np.float64) * 10.0

    est = AutoARIMA(seasonal=False, max_p=2, max_q=2, stepwise=True)
    est.fit(y)
    assert est.predict(n_periods=4).shape == (4,)

    pipe = Pipeline([("scale", _ScaleByTen()), ("arima", AutoARIMA(seasonal=False, max_p=2, max_q=2))])
    pipe.fit(y)
    fc = pipe.predict(n_periods=4)
    assert fc.shape == (4,)


@pytest.mark.parity
def test_on_demand_summary_and_arima_res():
    y = _make_series(90, seed=5)
    model = ARIMA(order=(1, 0, 0), with_intercept=True).fit(y)
    summary = model.summary()
    assert "SARIMAX Results" in str(summary)
    assert model.arima_res_ is not None
    assert np.isclose(model.aic(), model.arima_res_.aic, rtol=1e-6, atol=1e-6)


@pytest.mark.parity
def test_unsupported_sarimax_kwargs_fallback_to_pmdarima():
    y = _make_series(90, seed=6)
    model = auto_arima(
        y,
        seasonal=False,
        start_p=1,
        start_q=1,
        max_p=1,
        max_q=1,
        stepwise=True,
        sarimax_kwargs={"simple_differencing": True},
    )
    assert model.predict(n_periods=3).shape == (3,)
