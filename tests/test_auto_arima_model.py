import numpy as np
import pytest

from bankai_auto_arima import AutoARIMA


def _seasonal_series(n: int = 96, m: int = 12, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)
    return np.ascontiguousarray(
        50.0 + 0.3 * t + 8.0 * np.sin(2.0 * np.pi * t / m) + rng.normal(0.0, 1.0, size=n),
        dtype=np.float64,
    )


def test_auto_arima_fit_predict_and_in_sample():
    y = _seasonal_series(96, 12, seed=1)
    model = AutoARIMA(season_length=12, alias="MyARIMA", trace=True)
    assert repr(model) == "MyARIMA"

    model.fit(y)
    assert model.model_ is not None
    assert np.isfinite(model.model_.aic)
    assert np.isfinite(model.model_.aicc)
    assert np.isfinite(model.model_.bic)
    assert np.isfinite(model.model_.llf)

    pred = model.predict(h=6, level=[80, 95])
    assert set(pred.keys()) == {"mean", "lo-80", "hi-80", "lo-95", "hi-95"}
    assert pred["mean"].shape == (6,)
    assert np.all(pred["lo-95"] < pred["lo-80"])
    assert np.all(pred["lo-80"] < pred["mean"])
    assert np.all(pred["mean"] < pred["hi-80"])
    assert np.all(pred["hi-80"] < pred["hi-95"])

    ins = model.predict_in_sample(level=[95])
    assert ins["fitted"].shape == (96,)
    assert ins["fitted-lo-95"].shape == (96,)
    assert np.all(ins["fitted-lo-95"] < ins["fitted-hi-95"])


@pytest.mark.parametrize("ic", ["aic", "aicc", "bic"])
@pytest.mark.parametrize("approximation", [True, False])
def test_auto_arima_ic_and_approximation_modes(ic, approximation):
    y = _seasonal_series(84, 4, seed=2)
    out = AutoARIMA(
        season_length=4,
        max_p=2,
        max_q=2,
        ic=ic,
        approximation=approximation,
    ).forecast(y, h=4, level=[80], fitted=True)
    assert out["mean"].shape == (4,)
    assert out["fitted"].shape == (84,)
    assert np.all(np.isfinite(out["mean"]))


def test_auto_arima_grid_boxcox_truncate_and_edge_cases():
    y = _seasonal_series(100, 4, seed=3)
    # Grid search + Box-Cox + biasadj + truncate
    out = AutoARIMA(
        season_length=4,
        max_p=1,
        max_q=1,
        max_P=1,
        max_Q=1,
        stepwise=False,
        blambda=0.5,
        biasadj=True,
        truncate=72,
    ).forecast(y, h=4, level=[90])
    assert out["mean"].shape == (4,)
    assert np.all(out["mean"] > 0.0)

    # Constant & short series
    const = np.full(20, 5.0, dtype=np.float64)
    fc_const = AutoARIMA(season_length=1).forecast(const, h=3)
    assert np.allclose(fc_const["mean"], 5.0)

    short = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    fc_short = AutoARIMA(season_length=1).forecast(short, h=2)
    assert fc_short["mean"].shape == (2,)


def test_auto_arima_validation_errors():
    model = AutoARIMA()
    with pytest.raises(ValueError, match="not been fitted"):
        model.predict(h=3)
    with pytest.raises(ValueError, match="not been fitted"):
        model.predict_in_sample()

    y = _seasonal_series(40, 1, seed=4)
    model.fit(y)
    with pytest.raises(ValueError, match="in \\(0, 100\\)"):
        model.predict(h=3, level=[120])
