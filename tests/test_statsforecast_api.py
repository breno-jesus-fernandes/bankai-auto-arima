import numpy as np
import pandas as pd
import pytest

from bankai_auto_arima import AutoARIMA, StatsForecast


def _make_panel_df(n_series: int = 6, n_obs: int = 60, freq: str = "MS", seed: int = 42):
    rng = np.random.default_rng(seed)
    rows = []
    dates = pd.date_range("2020-01-01", periods=n_obs, freq=freq)
    t = np.arange(n_obs, dtype=np.float64)
    for i in range(n_series):
        y = 30.0 + 5.0 * i + 0.25 * t + 6.0 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(0, 1, n_obs)
        for d, v in zip(dates, y):
            rows.append((f"S{i}", d, float(v)))
    return pd.DataFrame(rows, columns=["unique_id", "ds", "y"])


def test_statsforecast_fit_predict_and_forecast_datetime():
    df = _make_panel_df(n_series=4, n_obs=60, freq="MS")
    sf = StatsForecast(
        models=[
            AutoARIMA(season_length=12, max_p=2, max_q=2, alias="AutoARIMA"),
            AutoARIMA(season_length=12, max_p=1, max_q=1, ic="bic", alias="AutoARIMA_BIC"),
        ],
        freq="MS",
        n_jobs=-1,
    )

    sf.fit(df)
    pred = sf.predict(h=6, level=[80, 95])
    assert len(pred) == 4 * 6
    expected_cols = {
        "unique_id",
        "ds",
        "AutoARIMA",
        "AutoARIMA-lo-80",
        "AutoARIMA-hi-80",
        "AutoARIMA-lo-95",
        "AutoARIMA-hi-95",
        "AutoARIMA_BIC",
        "AutoARIMA_BIC-lo-80",
        "AutoARIMA_BIC-hi-80",
        "AutoARIMA_BIC-lo-95",
        "AutoARIMA_BIC-hi-95",
    }
    assert set(pred.columns) == expected_cols
    assert np.all(pred["AutoARIMA-lo-95"] < pred["AutoARIMA"])
    assert np.all(pred["AutoARIMA"] < pred["AutoARIMA-hi-95"])

    # Direct forecast(..., fitted=True)
    fc = sf.forecast(h=6, df=df, level=[80], fitted=True)
    assert len(fc) == 4 * 6
    assert np.allclose(fc["AutoARIMA"].to_numpy(), pred["AutoARIMA"].to_numpy(), rtol=1e-12)
    fitted_df = sf.forecast_fitted_values()
    assert len(fitted_df) == len(df)
    assert "AutoARIMA" in fitted_df.columns


def test_statsforecast_integer_ds_and_serial_vs_parallel():
    rng = np.random.default_rng(9)
    rows = []
    for i in range(4):
        y = np.cumsum(rng.normal(0.1, 1.0, size=48))
        for t, v in enumerate(y, start=1):
            rows.append((f"id_{i}", t, float(v)))
    df = pd.DataFrame(rows, columns=["unique_id", "ds", "y"])

    fc_serial = StatsForecast(
        models=[AutoARIMA(season_length=4, max_p=2, max_q=2)], freq=1, n_jobs=1
    ).forecast(h=4, df=df)
    fc_par = StatsForecast(
        models=[AutoARIMA(season_length=4, max_p=2, max_q=2)], freq=1, n_jobs=-1
    ).forecast(h=4, df=df)

    assert np.array_equal(fc_serial["ds"].to_numpy(), fc_par["ds"].to_numpy())
    assert np.allclose(fc_serial["AutoARIMA"].to_numpy(), fc_par["AutoARIMA"].to_numpy(), rtol=1e-12)


def test_statsforecast_cross_validation():
    df = _make_panel_df(n_series=3, n_obs=60, freq="MS")
    sf = StatsForecast(models=[AutoARIMA(season_length=12, max_p=1, max_q=1)], freq="MS", n_jobs=-1)
    cv = sf.cross_validation(h=4, df=df, n_windows=2, step_size=4, level=[80])
    assert len(cv) == 3 * 2 * 4
    assert {"unique_id", "ds", "cutoff", "y", "AutoARIMA", "AutoARIMA-lo-80", "AutoARIMA-hi-80"} <= set(
        cv.columns
    )


def test_statsforecast_validation_errors():
    with pytest.raises(ValueError, match="non-empty"):
        StatsForecast(models=[], freq="MS")
    with pytest.raises(TypeError, match="Unsupported model"):
        StatsForecast(models=["bad"], freq="MS")  # type: ignore[list-item]

    sf = StatsForecast(models=[AutoARIMA()], freq="MS")
    with pytest.raises(ValueError, match="not been fitted"):
        sf.predict(h=3)
    with pytest.raises(ValueError, match="df must be provided"):
        sf.fit()
    with pytest.raises(ValueError, match="forecast_fitted_values"):
        sf.forecast_fitted_values()
    with pytest.raises(KeyError, match="unique_id"):
        sf.fit(pd.DataFrame({"a": [1, 2], "ds": [1, 2], "y": [1.0, 2.0]}))
    with pytest.raises(TypeError, match="pandas DataFrame"):
        sf.fit("not_a_df")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="empty"):
        sf.fit(pd.DataFrame(columns=["unique_id", "ds", "y"]))
    with pytest.raises(ValueError, match="df must be provided"):
        sf.forecast(h=3)
    with pytest.raises(ValueError, match="df must be provided"):
        sf.cross_validation(h=3)

    df_ok = _make_panel_df(n_series=2, n_obs=30, freq="MS")
    sf.fit(df_ok)
    with pytest.raises(ValueError, match="positive integer"):
        sf.predict(h=0)
    with pytest.raises(ValueError, match="positive integer"):
        sf.forecast(h=0, df=df_ok)
    with pytest.raises(ValueError, match="positive integers"):
        sf.cross_validation(h=0, df=df_ok)
    with pytest.raises(ValueError, match="No valid cross-validation"):
        sf.cross_validation(h=28, df=df_ok, n_windows=1)


def test_statsforecast_staggered_end_dates():
    dates_a = pd.date_range("2020-01-01", periods=36, freq="MS")
    dates_b = pd.date_range("2020-06-01", periods=36, freq="MS")
    df = pd.concat(
        [
            pd.DataFrame({"unique_id": "A", "ds": dates_a, "y": np.linspace(10.0, 40.0, 36)}),
            pd.DataFrame({"unique_id": "B", "ds": dates_b, "y": np.linspace(20.0, 50.0, 36)}),
        ],
        ignore_index=True,
    )
    sf = StatsForecast(models=[AutoARIMA(season_length=1, max_p=1, max_q=1)], freq="MS", n_jobs=1)
    fc = sf.forecast(h=3, df=df)
    assert fc.loc[fc["unique_id"] == "A", "ds"].iloc[0] == pd.Timestamp("2023-01-01")
    assert fc.loc[fc["unique_id"] == "B", "ds"].iloc[0] == pd.Timestamp("2023-06-01")
