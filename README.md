# 🔥 Bankai Auto ARIMA
[![PyPI Latest Release](https://img.shields.io/pypi/v/bankai-auto-arima.svg)](https://pypi.org/project/bankai-auto-arima/)
[![Package Status](https://img.shields.io/pypi/status/bankai-auto-arima.svg)](https://pypi.org/project/bankai-auto-arima/)
[![Python versions](https://img.shields.io/pypi/pyversions/bankai-auto-arima.svg)](https://pypi.org/project/bankai-auto-arima/)
[![uv managed](https://img.shields.io/badge/uv-managed-blue)](https://docs.astral.sh/uv/)
[![Downloads](https://static.pepy.tech/badge/bankai-auto-arima)](https://pepy.tech/project/bankai-auto-arima)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![CI](https://github.com/breno-jesus-fernandes/bankai-auto-arima/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/breno-jesus-fernandes/bankai-auto-arima/actions/workflows/ci.yml)
[![Dependency security](https://github.com/breno-jesus-fernandes/bankai-auto-arima/actions/workflows/security.yml/badge.svg?branch=main)](https://github.com/breno-jesus-fernandes/bankai-auto-arima/actions/workflows/security.yml)
[![Coverage](https://codecov.io/gh/breno-jesus-fernandes/bankai-auto-arima/branch/main/graph/badge.svg)](https://codecov.io/gh/breno-jesus-fernandes/bankai-auto-arima)
[![GitHub Release](https://img.shields.io/github/v/release/breno-jesus-fernandes/bankai-auto-arima?include_prereleases)](https://github.com/breno-jesus-fernandes/bankai-auto-arima/releases)
[![PyPI deployment](https://img.shields.io/github/deployments/breno-jesus-fernandes/bankai-auto-arima/pypi?label=PyPI%20deployment)](https://github.com/breno-jesus-fernandes/bankai-auto-arima/deployments)
[![GitHub stars](https://img.shields.io/github/stars/breno-jesus-fernandes/bankai-auto-arima.svg?style=social)](https://github.com/breno-jesus-fernandes/bankai-auto-arima)

Bankai Auto ARIMA is a high-performance implementation of **AutoARIMA** with a native Rust core and a simple Python API. It automatically selects differencing and seasonal/non-seasonal ARIMA orders and forecasts panels of time series in parallel.

In the [122,012-series benchmark](https://github.com/breno-jesus-fernandes/bankai-auto-arima-benchmark) (M1, M3, M4, M5, Tourism, and VN1 on AWS), Bankai Auto ARIMA ran **8.6×–86× faster** and used **18.5×–44× less RAM** than the Python reference with equivalent forecast accuracy and 98% scaling efficiency up to 32 cores. Speedup depends on the hardware used.

> **Release `v1.0.0` (`Production/Stable`)** — Clean-room pure-Rust MIT implementation ([PROVENANCE.md](PROVENANCE.md)). For fixed-order SARIMA estimation (`CSS-ML`, pure `ML`, `CSS`), use `ARIMA` / `fit_arima_fixed`. Exogenous regressors (`X` / `X_df`) and conformal `prediction_intervals` wrappers are not supported in `v1.0.0`.

## Install

Python 3.11 or newer is required. Install from PyPI with:

```bash
python -m pip install bankai-auto-arima
```

## Quick start

Pass a long-format Pandas DataFrame with columns `unique_id`, `ds`, and `y` to `StatsForecast`:

```python
import numpy as np
import pandas as pd
from bankai_auto_arima import AutoARIMA, StatsForecast

dates = pd.date_range("2020-01-01", periods=60, freq="MS")
t = np.arange(60, dtype=np.float64)
df = pd.DataFrame({
    "unique_id": ["S1"] * 60 + ["S2"] * 60,
    "ds": list(dates) * 2,
    "y": list(50.0 + 0.3 * t + 6.0 * np.sin(2 * np.pi * t / 12))
       + list(80.0 + 0.2 * t + 4.0 * np.cos(2 * np.pi * t / 12)),
})

sf = StatsForecast(
    models=[AutoARIMA(season_length=12)],
    freq="MS",
    n_jobs=-1,
)
sf.fit(df)
forecasts = sf.predict(h=12, level=[80, 95])
print(forecasts.head())
```

Three settings answer different questions in this monthly example:

- `freq="MS"` — **When?** Each forecast is dated the first day of a month.
- `season_length=12` — **How long is one cycle?** An annual cycle spans 12 monthly observations.
- `h=12` — **How far ahead?** Forecast the next 12 months for each series. Set `h=3` to forecast just three months with the same annual cycle.

You can also run `sf.forecast(h=12, df=df, level=[80, 95], fitted=True)` in a single pass, `sf.cross_validation(h=12, df=df, n_windows=2)`, or use `AutoARIMA(season_length=12).forecast(y, h=12, level=[80, 95])` directly on a 1-D NumPy array.

## How AutoARIMA works

Bankai uses a variant of the **Hyndman–Khandakar algorithm for automatic ARIMA modelling**. It chooses the number of differences `d` before comparing the autoregressive order `p` and moving-average order `q`: changing `d` changes the data used to compute the [corrected Akaike information criterion (AICc)](https://otexts.com/fpp3/arima.html#sec-arima-estimation).

With the non-seasonal defaults (`season_length=1`, `stepwise=True`), the search works as follows. Bankai returns a mean model directly for constant inputs or series of one to three observations. It also skips the order search if differencing leaves a constant series.

1. **Choose `d`.** Start at `d=0`. If the KPSS test rejects stationarity at the 5% level, difference the series and test again, up to `max_d=2`.
2. **Fit the starting models.** When the data and order limits permit, try `ARIMA(0,d,0)`, `ARIMA(2,d,2)`, `ARIMA(1,d,0)` and `ARIMA(0,d,1)`. Include a mean for `d=0` or drift for `d=1`; in either case, also try `ARIMA(0,d,0)` without a constant. For `d=2`, omit the constant throughout. The fit with the lowest finite AICc becomes the current model.
3. **Search neighbouring orders.** Change `p`, `q`, or both by one in either direction, or toggle the constant when allowed. Both sequential and parallel candidate evaluations select the first neighbour in canonical order that improves the score, ensuring bit-identical results between single-series `AutoARIMA.fit(n_jobs=-1)` and panel `StatsForecast(n_jobs=-1).fit(df)`. Stop when no neighbour lowers the score or the search reaches its model budget (`nmodels=94` by default). A stepwise search can miss the global minimum.

![Grid of AR and MA orders showing the search from (2, 2) through (3, 3) to (4, 2).](https://otexts.com/fpp3/arima_files/figure-html/fig-ARMAgridsearch-1.png)

*[Figure 9.11: An illustrative example of the Hyndman-Khandakar stepwise search process](https://otexts.com/fpp3/arima.html#fig-ARMAgridsearch). Source: Hyndman & Athanasopoulos (2021).*

Read `p` down the grid and `q` across it. The orange dots are the starting models. In this example `(2,2)` has the lowest initial AICc; the black circles mark the successive winners `(2,2)`, `(3,3)` and `(4,2)`. The path depends on the data.

Two details matter when applying this example to Bankai (see the [differencing tests](src/stationarity.rs) and [model search](src/fast_arima.rs)):

- **Seasonality.** With seasonal modelling enabled and at least two complete cycles of length `m ≥ 2`, Bankai chooses `D` from seasonal strength by default. It applies any seasonal differences before testing for `d`, and also searches seasonal AR and MA orders `P` and `Q`. A mean is allowed at `d + D = 0` and drift at `d + D = 1`, unless disabled with `allowmean` or `allowdrift`; neither is allowed above one.
- **Approximate scoring.** By default (`approximation=None`), Bankai follows the canonical R `forecast::auto.arima` rule and uses conditional sum of squares (CSS) to screen candidates when there are more than 150 observations or an active season length greater than 12 (`n > 150 || m > 12`). It refits up to the three best candidates plus the zero-order baseline by exact Kalman maximum likelihood and selects the lowest refitted score. For fixed-order estimation without stepwise search, use `ARIMA(order=..., seasonal_order=..., method="CSS-ML" | "ML" | "CSS")`.

### From model selection to a forecast

![ARIMA workflow: inspect and transform the data, select a model manually or automatically, check the residuals, then refit or forecast.](https://otexts.com/fpp3/figs/arimaflowchart.png)

*[Figure 9.12: General process for forecasting using an ARIMA model](https://otexts.com/fpp3/arima.html#fig-arimaflowchart). Source: Hyndman & Athanasopoulos (2021).*

- **1–2 · Inspect and transform.** Plot the series to spot patterns and unusual observations. If its variance changes with its level, consider a Box–Cox transformation; pass your chosen `blambda` to `AutoARIMA`.
- **3–5 · Select and fit.** The manual route is to difference until the series appears stationary, use its autocorrelation (ACF) and partial autocorrelation (PACF) plots to suggest orders, and compare candidate fits by AICc. The automatic route is `model = AutoARIMA().fit(y)`, which uses the tests and search above.
- **6 · Check the residuals.** Inspect the residual ACF and run a test such as Ljung–Box. If autocorrelation remains, revisit the model and fit again.
- **7 · Forecast.** Once the residuals look like white noise, call `model.predict(h=12, level=[80, 95])` to obtain forecasts and prediction intervals.

**Try it: check a model for annual Nile River flow.** This example fits the series without a transformation. Install `statsmodels` for the sample data and the Ljung–Box test: `python -m pip install statsmodels`.

```python
from bankai_auto_arima import AutoARIMA
from statsmodels.datasets import nile
from statsmodels.stats.diagnostic import acorr_ljungbox

y = nile.load_pandas().data["volume"].to_numpy()
model = AutoARIMA().fit(y)
fit = model.model_
print("Order (p, d, q):", fit.order)
print("Seasonal order (P, D, Q, m):", fit.seasonal_order)
print(f"AICc: {fit.aicc:.2f}")

p, d, q = fit.order
residuals = y - model.predict_in_sample()["fitted"]
# Skip the first d observations used for differencing; p + q counts the fitted AR and MA terms.
test = acorr_ljungbox(residuals[d:], lags=[10], model_df=p + q)
p_value = test["lb_pvalue"].iloc[0]
print(f"Ljung–Box p-value: {p_value:.3f}")

if p_value < 0.05:
    print("The residuals show autocorrelation. Revisit the model.")
else:
    print("Forecast for the next 3 years:", model.predict(h=3)["mean"])
```

For the Nile series the p-value is about 0.31: the test finds no evidence of autocorrelation over the first ten lags. This supports using the model, but does not by itself establish forecast accuracy.

## Python API

- `StatsForecast(models, freq, n_jobs=-1, df=None)` — multi-series panel orchestrator with `fit(df)`, `predict(h, level=...)`, `forecast(h, df=..., level=..., fitted=...)`, `forecast_fitted_values()`, and `cross_validation(h, df=..., n_windows=..., step_size=...)`.
- `AutoARIMA(season_length=1, ic="aicc", stepwise=True, approximation=None, seasonal_test="seas", test="kpss", allowdrift=True, allowmean=True, blambda=None, biasadj=False, alias="AutoARIMA", ...)` — standalone and panel-compatible AutoARIMA model.
- `ndiffs(x, alpha=0.05, test="kpss", max_d=2)` — unit-root tests (`"kpss"`, `"adf"`, `"pp"`).
- `nsdiffs(x, m, max_D=1, test="seas")` — seasonal differencing tests (`"seas"`, `"ocsb"`, `"ch"`).

## Development

To run the test suites, coverage, and security audits from the repository root:

```bash
cargo test --locked
uv run --no-sync pytest -q --cov=bankai_auto_arima
cargo deny check advisories licenses bans sources
```

Full large-scale benchmarks, core-scaling charts, and reproducible Docker/AWS workflows are maintained in [bankai-auto-arima-benchmark](https://github.com/breno-jesus-fernandes/bankai-auto-arima-benchmark).

## References

- Hyndman, R. J., and Khandakar, Y. (2008). [Automatic Time Series Forecasting: The forecast Package for R](https://doi.org/10.18637/jss.v027.i03). *Journal of Statistical Software*, 27(3), 1–22.
- Hyndman, R. J., and Athanasopoulos, G. (2021). [*Forecasting: Principles and Practice*, 3rd ed., Chapter 9](https://otexts.com/fpp3/arima.html#sec-arima-r). OTexts, Melbourne, Australia. Source of Figures 9.11 and 9.12 and the modelling workflow above.
- Gardner, G., Harvey, A. C., and Phillips, G. D. A. (1980). Algorithm AS 154: An Algorithm for Exact Maximum Likelihood Estimation of Autoregressive-Moving Average Models by Means of Kalman Filtering. *Applied Statistics*, 29(3), 311–322.
- Nixtla [StatsForecast](https://github.com/Nixtla/statsforecast) and [DatasetsForecast](https://github.com/Nixtla/datasetsforecast).

## License

See [LICENSE](LICENSE).
