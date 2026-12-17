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

Bankai Auto ARIMA is a high-performance implementation of **AutoARIMA** with a native pure-Rust core (no LAPACK) and a **Nixtla `StatsForecast`-style DataFrame API** (`unique_id`, `ds`, `y`). All differencing, seasonal/unit-root tests, $O(n(p+q))$ CSS screening, differenced $r$-state sparse Kalman MLE, L-BFGS optimization, forecasting, and multi-series panel parallelism run in Rust (`PyO3` + `rust-numpy` zero-copy arrays + `Rayon`) with the GIL released.

In the [Foresight / M-Competition benchmarks](benchmarks/RESULTS.md) against warmed-up Nixtla `statsforecast` (`n_jobs=-1`, 50-series RAM-safe subsets), `bankai-auto-arima` ran **4.19× faster** on **M3-Monthly** (`1.70s` vs `7.14s`, sMAPE `8.58%` vs `8.60%`), **19.77× faster** on **M3-Quarterly** (`0.23s` vs `4.53s`), **14.70× faster** on **M4-Monthly** (`1.01s` vs `14.89s`), and **12.60× faster** on **TourismSmall** (`0.33s` vs `4.15s`, sMAPE `29.53%` vs `29.80%`). Speedup depends on the hardware used.

⚠️ Bankai Auto ARIMA is currently in Alpha (`0.2.0a3`). The API may change.

## Install

Python 3.11 or newer is required. Install the alpha release from PyPI with:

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

You can also run `sf.forecast(h=12, df=df, level=[80, 95], fitted=True)` in a single pass, `sf.cross_validation(h=12, df=df, n_windows=2)`, or use `AutoARIMA(season_length=12).forecast(y, h=12, level=[80, 95])` directly on a 1-D NumPy array.

## Python API

- `StatsForecast(models, freq, n_jobs=-1, df=None)` — multi-series panel orchestrator with `fit(df)`, `predict(h, level=...)`, `forecast(h, df=..., level=..., fitted=...)`, `forecast_fitted_values()`, and `cross_validation(h, df=..., n_windows=..., step_size=...)`.
- `AutoARIMA(season_length=1, ic="aicc", stepwise=True, approximation=None, seasonal_test="seas", test="kpss", allowdrift=True, allowmean=True, blambda=None, biasadj=False, alias="AutoARIMA", ...)` — standalone and panel-compatible AutoARIMA model.
- `ndiffs(x, alpha=0.05, test="kpss", max_d=2)` — unit-root tests (`"kpss"`, `"adf"`, `"pp"`).
- `nsdiffs(x, m, max_D=1, test="seas")` — seasonal differencing tests (`"seas"`, `"ocsb"`, `"ch"`).

## Development

To run the test suites, coverage, security audits, and benchmarks from the repository root:

```bash
cargo test --locked
uv run --no-sync pytest -q --cov=bankai_auto_arima
cargo deny check advisories licenses bans sources
uv run --no-sync python benchmarks/bench_foresight_vs_statsforecast.py
```

Full benchmark tables are available in [benchmarks/RESULTS.md](benchmarks/RESULTS.md), and a RAM-safe reproducible Foresight / M3 / M4 / Tourism notebook is included in [notebooks/benchmark_foresight_m3_m4.ipynb](notebooks/benchmark_foresight_m3_m4.ipynb).

## References

- Hyndman, R. J., and Khandakar, Y. (2008). [Automatic Time Series Forecasting: The forecast Package for R](https://doi.org/10.18637/jss.v027.i03). *Journal of Statistical Software*, 27(3), 1–22.
- Gardner, G., Harvey, A. C., and Phillips, G. D. A. (1980). Algorithm AS 154: An Algorithm for Exact Maximum Likelihood Estimation of Autoregressive-Moving Average Models by Means of Kalman Filtering. *Applied Statistics*, 29(3), 311–322.
- Nixtla [StatsForecast](https://github.com/Nixtla/statsforecast) and [DatasetsForecast](https://github.com/Nixtla/datasetsforecast).

## License

See [LICENSE](LICENSE).
