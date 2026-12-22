# Clean-Room Provenance & Licensing Statement (`PROVENANCE.md`)

`bankai-auto-arima` is licensed under the **MIT License** ([LICENSE](LICENSE)).

## 1. Clean-Room Implementation Basis

All numerical, statistical, optimization, and state-space algorithms in `src/` are written from scratch in **pure Rust (Edition 2024)** with zero LAPACK/Fortran dependencies, directly from peer-reviewed mathematical formulations:

- **Automatic ARIMA order selection & unit-root/seasonal testing:** Hyndman, R. J., & Khandakar, Y. (2008). *Automatic Time Series Forecasting: The `forecast` Package for R*. Journal of Statistical Software, 27(3), 1–22.
- **Exact SARIMA state-space & concentrated Kalman log-likelihood:** Gardner, G., Harvey, A. C., & Phillips, G. D. A. (1980). *Algorithm AS 154: An Algorithm for Exact Maximum Likelihood Estimation of Autoregressive-Moving Average Models by Means of Kalman Filtering*. Applied Statistics, 29(3), 311–322; Jones, R. H. (1980). *Maximum Likelihood Fitting of ARMA Models to Time Series With Missing Observations*. Technometrics, 22(3), 389–395.
- **Stationarity & seasonality tests:** Kwiatkowski et al. (1992, KPSS), Dickey & Fuller (1979, ADF), Phillips & Perron (1988, PP), Osborn et al. (1988, OCSB), Canova & Hansen (1995, CH), and Cleveland et al. (1990, STL seasonal strength).
- **Stationarity/invertibility parameter constraints:** Monahan, J. F. (1984). *A Note on Enforcing Stationarity in Autoregressive-Moving Average Models*. Biometrika, 71(2), 403–404; Jones (1980).
- **Quasi-Newton optimization:** Nocedal, J., & Wright, S. J. (2006). *Numerical Optimization* (2nd ed.), Chapter 7 (Limited-Memory BFGS with backtracking Armijo line search).

## 2. Differential Oracle Policy (Zero GPL Derivation)

- **Zero GPL code derivation:** No source code, line-by-line translations, or derivative works from GPL-licensed packages or crates (including R's `forecast`, R's `stats` C sources, or GPL Rust crates such as `rustima`) are copied or derived in this repository.
- **Permissive API compatibility:** The Python API (`AutoARIMA`, `StatsForecast`, `ARIMA`, `ndiffs`, `nsdiffs`) mirrors Nixtla's `statsforecast` (Apache-2.0) interface conventions for drop-in usability.
- **Differential testing:** Numerical outputs from `statsforecast` (Apache-2.0), `statsmodels` (BSD-3-Clause), and published/tabulated R `forecast` outputs are used strictly as black-box numerical oracles in tests to verify likelihood, forecast, and interval equivalence.
- **Dependency compliance:** Every Rust dependency in `Cargo.lock` is continuously audited via `cargo deny check advisories licenses bans sources` in CI (`.github/workflows/security.yml`), permitting only MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, ISC, and Unicode-3.0 licenses.

## 3. API Compatibility & Explicitly Unsupported Features (`v1.0.0`)

### Supported in `v1.0.0`
- `AutoARIMA` (stepwise and grid search; `ic ∈ {"aicc", "aic", "bic"}`; `approximation ∈ {None, False, True}` following canonical `n > 150 || m > 12`; `test ∈ {"kpss", "adf", "pp"}`; `seasonal_test ∈ {"seas", "ocsb", "ch"}`; Box–Cox `blambda` and `biasadj`; `truncate`; `allowdrift`; `allowmean`; `nmodels`; analytical 80%/95% and arbitrary prediction intervals).
- `ARIMA` / `fit_arima_fixed` (fixed-order `SARIMA(p,d,q)(P,D,Q)[m]` with `method ∈ {"CSS-ML", "ML", "CSS"}`, full parameter inspection `ar`, `ma`, `sar`, `sma`, `constant`, `has_constant`, `llf`, `sigma2`, `aic`, `aicc`, `bic`, `n_models_evaluated`).
- `StatsForecast` panel orchestrator (`fit`, `predict`, `forecast`, `forecast_fitted_values`, `cross_validation`, `FittedPanel.summary()`), with zero-copy `(y_flat, indptr)` Rayon parallelism and bit-identical single-series vs panel determinism.
- Standalone `ndiffs` and `nsdiffs` functions.

### Explicitly Unsupported in `v1.0.0`
- **Exogenous regressors (`X` / `X_df`, ARIMAX / regression with ARIMA errors):** accepted in method signatures for API compatibility but not yet evaluated by the native Rust core.
- **Conformal prediction interval wrappers (`prediction_intervals`):** only analytical Gaussian / Box–Cox psi-weight prediction intervals are computed natively.
- **Streaming / online state updates** without refitting.
