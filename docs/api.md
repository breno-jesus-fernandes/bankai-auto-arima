# API Reference & Supported Scope (`v1.0.0`)

## Public Classes & Functions

- `AutoARIMA(...)`: Hyndman–Khandakar (2008) automatic order selection with `approximation=None` following canonical `n > 150 || m > 12`.
- `ARIMA(order, seasonal_order, include_mean, include_drift, method="CSS-ML" | "ML" | "CSS", blambda=None, biasadj=False)`: fixed-order SARIMA estimation.
- `StatsForecast(models=[AutoARIMA(...)], freq=..., n_jobs=-1)`: multi-series panel orchestrator (`fit`, `predict`, `forecast`, `forecast_fitted_values`, `cross_validation`).
- `ndiffs(x, alpha=0.05, test="kpss" | "adf" | "pp", max_d=2)`: unit-root differencing order.
- `nsdiffs(x, m, max_D=1, test="seas" | "ocsb" | "ch")`: seasonal differencing order (matching R `stl()` `n > 2*m` guard).

## Fitted Model Metadata

Every fitted `FittedAutoArima` (`model.model_`) exposes:
- `order`, `seasonal_order`
- `ar`, `ma`, `sar`, `sma` (1-D NumPy arrays)
- `constant`, `has_constant`
- `llf`, `sigma2`, `aic`, `aicc`, `bic`
- `n_models_evaluated`

For panels, `sf._fitted_panels[0].summary()` returns a list of dictionaries with all fields above for every series.

## Explicitly Unsupported in `v1.0.0`

- Exogenous regressors (`X` / `X_df`, ARIMAX) are accepted in method signatures for compatibility but not evaluated by the Rust core.
- Conformal prediction interval wrappers (`prediction_intervals`) are not implemented; native analytical Gaussian / Box–Cox psi-weight intervals (`level=[80, 95]`, etc.) are supported.
