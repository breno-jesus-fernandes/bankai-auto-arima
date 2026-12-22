# Changelog

All notable changes to `bankai-auto-arima` are documented in this file.
This project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] — 2026-12-22 (First Production/Stable Release)

### Added
- **Fixed-order `ARIMA` estimator (`ARIMA` / `fit_arima_fixed`):** supports explicit `order=(p, d, q)`, `seasonal_order=(P, D, Q, m)`, `include_mean`, `include_drift`, and `method ∈ {"CSS-ML", "ML", "CSS"}` (including pure Kalman `ML` initialized from zero without CSS warm-start).
- **Full parameter & search metadata exposure:** `ar`, `ma`, `sar`, `sma`, `constant`, `has_constant`, `llf`, `sigma2`, `aic`, `aicc`, `bic`, and `n_models_evaluated` on `FittedAutoArima`, plus tabular `FittedPanel.summary()`.
- **Clean-room governance & documentation:** added `PROVENANCE.md`, `CONTRIBUTING.md`, `CITATION.cff`, MkDocs documentation site (`mkdocs.yml`, `docs/`), reusable differential test suite guide, and auditable Git + session log extraction script (`scripts/extract_section9_audit.py`).

### Changed
- **Canonical R `approximation=None` rule:** aligned default approximation threshold from `n > 150 || (m >= 12 && n >= 60)` to canonical Hyndman & Khandakar (`n > 150 || m > 12`).
- **Bit-identical single-series vs panel determinism:** parallel candidate evaluation in `AutoARIMA.fit(n_jobs=-1)` now applies canonical *first-improvement* selection, guaranteeing `0.0` numerical difference against `StatsForecast(n_jobs=-1).fit(df)`.
- **PyPI status:** promoted package classifier from `3 - Alpha` to `5 - Production/Stable`.

### Fixed
- **`nsdiffs(test="seas")` two-period guard:** aligned `seas_strength_estimate` to R `forecast::nsdiffs` (`n <= 2 * m` returns `D = 0`), lifting `TourismSmall` seasonal differencing agreement with R 4.6.1 from `31.5%` to `100.0%` (`89/89` series).

## [0.2.0a7] — 2026-12-19
- Pre-release packaging Etapa 1 fixes (`9377034`) for benchmark verification.

## [0.2.0a6] — 2026-12-17
- Aligned MA root modulus threshold (`1.001`) and pure-AR fallback on over-differenced `d = 2` series, fixing forecast collapse on long `I(1)` series.

## [0.2.0a5] — 2026-12-16
- Differenced $r$-state companion Kalman filter, preallocated CSS/Kalman scratch buffers, top-3 + baseline exact MLE refit, and zero-copy `(y_flat, indptr)` Rayon panel engine.

## [0.1.0a1] — 2026-12-14
- Initial pure-Rust SARIMA core with PyO3 `abi3-py311` bindings and Nixtla `StatsForecast`-compatible API.
