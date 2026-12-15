# Benchmark Results

Recorded on Apple Silicon (macOS ARM64), Python 3.11.11, `statsmodels 0.15.0`, `pmdarima 2.1.1`. Speedup depends on hardware and CPU core count.

## 1. Per-Evaluation SARIMA Log-Likelihood (`benchmarks/spike_vs_statsmodels.py`, 1,000 evals)

| Case | `statsmodels` (ms) | `bankai-auto-arima` (ms) | Speedup | `\|diff\|` |
| --- | ---: | ---: | ---: | ---: |
| `wineind (0,1,2)(0,1,1)_12` | 1.2611 | **0.2095** | **6.02×** | `2.274e-13` |
| `wineind (1,1,1)(1,1,1)_12` | 1.2729 | **0.2016** | **6.32×** | `1.137e-12` |
| `lynx (2,0,1)` | 0.0684 | **0.0050** | **13.61×** | `0.000e+00` |

## 2. Single-Model SARIMAX MLE Fit (`benchmarks/fit_vs_statsmodels.py`)

| Case | `statsmodels` (ms) | `bankai-auto-arima` (ms) | Speedup | `statsmodels` AIC | `bankai-auto-arima` AIC |
| --- | ---: | ---: | ---: | ---: | ---: |
| `wineind (0,1,2)(0,1,1)_12` | 70.86 | **23.69** | **2.99×** | 3066.787 | **3065.707** |
| `airpassengers (1,1,1)(0,1,1)_12` | 78.07 | **11.90** | **6.56×** | 1022.896 | **1022.896** |
| `lynx (2,0,1)` | 6.44 | **0.74** | **8.74×** | 1880.080 | **1879.459** |

## 3. Full `auto_arima` Stepwise Search (`benchmarks/auto_arima_vs_pmdarima.py`, `n_jobs=-1`)

| Series | `pmdarima` (s) | `bankai-auto-arima` (s) | Speedup | `pmdarima` AIC | `bankai-auto-arima` AIC |
| --- | ---: | ---: | ---: | ---: | ---: |
| `wineind (m=12, stepwise)` | 3.556 | **0.405** | **8.79×** | 3065.53 | **3065.51** |
| `airpassengers (m=12, stepwise)` | 2.265 | **1.430** | **1.58×** | 1017.85 | **1012.99** |
| `lynx (m=1, stepwise)` | 0.204 | **0.015** | **13.83×** | 1878.05 | **1864.19** |

## 4. Multi-Series Seasonal Batch (`benchmarks/m4_multi_series.py`, 10 monthly series, `n=120, m=12`)

| Engine | Total Time (s) | Speedup |
| --- | ---: | ---: |
| `pmdarima` | 82.12 | 1.00× |
| `bankai-auto-arima` (`n_jobs=-1`) | **7.23** | **11.36×** |
