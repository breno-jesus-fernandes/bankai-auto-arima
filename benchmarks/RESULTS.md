# Benchmark Results — v0.2.0a6 Fair Apples-to-Apples Comparison (`bankai-auto-arima` vs Nixtla `statsforecast`)

Recorded on **Apple M1 (macOS ARM64, 8 physical cores)**, Python 3.11.11, `bankai-auto-arima 0.2.0a6`, `statsforecast 2.0.1`, `datasetsforecast 1.1.0`.

### Methodological Fairness Protocol (`benchmarks/bench_foresight_vs_statsforecast.py`)
1. **Matched `approximation` flag:** `statsforecast.models.AutoARIMA` defaults to `approximation=False`, whereas `bankai_auto_arima.AutoARIMA` defaults to `approximation=None` (auto CSS screening). All comparisons below explicitly lock **identical** `approximation=False` (Exact MLE) or **identical** `approximation=True` (CSS screening) on both engines.
2. **Symmetric steady-state warmup:** Both `statsforecast` (Numba JIT for exact and CSS codepaths) and `bankai-auto-arima` (Rayon thread pool and allocator) are warmed up prior to timing.

---

## 1. Full Lightweight Competition Suite — Mode `EXACT` (`approximation=False` on both, `n_jobs=-1`)

All **4,469 series** across 8 complete datasets (`M1`, `M3`, and `Tourism`), evaluating every stepwise candidate via exact Kalman MLE:

| Dataset (Full) | Series (`N`) | `m` | `h` | `statsforecast` (s) | `bankai` (s) | **Speedup** | `sf` MASE | **`bankai` MASE** | `sf` sMAPE | `bankai` sMAPE | Win / Loss / Tie (`bankai` vs `sf`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **M1-Yearly** | 181 | 1 | 6 | 6.908 | **0.033** | **209.72×** | **3.481** | 3.489 | **17.14%** | 17.22% | **41** / 34 / 106 |
| **M1-Quarterly** | 198 | 4 | 8 | 8.893 | **0.652** | **13.63×** | 1.718 | **1.712** | 17.69% | **17.39%** | 74 / 77 / 47 |
| **M1-Monthly** | 617 | 12 | 18 | 62.092 | **23.828** | **2.61×** | 1.114 | **1.110** | 16.22% | **16.15%** | 269 / 271 / 77 |
| **M3-Yearly** | 645 | 1 | 6 | 12.473 | **0.138** | **90.41×** | **2.889** | 3.014 | **16.76%** | 17.31% | 120 / 165 / 360 |
| **M3-Quarterly** | 756 | 4 | 8 | 28.122 | **2.180** | **12.90×** | 1.192 | **1.191** | 10.06% | **10.02%** | 282 / 292 / 182 |
| **M3-Monthly** | 1,428 | 12 | 18 | 207.776 | **106.742** | **1.95×** | 0.875 | **0.867** | **15.24%** | 15.39% | **645** / 631 / 152 |
| **TourismSmall** | 89 | 12 | 12 | 5.260 | **0.012** | **431.93×** | 1.205 | **1.115** | **28.77%** | 29.22% | 33 / 34 / 22 |
| **TourismLarge** | 555 | 12 | 12 | 228.541 | **83.303** | **2.74×** | 0.902 | **0.899** | 58.69% | **58.60%** | **183** / 179 / 193 |
| **Total (8 datasets)** | **4,469** | — | — | **560.065** | **216.888** | **2.58×** *(1.95×–12.90× for runs ≥1s)* | Wins 2/8 | **Wins 6/8** | Wins 4/8 | **Wins 4/8** | **1,647 / 1,683 / 1,139** |

---

## 2. Full Lightweight Competition Suite — Mode `APPROX` (`approximation=True` on both, `n_jobs=-1`)

Both engines use CSS candidate screening (`bankai` refits top-3 CSS candidates + baseline via exact Kalman MLE; `statsforecast` refits the single CSS winner):

| Dataset (Full) | Series (`N`) | `m` | `h` | `statsforecast` (s) | `bankai` (s) | **Speedup** | `sf` MASE | **`bankai` MASE** | `sf` sMAPE | `bankai` sMAPE | Win / Loss / Tie (`bankai` vs `sf`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **M1-Yearly** | 181 | 1 | 6 | 6.892 | **0.016** | **419.36×** | 3.589 | **3.479** | 17.79% | **17.18%** | **85** / 54 / 42 |
| **M1-Quarterly** | 198 | 4 | 8 | 8.962 | **0.248** | **36.17×** | 1.786 | **1.720** | 18.26% | **17.95%** | **89 / 89** / 20 |
| **M1-Monthly** | 617 | 12 | 18 | 25.793 | **5.717** | **4.51×** | 1.167 | **1.128** | **16.71%** | 17.17% | **290** / 284 / 43 |
| **M3-Yearly** | 645 | 1 | 6 | 15.782 | **0.080** | **196.90×** | **2.969** | 2.987 | **17.19%** | 17.23% | 229 / 244 / 172 |
| **M3-Quarterly** | 756 | 4 | 8 | 28.319 | **1.056** | **26.81×** | 1.255 | **1.191** | 10.59% | **10.21%** | **371** / 309 / 76 |
| **M3-Monthly** | 1,428 | 12 | 18 | 78.652 | **28.143** | **2.79×** | 0.897 | **0.881** | **15.62%** | 15.86% | **678** / 675 / 75 |
| **TourismSmall** | 89 | 12 | 12 | 5.644 | **0.007** | **782.31×** | 1.210 | **1.119** | 29.42% | **29.32%** | 39 / 44 / 6 |
| **TourismLarge** | 555 | 12 | 12 | 41.932 | **18.259** | **2.30×** | **0.904** | **0.904** | **58.63%** | 59.01% | 207 / 213 / 135 |
| **Total (8 datasets)** | **4,469** | — | — | **211.976** | **53.526** | **3.96×** *(2.30×–26.81× for runs ≥1s)* | Wins 1/8 | **Wins 6/8 (+1 tie)** | Wins 4/8 | **Wins 4/8** | **1,988 / 1,912 / 569** |

---

## 3. Root-Cause Diagnostics of Residual Differences (`bankai` vs `statsforecast`)

1. **Resolution of the prior `sMAPE`/`MASE` asymmetry on monthly datasets (`M1-Monthly`, `M3-Monthly`, `TourismLarge`):** Previously, `bankai` ran with `approximation=None` (activating CSS screening for `m=12, n>=60`) against `statsforecast`'s default `approximation=False`. Under matched `approximation=False`, `bankai` beats `statsforecast` on `MASE` across all three (`1.110` vs `1.114`, `0.867` vs `0.875`, and `0.899` vs `0.902`).
2. **`M3-Yearly` (`3.014` vs `2.889` MASE) & `M3-Quarterly` divergences:**
   - **Double-trimming bug in `statsforecast.arima.ndiffs` (`arima.py:1348`):** `x = diff(x, 1, 1)[1:]` discards the first differenced value `y[1] - y[0]` when testing `d=1 -> d=2` (because `diff(x, 1, 1)` already stripped the leading `NaN`). On 25 short series in `M3-Yearly` (e.g., `Y49`, `n=14`, true KPSS `p=0.0454` vs trimmed `p=0.0514`; `Y168`, `n=41`, true `p=0.0482` vs trimmed `p=0.0569`), `bankai` follows exact R `forecast::ndiffs` (`d=2`) while `statsforecast` stops at `d=1`. On those 25 series alone, `MASE` is `3.887` vs `2.406` (whereas on `M3-Quarterly` `Q585/Q607/Q608`, the same `statsforecast` bug over-differences to `d=2`, yielding `MASE 4.46–5.00` vs `bankai`'s `1.76–2.36`).
   - **Broken MA root inversion in `statsforecast.arima.arima` (`arima.py:276`):** `if any(ind): return ma` returns early instead of inverting roots inside the unit circle. On `Y172` (`n=35`), `statsforecast` stalls at a non-invertible local minimum (`ma1=-1.1524`, `llf=-190.76`, `AICc=388.34`), whereas `bankai` converges to the true invertible MLE (`llf=-188.32`, `AICc=383.46`, matching `statsmodels.tsa.SARIMAX` `llf=-188.31`, `AICc=383.44`).
3. **`TourismSmall` (`1.115` vs `1.205` MASE):** `statsforecast` (`arima.py:1466`) disables seasonal differencing when `len(x) <= 2 * m` (`n=24, m=12`), forcing `D=0`, whereas `bankai` follows R's 2-complete-cycle threshold (`n >= 2 * m`), selecting `D=1` (`MASE 1.07` vs `3.81` on `vic-hol`).

---

## 4. CI Panel Gate (`benchmarks/ci_gate.py`, 20 seasonal monthly series, `m=12, h=12`, `approximation=False`)

| Engine | Wall-clock (s) | Speedup | sMAPE |
| --- | ---: | ---: | ---: |
| `statsforecast` (`n_jobs=-1`, `approximation=False`, warmed up) | 6.078 | 1.00× | 0.91% |
| `bankai-auto-arima` (`n_jobs=-1`, `approximation=False`, warmed up) | **1.261** | **4.82×** | **0.90%** |

## 5. Reproducibility (100 M3-Monthly series, `level=[80, 95]`)

Verified across all forecast and prediction-interval columns (`AutoARIMA`, `lo-80`, `hi-80`, `lo-95`, `hi-95`):

| Comparison | Max abs diff | Bit-identical |
| --- | ---: | :---: |
| Parallel Run 1 vs Run 2 (`n_jobs=-1`) | `0.000e+00` | Yes |
| Parallel (`n_jobs=-1`) vs Serial (`n_jobs=1`) | `0.000e+00` | Yes |
