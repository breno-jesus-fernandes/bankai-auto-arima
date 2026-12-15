"""Phase 0 microbenchmark: Rust SARIMA log-likelihood vs statsmodels SARIMAX.loglike."""

from __future__ import annotations

import time

import numpy as np
import pmdarima as pm
from statsmodels.tsa.statespace.sarimax import SARIMAX

from bankai_auto_arima import sarima_loglike


def run_benchmark(n_evals: int = 1000) -> list[dict[str, float | str]]:
    cases = [
        (
            "wineind (0,1,2)(0,1,1)_12",
            np.ascontiguousarray(pm.datasets.load_wineind(), dtype=np.float64),
            (0, 1, 2),
            (0, 1, 1, 12),
            [],
            [-0.62, 0.14],
            [],
            [-0.48],
            4.5e6,
        ),
        (
            "wineind (1,1,1)(1,1,1)_12",
            np.ascontiguousarray(pm.datasets.load_wineind(), dtype=np.float64),
            (1, 1, 1),
            (1, 1, 1, 12),
            [0.35],
            [-0.45],
            [0.25],
            [-0.35],
            4.5e6,
        ),
        (
            "lynx (2,0,1)",
            np.ascontiguousarray(pm.datasets.load_lynx(), dtype=np.float64),
            (2, 0, 1),
            (0, 0, 0, 0),
            [1.1, -0.55],
            [0.2],
            [],
            [],
            1.0e5,
        ),
    ]

    results = []
    for name, y, order, seasonal_order, ar, ma, sar, sma, sigma2 in cases:
        params = np.asarray(ar + ma + sar + sma + [sigma2], dtype=np.float64)
        sm_model = SARIMAX(
            y,
            order=order,
            seasonal_order=seasonal_order,
            trend="n",
            enforce_stationarity=False,
            enforce_invertibility=False,
            concentrate_scale=False,
        )

        # Warmup & parity check
        sm_ll = float(sm_model.loglike(params))
        rs_ll = float(
            sarima_loglike(
                y, order, seasonal_order, ar, ma, sar, sma, sigma2, concentrate_scale=False
            )
        )
        abs_diff = abs(rs_ll - sm_ll)

        t0 = time.perf_counter()
        for _ in range(n_evals):
            sm_model.loglike(params)
        sm_ms = (time.perf_counter() - t0) * 1000.0 / n_evals

        t0 = time.perf_counter()
        for _ in range(n_evals):
            sarima_loglike(
                y, order, seasonal_order, ar, ma, sar, sma, sigma2, concentrate_scale=False
            )
        rs_ms = (time.perf_counter() - t0) * 1000.0 / n_evals

        speedup = sm_ms / rs_ms
        results.append(
            {
                "case": name,
                "statsmodels_ms": sm_ms,
                "rust_ms": rs_ms,
                "speedup": speedup,
                "abs_diff": abs_diff,
            }
        )
    return results


def main() -> None:
    results = run_benchmark(n_evals=1000)
    print(f"{'Case':<28} {'statsmodels (ms)':>16} {'Rust (ms)':>12} {'Speedup':>10} {'|diff|':>12}")
    print("-" * 82)
    for r in results:
        print(
            f"{r['case']:<28} {r['statsmodels_ms']:>16.4f} {r['rust_ms']:>12.4f} "
            f"{r['speedup']:>9.2f}x {r['abs_diff']:>12.3e}"
        )


if __name__ == "__main__":
    main()
