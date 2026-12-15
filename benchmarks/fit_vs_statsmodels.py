"""Phase 2 benchmark: full SARIMAX fit() in Rust vs statsmodels SARIMAX.fit()."""

from __future__ import annotations

import time

import numpy as np
import pmdarima as pm
from statsmodels.tsa.statespace.sarimax import SARIMAX

import bankai_auto_arima as baa


def run_fit_benchmark(n_runs: int = 5) -> list[dict[str, float | str]]:
    cases = [
        (
            "wineind (0,1,2)(0,1,1)_12",
            np.ascontiguousarray(pm.datasets.load_wineind(), dtype=np.float64),
            (0, 1, 2),
            (0, 1, 1, 12),
            "c",
        ),
        (
            "airpassengers (1,1,1)(0,1,1)_12",
            np.ascontiguousarray(pm.datasets.load_airpassengers(), dtype=np.float64),
            (1, 1, 1),
            (0, 1, 1, 12),
            "n",
        ),
        (
            "lynx (2,0,1)",
            np.ascontiguousarray(pm.datasets.load_lynx(), dtype=np.float64),
            (2, 0, 1),
            (0, 0, 0, 0),
            "c",
        ),
    ]

    results = []
    for name, y, order, seasonal_order, trend in cases:
        sm_res = SARIMAX(y, order=order, seasonal_order=seasonal_order, trend=trend).fit(disp=False)
        rs_res = baa.sarimax_fit(y, order=order, seasonal_order=seasonal_order, trend=trend)

        t0 = time.perf_counter()
        for _ in range(n_runs):
            SARIMAX(y, order=order, seasonal_order=seasonal_order, trend=trend).fit(disp=False)
        sm_ms = (time.perf_counter() - t0) * 1000.0 / n_runs

        t0 = time.perf_counter()
        for _ in range(n_runs):
            baa.sarimax_fit(y, order=order, seasonal_order=seasonal_order, trend=trend)
        rs_ms = (time.perf_counter() - t0) * 1000.0 / n_runs

        results.append(
            {
                "case": name,
                "statsmodels_ms": sm_ms,
                "rust_ms": rs_ms,
                "speedup": sm_ms / rs_ms,
                "sm_aic": float(sm_res.aic),
                "rs_aic": float(rs_res["aic"]),
            }
        )
    return results


def main() -> None:
    results = run_fit_benchmark(n_runs=5)
    print(
        f"{'Case':<32} {'statsmodels (ms)':>16} {'Rust (ms)':>12} "
        f"{'Speedup':>10} {'sm AIC':>11} {'rs AIC':>11}"
    )
    print("-" * 98)
    for r in results:
        print(
            f"{r['case']:<32} {r['statsmodels_ms']:>16.2f} {r['rust_ms']:>12.2f} "
            f"{r['speedup']:>9.2f}x {r['sm_aic']:>11.3f} {r['rs_aic']:>11.3f}"
        )


if __name__ == "__main__":
    main()
