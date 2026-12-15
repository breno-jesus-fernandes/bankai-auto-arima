"""Phase 3/4 benchmark: bankai_auto_arima vs pmdarima.auto_arima."""

from __future__ import annotations

import time

import numpy as np
import pmdarima as pm

import bankai_auto_arima as baa


def run_auto_arima_benchmark() -> list[dict[str, float | str]]:
    cases = [
        ("wineind (m=12, stepwise)", pm.datasets.load_wineind(), 12, True),
        ("airpassengers (m=12, stepwise)", pm.datasets.load_airpassengers(), 12, True),
        ("lynx (m=1, stepwise)", pm.datasets.load_lynx(), 1, False),
    ]

    results = []
    for name, raw_y, m, seasonal in cases:
        y = np.ascontiguousarray(raw_y, dtype=np.float64)

        t0 = time.perf_counter()
        pm_fit = pm.auto_arima(
            y,
            m=m,
            seasonal=seasonal,
            stepwise=True,
            suppress_warnings=True,
            error_action="ignore",
        )
        pm_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        D = baa.nsdiffs(y, m=m, max_D=1, test="ocsb") if seasonal and m > 1 else 0
        y_for_d = y[m:] - y[:-m] if D >= 1 else y
        d = baa.ndiffs(y_for_d, alpha=0.05, test="kpss", max_d=2)
        rs_fit = baa.sarimax_search(
            y,
            d=d,
            D=D,
            m=m,
            seasonal=seasonal,
            stepwise=True,
            information_criterion="aic",
            n_jobs=-1,
        )
        rs_s = time.perf_counter() - t0

        results.append(
            {
                "case": name,
                "pmdarima_s": pm_s,
                "rust_s": rs_s,
                "speedup": pm_s / rs_s,
                "pm_order": f"{pm_fit.order}x{pm_fit.seasonal_order}",
                "rs_order": f"{rs_fit['order']}x{rs_fit['seasonal_order']}",
                "pm_aic": float(pm_fit.aic()),
                "rs_aic": float(rs_fit["aic"]),
            }
        )
    return results


def main() -> None:
    results = run_auto_arima_benchmark()
    print(
        f"{'Case':<30} {'pmdarima (s)':>12} {'Rust (s)':>10} {'Speedup':>9} "
        f"{'pm AIC':>10} {'rs AIC':>10}"
    )
    print("-" * 87)
    for r in results:
        print(
            f"{r['case']:<30} {r['pmdarima_s']:>12.3f} {r['rust_s']:>10.3f} "
            f"{r['speedup']:>8.2f}x {r['pm_aic']:>10.2f} {r['rs_aic']:>10.2f}  "
            f"({r['rs_order']} vs {r['pm_order']})"
        )


if __name__ == "__main__":
    main()
