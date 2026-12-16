"""Phase 5 benchmark: bankai-auto-arima vs Nixtla statsforecast on Foresight / M-competition subsets.

Uses RAM-safe subsets (default 50 series per dataset) of M3-Monthly, M3-Quarterly,
M4-Monthly, and TourismSmall via `datasetsforecast`.
"""

from __future__ import annotations

import os
import tempfile
import time

import numpy as np
import pandas as pd
from datasetsforecast.hierarchical import HierarchicalData
from datasetsforecast.m3 import M3
from datasetsforecast.m4 import M4
from statsforecast import StatsForecast as NixtlaSF
from statsforecast.models import AutoARIMA as NixtlaAutoARIMA

from bankai_auto_arima import AutoARIMA as BankaiAutoARIMA
from bankai_auto_arima import StatsForecast as BankaiSF


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.abs(y_true) + np.abs(y_pred)
    denom = np.where(denom == 0.0, 1.0, denom)
    return float(200.0 * np.mean(np.abs(y_true - y_pred) / denom))


def split_train_test(df: pd.DataFrame, h: int, max_series: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df[["unique_id", "ds", "y"]].dropna().sort_values(["unique_id", "ds"])
    uids = df["unique_id"].unique()[:max_series]
    sub = df[df["unique_id"].isin(uids)].copy()

    train_parts, test_parts = [], []
    for _, grp in sub.groupby("unique_id", sort=False):
        if len(grp) <= h + 12:
            continue
        train_parts.append(grp.iloc[:-h])
        test_parts.append(grp.iloc[-h:])
    return pd.concat(train_parts, ignore_index=True), pd.concat(test_parts, ignore_index=True)


def warmup_numba() -> None:
    """Warm up Numba JIT in statsforecast so we compare steady-state execution."""
    tiny = pd.DataFrame(
        {
            "unique_id": ["w"] * 36,
            "ds": np.arange(1, 37),
            "y": np.linspace(10.0, 30.0, 36) + np.sin(np.arange(36)),
        }
    )
    NixtlaSF(models=[NixtlaAutoARIMA(season_length=12)], freq=1, n_jobs=1).forecast(df=tiny, h=4)


def run_case(
    name: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    season_length: int,
    freq: str | int,
    h: int,
) -> dict[str, float | int | str]:
    n_series = train_df["unique_id"].nunique()

    t0 = time.perf_counter()
    nixtla_fc = NixtlaSF(
        models=[NixtlaAutoARIMA(season_length=season_length)],
        freq=freq,
        n_jobs=-1,
    ).forecast(df=train_df, h=h)
    nixtla_s = time.perf_counter() - t0
    if "unique_id" not in nixtla_fc.columns:
        nixtla_fc = nixtla_fc.reset_index()

    t0 = time.perf_counter()
    bankai_fc = BankaiSF(
        models=[BankaiAutoARIMA(season_length=season_length)],
        freq=freq,
        n_jobs=-1,
    ).forecast(df=train_df, h=h)
    bankai_s = time.perf_counter() - t0

    # Align by row order per series (handles both integer and timestamp ds cleanly)
    y_true = test_df.sort_values(["unique_id", "ds"])["y"].to_numpy(dtype=np.float64)
    y_nixtla = nixtla_fc.sort_values(["unique_id", "ds"])["AutoARIMA"].to_numpy(dtype=np.float64)
    y_bankai = bankai_fc.sort_values(["unique_id", "ds"])["AutoARIMA"].to_numpy(dtype=np.float64)

    return {
        "dataset": name,
        "n_series": n_series,
        "h": h,
        "statsforecast_s": nixtla_s,
        "bankai_s": bankai_s,
        "speedup": nixtla_s / bankai_s,
        "statsforecast_smape": smape(y_true, y_nixtla),
        "bankai_smape": smape(y_true, y_bankai),
    }


def main(max_series: int = 50) -> None:
    warmup_numba()
    data_dir = os.path.join(tempfile.gettempdir(), "bankai_foresight_data")
    os.makedirs(data_dir, exist_ok=True)

    datasets = []

    m3_m, *_ = M3.load(directory=data_dir, group="Monthly")
    datasets.append(("M3-Monthly (50)", *split_train_test(m3_m, h=18, max_series=max_series), 12, "MS", 18))

    m3_q, *_ = M3.load(directory=data_dir, group="Quarterly")
    datasets.append(("M3-Quarterly (50)", *split_train_test(m3_q, h=8, max_series=max_series), 4, "QS", 8))

    m4_m, *_ = M4.load(directory=data_dir, group="Monthly")
    m4_m["ds"] = m4_m["ds"].astype(int)
    datasets.append(("M4-Monthly (50)", *split_train_test(m4_m, h=18, max_series=max_series), 12, 1, 18))

    tour_y, _, _ = HierarchicalData.load(directory=data_dir, group="TourismSmall")
    tour_y["ds"] = pd.to_datetime(tour_y["ds"])
    datasets.append(("TourismSmall (50)", *split_train_test(tour_y, h=12, max_series=max_series), 12, "MS", 12))

    print(
        f"{'Dataset':<20} {'Series':>6} {'h':>3} {'statsforecast (s)':>18} "
        f"{'bankai (s)':>11} {'Speedup':>9} {'sf sMAPE':>10} {'bk sMAPE':>10}"
    )
    print("-" * 95)
    for name, tr, te, m, freq, h in datasets:
        r = run_case(name, tr, te, m, freq, h)
        print(
            f"{r['dataset']:<20} {r['n_series']:>6} {r['h']:>3} "
            f"{r['statsforecast_s']:>18.3f} {r['bankai_s']:>11.3f} "
            f"{r['speedup']:>8.2f}x {r['statsforecast_smape']:>9.2f}% "
            f"{r['bankai_smape']:>9.2f}%"
        )


if __name__ == "__main__":
    main()
