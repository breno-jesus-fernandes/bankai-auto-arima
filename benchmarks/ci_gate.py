"""CI benchmark gate: fails if bankai-auto-arima is slower than Nixtla statsforecast."""

from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
from statsforecast import StatsForecast as NixtlaSF
from statsforecast.models import AutoARIMA as NixtlaAutoARIMA

from bankai_auto_arima import AutoARIMA as BankaiAutoARIMA
from bankai_auto_arima import StatsForecast as BankaiSF


def _smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.abs(y_true) + np.abs(y_pred)
    denom = np.where(denom == 0.0, 1.0, denom)
    return float(200.0 * np.mean(np.abs(y_true - y_pred) / denom))


def _make_panel(n_series: int = 20, n_train: int = 84, h: int = 12, seed: int = 2026):
    rng = np.random.default_rng(seed)
    n_total = n_train + h
    dates = pd.date_range("2017-01-01", periods=n_total, freq="MS")
    t = np.arange(n_total, dtype=np.float64)
    train_rows, test_rows = [], []
    for i in range(n_series):
        amp = 4.0 + 1.5 * (i % 5)
        slope = 0.15 * ((i % 4) + 1)
        eps = rng.normal(0.0, 1.2, size=n_total)
        ar = np.zeros(n_total, dtype=np.float64)
        for k in range(1, n_total):
            ar[k] = 0.45 * ar[k - 1] + eps[k]
        y = 50.0 + 8.0 * i + slope * t + amp * np.sin(2.0 * np.pi * t / 12.0) + ar
        uid = f"S{i:02d}"
        for k in range(n_train):
            train_rows.append((uid, dates[k], float(y[k])))
        for k in range(n_train, n_total):
            test_rows.append((uid, dates[k], float(y[k])))
    return (
        pd.DataFrame(train_rows, columns=["unique_id", "ds", "y"]),
        pd.DataFrame(test_rows, columns=["unique_id", "ds", "y"]),
    )


def main() -> int:
    # Warm up both engines symmetrically (exact MLE mode: approximation=False on both)
    tiny_tr, _ = _make_panel(n_series=1, n_train=48, h=6, seed=1)
    NixtlaSF(
        models=[NixtlaAutoARIMA(season_length=12, approximation=False)],
        freq="MS",
        n_jobs=1,
    ).forecast(df=tiny_tr, h=6)
    BankaiSF(
        models=[BankaiAutoARIMA(season_length=12, approximation=False)],
        freq="MS",
        n_jobs=1,
    ).forecast(df=tiny_tr, h=6)

    train_df, test_df = _make_panel(n_series=20, n_train=84, h=12, seed=2026)

    t0 = time.perf_counter()
    nixtla_fc = NixtlaSF(
        models=[NixtlaAutoARIMA(season_length=12, approximation=False)],
        freq="MS",
        n_jobs=-1,
    ).forecast(df=train_df, h=12)
    nixtla_s = time.perf_counter() - t0
    if "unique_id" not in nixtla_fc.columns:
        nixtla_fc = nixtla_fc.reset_index()

    t0 = time.perf_counter()
    bankai_fc = BankaiSF(
        models=[BankaiAutoARIMA(season_length=12, approximation=False)],
        freq="MS",
        n_jobs=-1,
    ).forecast(df=train_df, h=12)
    bankai_s = time.perf_counter() - t0

    speedup = nixtla_s / bankai_s
    y_true = test_df.sort_values(["unique_id", "ds"])["y"].to_numpy()
    y_nixtla = nixtla_fc.sort_values(["unique_id", "ds"])["AutoARIMA"].to_numpy()
    y_bankai = bankai_fc.sort_values(["unique_id", "ds"])["AutoARIMA"].to_numpy()
    smape_nixtla = _smape(y_true, y_nixtla)
    smape_bankai = _smape(y_true, y_bankai)

    print(
        f"[gate:panel] 20 monthly series (m=12, h=12): "
        f"bankai={bankai_s:.3f}s, statsforecast={nixtla_s:.3f}s, speedup={speedup:.2f}x, "
        f"bankai_sMAPE={smape_bankai:.2f}%, sf_sMAPE={smape_nixtla:.2f}%"
    )

    if speedup < 1.0:
        print(f"::error::Performance regression vs statsforecast: speedup={speedup:.2f}x < 1.0x")
        return 1
    if smape_bankai > smape_nixtla * 1.25 + 1.0:
        print(
            f"::error::Accuracy regression vs statsforecast: "
            f"bankai={smape_bankai:.2f}% vs sf={smape_nixtla:.2f}%"
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
