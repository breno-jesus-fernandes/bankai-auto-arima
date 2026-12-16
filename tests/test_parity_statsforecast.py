"""Parity & accuracy tests comparing bankai-auto-arima against Nixtla statsforecast."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bankai_auto_arima import AutoARIMA as BankaiAutoARIMA
from bankai_auto_arima import StatsForecast as BankaiStatsForecast


def _smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.abs(y_true) + np.abs(y_pred)
    denom = np.where(denom == 0.0, 1.0, denom)
    return float(200.0 * np.mean(np.abs(y_true - y_pred) / denom))


def _make_benchmark_panel(n_series: int = 8, n_train: int = 72, h: int = 12, seed: int = 2026):
    rng = np.random.default_rng(seed)
    n_total = n_train + h
    dates = pd.date_range("2018-01-01", periods=n_total, freq="MS")
    t = np.arange(n_total, dtype=np.float64)
    train_rows, test_rows = [], []
    for i in range(n_series):
        amp = 4.0 + 2.0 * (i % 4)
        slope = 0.2 * ((i % 3) + 1)
        eps = rng.normal(0.0, 1.2, size=n_total)
        ar = np.zeros(n_total, dtype=np.float64)
        for k in range(1, n_total):
            ar[k] = 0.4 * ar[k - 1] + eps[k]
        y = 50.0 + 10.0 * i + slope * t + amp * np.sin(2.0 * np.pi * t / 12.0) + ar
        uid = f"M_{i}"
        for k in range(n_train):
            train_rows.append((uid, dates[k], float(y[k])))
        for k in range(n_train, n_total):
            test_rows.append((uid, dates[k], float(y[k])))
    return (
        pd.DataFrame(train_rows, columns=["unique_id", "ds", "y"]),
        pd.DataFrame(test_rows, columns=["unique_id", "ds", "y"]),
    )


@pytest.mark.parity
def test_schema_and_accuracy_parity_vs_nixtla_statsforecast():
    from statsforecast import StatsForecast as NixtlaSF
    from statsforecast.models import AutoARIMA as NixtlaAutoARIMA

    train_df, test_df = _make_benchmark_panel(n_series=8, n_train=72, h=12, seed=2026)

    nixtla_fc = NixtlaSF(
        models=[NixtlaAutoARIMA(season_length=12)],
        freq="MS",
        n_jobs=1,
    ).forecast(df=train_df, h=12, level=[80, 95])

    bankai_fc = BankaiStatsForecast(
        models=[BankaiAutoARIMA(season_length=12)],
        freq="MS",
        n_jobs=-1,
    ).forecast(df=train_df, h=12, level=[80, 95])

    # Exact column schema & ordering parity
    nixtla_fc = nixtla_fc.reset_index(drop=False) if "unique_id" not in nixtla_fc.columns else nixtla_fc
    assert list(bankai_fc.columns) == [
        "unique_id",
        "ds",
        "AutoARIMA",
        "AutoARIMA-lo-80",
        "AutoARIMA-hi-80",
        "AutoARIMA-lo-95",
        "AutoARIMA-hi-95",
    ]
    assert len(bankai_fc) == len(nixtla_fc) == len(test_df)

    # Align on (unique_id, ds) and compare sMAPE
    merged = test_df.merge(
        bankai_fc[["unique_id", "ds", "AutoARIMA"]].rename(columns={"AutoARIMA": "bankai"}),
        on=["unique_id", "ds"],
    ).merge(
        nixtla_fc[["unique_id", "ds", "AutoARIMA"]].rename(columns={"AutoARIMA": "nixtla"}),
        on=["unique_id", "ds"],
    )

    smape_bankai = _smape(merged["y"].to_numpy(), merged["bankai"].to_numpy())
    smape_nixtla = _smape(merged["y"].to_numpy(), merged["nixtla"].to_numpy())
    assert smape_bankai <= smape_nixtla * 1.25 + 1.0, (
        f"Accuracy gap too large: bankai sMAPE={smape_bankai:.3f}%, nixtla sMAPE={smape_nixtla:.3f}%"
    )
