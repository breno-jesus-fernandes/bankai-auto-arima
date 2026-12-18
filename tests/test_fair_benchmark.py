"""TDD tests ensuring fair apples-to-apples benchmarking between bankai and statsforecast."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsforecast")

_BENCH_PATH = Path(__file__).resolve().parents[1] / "benchmarks" / "bench_foresight_vs_statsforecast.py"
_SPEC = importlib.util.spec_from_file_location("bench_foresight_vs_statsforecast", _BENCH_PATH)
assert _SPEC is not None and _SPEC.loader is not None
bench = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = bench
_SPEC.loader.exec_module(bench)


def _synthetic_seasonal_panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(42)
    n_train, h = 72, 6
    n_total = n_train + h
    dates = pd.date_range("2018-01-01", periods=n_total, freq="MS")
    t = np.arange(n_total, dtype=np.float64)
    tr_rows, te_rows = [], []
    for i in range(4):
        y = 100.0 + 10.0 * i + 0.25 * t + 6.0 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(0.0, 0.8, n_total)
        uid = f"U{i}"
        for k in range(n_train):
            tr_rows.append((uid, dates[k], float(y[k])))
        for k in range(n_train, n_total):
            te_rows.append((uid, dates[k], float(y[k])))
    return (
        pd.DataFrame(tr_rows, columns=["unique_id", "ds", "y"]),
        pd.DataFrame(te_rows, columns=["unique_id", "ds", "y"]),
    )


def test_fair_benchmark_matches_explicit_approximation_and_reports_mase() -> None:
    train_df, test_df = _synthetic_seasonal_panel()
    bench.warmup_engines(season_lengths=(12,))

    for approx in (False, True):
        res = bench.run_case(
            name="synth_m12",
            train_df=train_df,
            test_df=test_df,
            season_length=12,
            freq="MS",
            h=6,
            approximation=approx,
            n_jobs=1,
            repeats=1,
        )
        assert res["approximation"] is approx
        assert res["n_jobs"] == 1
        assert res["n_series"] == 4
        assert res["statsforecast_s"] > 0.0
        assert res["bankai_s"] > 0.0
        assert np.isfinite(res["statsforecast_mase"])
        assert np.isfinite(res["bankai_mase"])
        assert np.isfinite(res["statsforecast_smape"])
        assert np.isfinite(res["bankai_smape"])
        assert res["bankai_wins"] + res["sf_wins"] + res["ties"] == 4
