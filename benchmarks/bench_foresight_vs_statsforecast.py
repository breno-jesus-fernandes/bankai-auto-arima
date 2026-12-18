"""Fair apples-to-apples benchmark & ablation: bankai-auto-arima vs Nixtla statsforecast.

Guarantees methodological fairness across both engines:
1. Explicit `approximation` parity (`False` vs `False` for exact MLE; `True` vs `True` for CSS screening)
   instead of comparing `bankai(approximation=None)` against `statsforecast(approximation=False)`.
2. Symmetric steady-state warmup of BOTH `statsforecast` (Numba JIT for exact & CSS codepaths)
   and `bankai-auto-arima` (Rayon pool & allocator) prior to timing.
3. Alternating execution order across repeats with median wall-clock reporting.
4. Full accuracy & head-to-head series diagnostics: sMAPE, MASE (mean & p50), WAPE, Bias%,
   VN1 Score (`WAPE + |Bias%|`), win/tie/loss counts, and worst-diverging series inspection.
"""

from __future__ import annotations

import argparse
import gc
import os

os.environ.setdefault("PYTHONWARNINGS", "ignore")
from pathlib import Path
import statistics
import tempfile
import time
import urllib.request
import warnings
import zipfile
from typing import Any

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


def split_train_test(
    df: pd.DataFrame,
    h: int,
    max_series: int | None = 50,
    min_train_len: int = 12,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df[["unique_id", "ds", "y"]].dropna().sort_values(["unique_id", "ds"], kind="mergesort")
    counts = df.groupby("unique_id", sort=False).size()
    valid_uids = counts[counts >= h + min_train_len].index.to_numpy()
    if max_series is not None and max_series > 0 and len(valid_uids) > max_series:
        valid_uids = valid_uids[:max_series]

    sub = df[df["unique_id"].isin(valid_uids)].sort_values(["unique_id", "ds"], kind="mergesort").reset_index(drop=True)
    pos_from_end = sub.groupby("unique_id", sort=False).cumcount(ascending=False)
    is_test = pos_from_end < h
    train_df = sub.loc[~is_test].reset_index(drop=True)
    test_df = sub.loc[is_test].reset_index(drop=True)
    train_df["y"] = train_df["y"].astype(np.float64)
    test_df["y"] = test_df["y"].astype(np.float64)
    return train_df, test_df


def _load_m1_tsf(group: str, data_dir: Path) -> pd.DataFrame:
    urls = {
        "Monthly": ("4656159", "m1_monthly_dataset.zip"),
        "Quarterly": ("4656154", "m1_quarterly_dataset.zip"),
        "Yearly": ("4656193", "m1_yearly_dataset.zip"),
    }
    record_id, filename = urls[group]
    m1_dir = data_dir / "m1"
    m1_dir.mkdir(parents=True, exist_ok=True)
    zip_path = m1_dir / filename
    if not zip_path.exists():
        url = f"https://zenodo.org/records/{record_id}/files/{filename}?download=1"
        urllib.request.urlretrieve(url, zip_path)

    uids: list[str] = []
    ds_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    with zipfile.ZipFile(zip_path) as zf:
        tsf_name = next(name for name in zf.namelist() if name.endswith(".tsf"))
        in_data = False
        with zf.open(tsf_name) as fh:
            for raw_line in fh:
                line = raw_line.decode("latin-1").strip()
                if not line or line.startswith("#"):
                    continue
                if not in_data:
                    if line.lower() == "@data":
                        in_data = True
                    continue
                parts = line.split(":")
                if len(parts) < 2:
                    continue
                uid = parts[0].strip()
                vals = np.array(
                    [np.nan if v.strip() in ("", "?") else float(v) for v in parts[-1].split(",")],
                    dtype=np.float64,
                )
                n = len(vals)
                uids.extend([uid] * n)
                ds_list.append(np.arange(1, n + 1, dtype=np.int64))
                y_list.append(vals)

    return pd.DataFrame(
        {
            "unique_id": uids,
            "ds": np.concatenate(ds_list),
            "y": np.concatenate(y_list),
        }
    )


def load_lightweight_dataset(
    key: str,
    data_dir: str | Path,
    max_series: int | None = None,
) -> tuple[str, pd.DataFrame, pd.DataFrame, int, str | int, int]:
    """Load one of the lightweight benchmark datasets and return `(label, train, test, m, freq, h)`."""
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)

    if key == "m1_yearly":
        raw = _load_m1_tsf("Yearly", root)
        tr, te = split_train_test(raw, h=6, max_series=max_series, min_train_len=8)
        return ("M1-Yearly", tr, te, 1, 1, 6)
    if key == "m1_quarterly":
        raw = _load_m1_tsf("Quarterly", root)
        tr, te = split_train_test(raw, h=8, max_series=max_series, min_train_len=12)
        return ("M1-Quarterly", tr, te, 4, 1, 8)
    if key == "m1_monthly":
        raw = _load_m1_tsf("Monthly", root)
        tr, te = split_train_test(raw, h=18, max_series=max_series, min_train_len=24)
        return ("M1-Monthly", tr, te, 12, 1, 18)
    if key == "m3_yearly":
        raw, *_ = M3.load(directory=str(root), group="Yearly")
        tr, te = split_train_test(raw, h=6, max_series=max_series, min_train_len=12)
        return ("M3-Yearly", tr, te, 1, "YS", 6)
    if key == "m3_quarterly":
        raw, *_ = M3.load(directory=str(root), group="Quarterly")
        tr, te = split_train_test(raw, h=8, max_series=max_series, min_train_len=12)
        return ("M3-Quarterly", tr, te, 4, "QS", 8)
    if key == "m3_monthly":
        raw, *_ = M3.load(directory=str(root), group="Monthly")
        tr, te = split_train_test(raw, h=18, max_series=max_series, min_train_len=24)
        return ("M3-Monthly", tr, te, 12, "MS", 18)
    if key == "tourism_small":
        raw, _, _ = HierarchicalData.load(directory=str(root), group="TourismSmall")
        raw["ds"] = pd.to_datetime(raw["ds"])
        tr, te = split_train_test(raw, h=12, max_series=max_series, min_train_len=24)
        return ("TourismSmall", tr, te, 12, "MS", 12)
    if key == "tourism_large":
        raw, _, _ = HierarchicalData.load(directory=str(root), group="TourismLarge")
        raw["ds"] = pd.to_datetime(raw["ds"])
        tr, te = split_train_test(raw, h=12, max_series=max_series, min_train_len=24)
        return ("TourismLarge", tr, te, 12, "MS", 12)
    if key == "m4_monthly":
        raw, *_ = M4.load(directory=str(root), group="Monthly")
        raw["ds"] = raw["ds"].astype(int)
        tr, te = split_train_test(raw, h=18, max_series=max_series, min_train_len=24)
        return ("M4-Monthly", tr, te, 12, 1, 18)
    raise ValueError(f"Unknown dataset key: {key!r}")


def warmup_engines(season_lengths: tuple[int, ...] = (1, 4, 12), n_jobs: int = 1) -> None:
    """Symmetrically warm up BOTH statsforecast and bankai across exact and approximate codepaths."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for m in season_lengths:
            n = max(48, 4 * m)
            t = np.arange(n, dtype=np.float64)
            tiny = pd.DataFrame(
                {
                    "unique_id": ["w0"] * n + ["w1"] * n,
                    "ds": list(np.arange(1, n + 1)) * 2,
                    "y": list(20.0 + 0.2 * t + 3.0 * np.sin(2.0 * np.pi * t / max(m, 2)))
                    + list(35.0 + 0.1 * t + 2.0 * np.cos(2.0 * np.pi * t / max(m, 2))),
                }
            )
            for approx in (False, True):
                NixtlaSF(
                    models=[NixtlaAutoARIMA(season_length=m, approximation=approx)],
                    freq=1,
                    n_jobs=n_jobs,
                ).forecast(df=tiny, h=4)
                BankaiSF(
                    models=[BankaiAutoARIMA(season_length=m, approximation=approx)],
                    freq=1,
                    n_jobs=n_jobs,
                ).forecast(df=tiny, h=4)


def compute_panel_metrics(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    nixtla_fc: pd.DataFrame,
    bankai_fc: pd.DataFrame,
    season_length: int,
) -> tuple[dict[str, float | int], pd.DataFrame]:
    """Compute global and per-series accuracy metrics + head-to-head series comparison."""
    te = test_df[["unique_id", "ds", "y"]].sort_values(["unique_id", "ds"], kind="mergesort").reset_index(drop=True)
    nf = nixtla_fc.reset_index() if "unique_id" not in nixtla_fc.columns else nixtla_fc
    nf = nf[["unique_id", "ds", "AutoARIMA"]].sort_values(["unique_id", "ds"], kind="mergesort").reset_index(drop=True)
    bf = bankai_fc[["unique_id", "ds", "AutoARIMA"]].sort_values(["unique_id", "ds"], kind="mergesort").reset_index(drop=True)

    y_true = te["y"].to_numpy(dtype=np.float64)
    y_sf = nf["AutoARIMA"].to_numpy(dtype=np.float64)
    y_bk = bf["AutoARIMA"].to_numpy(dtype=np.float64)

    m = max(1, int(season_length))
    scales: dict[Any, float] = {}
    train_lens: dict[Any, int] = {}
    for uid, grp in train_df[["unique_id", "ds", "y"]].sort_values(["unique_id", "ds"], kind="mergesort").groupby("unique_id", sort=False):
        vals = grp["y"].to_numpy(dtype=np.float64)
        train_lens[uid] = len(vals)
        if len(vals) > m:
            scales[uid] = float(np.mean(np.abs(vals[m:] - vals[:-m])))
        elif len(vals) > 1:
            scales[uid] = float(np.mean(np.abs(vals[1:] - vals[:-1])))
        else:
            scales[uid] = 0.0

    joined = pd.DataFrame(
        {
            "unique_id": te["unique_id"].to_numpy(),
            "y_true": y_true,
            "y_sf": y_sf,
            "y_bk": y_bk,
        }
    )

    rows: list[dict[str, Any]] = []
    bk_wins = 0
    sf_wins = 0
    ties = 0
    for uid, grp in joined.groupby("unique_id", sort=False):
        yt = grp["y_true"].to_numpy(dtype=np.float64)
        ys = grp["y_sf"].to_numpy(dtype=np.float64)
        yb = grp["y_bk"].to_numpy(dtype=np.float64)

        sf_sm = smape(yt, ys)
        bk_sm = smape(yt, yb)
        sc = scales.get(uid, 0.0)
        sf_mase = float(np.mean(np.abs(yt - ys)) / sc) if sc > 0.0 else float("nan")
        bk_mase = float(np.mean(np.abs(yt - yb)) / sc) if sc > 0.0 else float("nan")
        max_pred_diff = float(np.max(np.abs(yb - ys)))

        if abs(bk_sm - sf_sm) <= 1e-4:
            ties += 1
        elif bk_sm < sf_sm:
            bk_wins += 1
        else:
            sf_wins += 1

        rows.append(
            {
                "unique_id": uid,
                "n_train": train_lens.get(uid, 0),
                "sf_smape": sf_sm,
                "bk_smape": bk_sm,
                "delta_smape": bk_sm - sf_sm,
                "sf_mase": sf_mase,
                "bk_mase": bk_mase,
                "delta_mase": bk_mase - sf_mase,
                "max_pred_diff": max_pred_diff,
            }
        )

    per_series = pd.DataFrame(rows)
    sum_true = float(np.sum(np.abs(y_true)))
    sf_wape = float(100.0 * np.sum(np.abs(y_true - y_sf)) / sum_true) if sum_true > 0 else float("nan")
    bk_wape = float(100.0 * np.sum(np.abs(y_true - y_bk)) / sum_true) if sum_true > 0 else float("nan")
    sf_bias = float(100.0 * np.sum(y_sf - y_true) / sum_true) if sum_true > 0 else float("nan")
    bk_bias = float(100.0 * np.sum(y_bk - y_true) / sum_true) if sum_true > 0 else float("nan")

    sf_mase_arr = per_series["sf_mase"].dropna().to_numpy(dtype=np.float64)
    bk_mase_arr = per_series["bk_mase"].dropna().to_numpy(dtype=np.float64)

    metrics: dict[str, float | int] = {
        "statsforecast_smape": smape(y_true, y_sf),
        "bankai_smape": smape(y_true, y_bk),
        "statsforecast_mase": float(np.mean(sf_mase_arr)) if len(sf_mase_arr) else float("nan"),
        "bankai_mase": float(np.mean(bk_mase_arr)) if len(bk_mase_arr) else float("nan"),
        "statsforecast_mase_p50": float(np.median(sf_mase_arr)) if len(sf_mase_arr) else float("nan"),
        "bankai_mase_p50": float(np.median(bk_mase_arr)) if len(bk_mase_arr) else float("nan"),
        "statsforecast_wape": sf_wape,
        "bankai_wape": bk_wape,
        "statsforecast_bias": sf_bias,
        "bankai_bias": bk_bias,
        "statsforecast_vn1": sf_wape + abs(sf_bias),
        "bankai_vn1": bk_wape + abs(bk_bias),
        "bankai_wins": bk_wins,
        "sf_wins": sf_wins,
        "ties": ties,
        "exact_forecast_matches": int((per_series["max_pred_diff"] <= 1e-3).sum()),
    }
    return metrics, per_series


def _run_nixtla(
    train_df: pd.DataFrame,
    season_length: int,
    freq: str | int,
    h: int,
    approximation: bool | None,
    n_jobs: int,
) -> tuple[pd.DataFrame, float]:
    gc.collect()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t0 = time.perf_counter()
        fc = NixtlaSF(
            models=[NixtlaAutoARIMA(season_length=season_length, approximation=approximation)],
            freq=freq,
            n_jobs=n_jobs,
        ).forecast(df=train_df, h=h)
        elapsed = time.perf_counter() - t0
    if "unique_id" not in fc.columns:
        fc = fc.reset_index()
    return fc, elapsed


def _run_bankai(
    train_df: pd.DataFrame,
    season_length: int,
    freq: str | int,
    h: int,
    approximation: bool | None,
    n_jobs: int,
) -> tuple[pd.DataFrame, float]:
    gc.collect()
    t0 = time.perf_counter()
    fc = BankaiSF(
        models=[BankaiAutoARIMA(season_length=season_length, approximation=approximation)],
        freq=freq,
        n_jobs=n_jobs,
    ).forecast(df=train_df, h=h)
    elapsed = time.perf_counter() - t0
    return fc, elapsed


def run_case(
    name: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    season_length: int,
    freq: str | int,
    h: int,
    *,
    approximation: bool | None = False,
    n_jobs: int = -1,
    repeats: int = 1,
    return_per_series: bool = False,
) -> dict[str, Any]:
    """Run an apples-to-apples comparison with identical `approximation` and `n_jobs` on both engines."""
    n_series = int(train_df["unique_id"].nunique())
    sf_times: list[float] = []
    bk_times: list[float] = []
    nixtla_fc: pd.DataFrame | None = None
    bankai_fc: pd.DataFrame | None = None

    for r in range(repeats):
        if r % 2 == 0:
            nixtla_fc, ts = _run_nixtla(train_df, season_length, freq, h, approximation, n_jobs)
            bankai_fc, tb = _run_bankai(train_df, season_length, freq, h, approximation, n_jobs)
        else:
            bankai_fc, tb = _run_bankai(train_df, season_length, freq, h, approximation, n_jobs)
            nixtla_fc, ts = _run_nixtla(train_df, season_length, freq, h, approximation, n_jobs)
        sf_times.append(ts)
        bk_times.append(tb)

    assert nixtla_fc is not None and bankai_fc is not None
    sf_med = statistics.median(sf_times)
    bk_med = statistics.median(bk_times)
    acc, per_series = compute_panel_metrics(train_df, test_df, nixtla_fc, bankai_fc, season_length)

    out: dict[str, Any] = {
        "dataset": name,
        "n_series": n_series,
        "m": season_length,
        "h": h,
        "approximation": approximation,
        "n_jobs": n_jobs,
        "repeats": repeats,
        "statsforecast_s": sf_med,
        "bankai_s": bk_med,
        "speedup": sf_med / bk_med if bk_med > 0 else float("inf"),
        **acc,
    }
    if return_per_series:
        out["per_series"] = per_series
    return out


def diagnose_worst_divergences(
    train_df: pd.DataFrame,
    per_series: pd.DataFrame,
    season_length: int,
    approximation: bool | None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Inspect selected ARIMA orders and AICc on the top-K series where MASE diverges most."""
    from statsforecast.arima import arima_string, auto_arima_f

    ranked = per_series.reindex(per_series["delta_mase"].abs().sort_values(ascending=False).index).head(top_k)
    details: list[dict[str, Any]] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _, row in ranked.iterrows():
            uid = row["unique_id"]
            y = (
                train_df.loc[train_df["unique_id"] == uid]
                .sort_values("ds", kind="mergesort")["y"]
                .to_numpy(dtype=np.float64)
            )
            bk_m = BankaiAutoARIMA(season_length=season_length, approximation=approximation).fit(y, n_jobs=1)
            bk_fit = bk_m.model_
            assert bk_fit is not None
            sf_fit = auto_arima_f(y, period=season_length, approximation=approximation)
            details.append(
                {
                    "unique_id": str(uid),
                    "n_train": int(len(y)),
                    "bankai_order": f"ARIMA{bk_fit.order}{bk_fit.seasonal_order[:3]}[{bk_fit.seasonal_order[3]}]",
                    "bankai_aicc": float(bk_fit.aicc),
                    "bankai_llf": float(bk_fit.llf),
                    "sf_order": arima_string(sf_fit).strip(),
                    "sf_aicc": float(sf_fit.get("aicc", np.nan)),
                    "sf_llf": float(sf_fit.get("loglik", np.nan)),
                    "bk_mase": float(row["bk_mase"]),
                    "sf_mase": float(row["sf_mase"]),
                    "delta_mase": float(row["delta_mase"]),
                    "bk_smape": float(row["bk_smape"]),
                    "sf_smape": float(row["sf_smape"]),
                }
            )
    return details


LIGHTWEIGHT_DATASETS = (
    "m1_yearly",
    "m1_quarterly",
    "m1_monthly",
    "m3_yearly",
    "m3_quarterly",
    "m3_monthly",
    "tourism_small",
    "tourism_large",
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fair apples-to-apples AutoARIMA benchmark.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["m3_monthly", "m3_quarterly", "m4_monthly", "tourism_small"],
        choices=(*LIGHTWEIGHT_DATASETS, "m4_monthly"),
    )
    parser.add_argument(
        "--max-series",
        type=int,
        default=50,
        help="Max series per dataset (0 for full dataset).",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["exact"],
        choices=("exact", "approx", "auto"),
        help="Matched approximation mode(s): exact (False vs False), approx (True vs True), auto (None vs None).",
    )
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--diagnose-worst", type=int, default=0, help="Inspect top-K diverging series per dataset.")
    parser.add_argument("--data-dir", default=None)
    args = parser.parse_args(argv)

    default_cache = Path("/tmp/bankai_fair_bench_data")
    data_dir = (
        Path(args.data_dir)
        if args.data_dir
        else (default_cache if default_cache.exists() else Path(tempfile.gettempdir()) / "bankai_foresight_data")
    )
    os.makedirs(data_dir, exist_ok=True)
    max_s = None if args.max_series <= 0 else args.max_series

    loaded = [load_lightweight_dataset(k, data_dir, max_series=max_s) for k in args.datasets]
    m_set = tuple(sorted({m for _, _, _, m, _, _ in loaded}))
    warmup_engines(season_lengths=m_set, n_jobs=1)

    mode_map: dict[str, bool | None] = {"exact": False, "approx": True, "auto": None}

    for mode_name in args.modes:
        approx_val = mode_map[mode_name]
        print(f"\n=== Mode: {mode_name.upper()} (approximation={approx_val!r}, n_jobs={args.n_jobs}, repeats={args.repeats}) ===")
        print(
            f"{'Dataset':<16} {'N':>5} {'m':>3} {'h':>3} {'sf (s)':>9} {'bk (s)':>9} {'Speedup':>8} "
            f"{'sf MASE':>8} {'bk MASE':>8} {'sf sMAPE':>9} {'bk sMAPE':>9} {'Win/Loss/Tie':>14}"
        )
        print("-" * 112)
        for label, tr, te, m, freq, h in loaded:
            r = run_case(
                label,
                tr,
                te,
                m,
                freq,
                h,
                approximation=approx_val,
                n_jobs=args.n_jobs,
                repeats=args.repeats,
                return_per_series=args.diagnose_worst > 0,
            )
            wlt = f"{r['bankai_wins']}/{r['sf_wins']}/{r['ties']}"
            print(
                f"{r['dataset']:<16} {r['n_series']:>5} {r['m']:>3} {r['h']:>3} "
                f"{r['statsforecast_s']:>9.3f} {r['bankai_s']:>9.3f} {r['speedup']:>7.2f}x "
                f"{r['statsforecast_mase']:>8.3f} {r['bankai_mase']:>8.3f} "
                f"{r['statsforecast_smape']:>8.2f}% {r['bankai_smape']:>8.2f}% {wlt:>14}"
            )
            if args.diagnose_worst > 0:
                diags = diagnose_worst_divergences(tr, r["per_series"], m, approx_val, top_k=args.diagnose_worst)
                for d in diags:
                    print(
                        f"   [worst] {d['unique_id']} (n={d['n_train']}): "
                        f"bk={d['bankai_order']} (AICc={d['bankai_aicc']:.1f}, MASE={d['bk_mase']:.2f}) vs "
                        f"sf={d['sf_order']} (AICc={d['sf_aicc']:.1f}, MASE={d['sf_mase']:.2f}) | ΔMASE={d['delta_mase']:+.2f}"
                    )


if __name__ == "__main__":
    main()
