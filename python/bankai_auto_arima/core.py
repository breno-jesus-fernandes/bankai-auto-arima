"""Nixtla statsforecast-compatible `StatsForecast` panel orchestrator backed by Rust + Rayon."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from bankai_auto_arima._native import (
    FittedPanel,
    auto_arima_panel_fit,
    auto_arima_panel_fit_predict,
)
from bankai_auto_arima.models import AutoARIMA, _format_level_name, _normalize_levels


def _prepare_panel(
    df: pd.DataFrame,
    id_col: str,
    time_col: str,
    target_col: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sort DataFrame by `(id_col, time_col)` and extract zero-copy `(y_flat, indptr, uids, last_ds)`."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    for col in (id_col, time_col, target_col):
        if col not in df.columns:
            raise KeyError(f"Required column '{col}' not found in DataFrame")
    if len(df) == 0:
        raise ValueError("Input DataFrame is empty")

    # Sort only if not already monotonically grouped by (id_col, time_col)
    ordered = df[[id_col, time_col, target_col]].sort_values([id_col, time_col], kind="mergesort")
    y_flat = np.ascontiguousarray(ordered[target_col].to_numpy(dtype=np.float64), dtype=np.float64)

    uid_vals = ordered[id_col].to_numpy()
    ds_vals = ordered[time_col].to_numpy()

    # Compute group boundaries in one vectorized pass
    if len(uid_vals) == 1:
        starts = np.array([0], dtype=np.int64)
    else:
        changes = np.flatnonzero(uid_vals[1:] != uid_vals[:-1]) + 1
        starts = np.concatenate(([0], changes)).astype(np.int64, copy=False)

    indptr = np.ascontiguousarray(
        np.concatenate((starts, [len(uid_vals)])),
        dtype=np.int64,
    )
    uids = uid_vals[starts]
    last_ds = ds_vals[indptr[1:] - 1]
    return y_flat, indptr, uids, last_ds


def _generate_future_ds(last_ds: np.ndarray, h: int, freq: str | int) -> np.ndarray:
    """Generate future `ds` timestamps/integers for all series in exact Nixtla order."""
    n_series = len(last_ds)
    if isinstance(freq, int):
        steps = np.arange(1, h + 1, dtype=np.int64) * freq
        base = last_ds.astype(np.int64, copy=False)[:, None]
        return (base + steps[None, :]).reshape(-1)

    offset = pd.tseries.frequencies.to_offset(freq)
    ts_all = pd.to_datetime(last_ds)
    # Fast-path when all series end on the same timestamp (common in aligned panels)
    if n_series > 1 and bool((ts_all == ts_all[0]).all()):
        single = pd.date_range(start=ts_all[0] + offset, periods=h, freq=offset).to_numpy()
        return np.tile(single, n_series)
    out = [pd.date_range(start=ts + offset, periods=h, freq=offset).to_numpy() for ts in ts_all]
    return np.concatenate(out)


class StatsForecast:
    """High-performance panel forecasting orchestrator following Nixtla's `StatsForecast` API.

    All model fitting, differencing, CSS-ML Kalman optimization, stepwise search, and
    multi-series parallelism run inside the pure-Rust + Rayon engine with zero-copy arrays.
    """

    def __init__(
        self,
        models: list[AutoARIMA],
        freq: str | int,
        n_jobs: int = -1,
        df: pd.DataFrame | None = None,
        fallback_model: Any = None,
        verbose: bool = False,
    ) -> None:
        if not models:
            raise ValueError("models must be a non-empty list of AutoARIMA models")
        for m in models:
            if not isinstance(m, AutoARIMA):
                raise TypeError(f"Unsupported model type {type(m).__name__}; expected AutoARIMA")
        self.models = list(models)
        self.freq = freq
        self.n_jobs = int(n_jobs)
        self.df = df
        self.fallback_model = fallback_model
        self.verbose = bool(verbose)

        self._fitted_panels: list[FittedPanel] | None = None
        self._uids: np.ndarray | None = None
        self._last_ds: np.ndarray | None = None
        self._id_col: str = "unique_id"
        self._time_col: str = "ds"
        self._target_col: str = "y"
        self._fitted_df_cache: pd.DataFrame | None = None

    def fit(
        self,
        df: pd.DataFrame | None = None,
        id_col: str = "unique_id",
        time_col: str = "ds",
        target_col: str = "y",
    ) -> StatsForecast:
        data = df if df is not None else self.df
        if data is None:
            raise ValueError("df must be provided either in __init__ or fit()")

        y_flat, indptr, uids, last_ds = _prepare_panel(data, id_col, time_col, target_col)
        panels: list[FittedPanel] = []
        for model in self.models:
            panel = auto_arima_panel_fit(
                y_flat,
                indptr,
                n_jobs=self.n_jobs,
                **model._rust_kwargs(),
            )
            panels.append(panel)

        self._fitted_panels = panels
        self._uids = uids
        self._last_ds = last_ds
        self._id_col = id_col
        self._time_col = time_col
        self._target_col = target_col
        return self

    def predict(
        self,
        h: int,
        X_df: pd.DataFrame | None = None,
        level: list[int | float] | None = None,
    ) -> pd.DataFrame:
        if self._fitted_panels is None or self._uids is None or self._last_ds is None:
            raise ValueError("StatsForecast has not been fitted yet. Call `fit` first.")
        h_int = int(h)
        if h_int <= 0:
            raise ValueError("h must be a positive integer")

        levels = _normalize_levels(level)
        uid_rep = np.repeat(self._uids, h_int)
        ds_future = _generate_future_ds(self._last_ds, h_int, self.freq)

        cols: dict[str, Any] = {
            self._id_col: uid_rep,
            self._time_col: ds_future,
        }
        for model, panel in zip(self.models, self._fitted_panels):
            means, intervals = panel.predict(h_int, levels)
            cols[model.alias] = means
            for idx, lvl in enumerate(levels):
                tag = _format_level_name(lvl)
                cols[f"{model.alias}-lo-{tag}"] = intervals[:, 2 * idx]
                cols[f"{model.alias}-hi-{tag}"] = intervals[:, 2 * idx + 1]

        return pd.DataFrame(cols)

    def forecast(
        self,
        h: int,
        df: pd.DataFrame | None = None,
        X_df: pd.DataFrame | None = None,
        level: list[int | float] | None = None,
        fitted: bool = False,
        id_col: str = "unique_id",
        time_col: str = "ds",
        target_col: str = "y",
    ) -> pd.DataFrame:
        data = df if df is not None else self.df
        if data is None:
            raise ValueError("df must be provided either in __init__ or forecast()")
        h_int = int(h)
        if h_int <= 0:
            raise ValueError("h must be a positive integer")

        levels = _normalize_levels(level)
        y_flat, indptr, uids, last_ds = _prepare_panel(data, id_col, time_col, target_col)

        uid_rep = np.repeat(uids, h_int)
        ds_future = _generate_future_ds(last_ds, h_int, self.freq)
        cols: dict[str, Any] = {
            id_col: uid_rep,
            time_col: ds_future,
        }

        fitted_cols: dict[str, Any] | None = None
        if fitted:
            ordered = data[[id_col, time_col, target_col]].sort_values(
                [id_col, time_col], kind="mergesort"
            )
            fitted_cols = {
                id_col: ordered[id_col].to_numpy(),
                time_col: ordered[time_col].to_numpy(),
                target_col: y_flat,
            }

        for model in self.models:
            out = auto_arima_panel_fit_predict(
                y_flat,
                indptr,
                h_int,
                levels=levels,
                return_fitted=fitted,
                n_jobs=self.n_jobs,
                **model._rust_kwargs(),
            )
            cols[model.alias] = out["means"]
            intervals = out["intervals"]
            for idx, lvl in enumerate(levels):
                tag = _format_level_name(lvl)
                cols[f"{model.alias}-lo-{tag}"] = intervals[:, 2 * idx]
                cols[f"{model.alias}-hi-{tag}"] = intervals[:, 2 * idx + 1]
            if fitted and fitted_cols is not None:
                fitted_cols[model.alias] = out["fitted"]

        if fitted_cols is not None:
            self._fitted_df_cache = pd.DataFrame(fitted_cols)
        return pd.DataFrame(cols)

    def forecast_fitted_values(self) -> pd.DataFrame:
        if self._fitted_df_cache is None:
            raise ValueError("Call `forecast(..., fitted=True)` before `forecast_fitted_values()`.")
        return self._fitted_df_cache

    def cross_validation(
        self,
        h: int,
        df: pd.DataFrame | None = None,
        n_windows: int = 1,
        step_size: int = 1,
        level: list[int | float] | None = None,
        id_col: str = "unique_id",
        time_col: str = "ds",
        target_col: str = "y",
    ) -> pd.DataFrame:
        """Expanding-window time-series cross-validation returning `(unique_id, ds, cutoff, y, ...)`."""
        data = df if df is not None else self.df
        if data is None:
            raise ValueError("df must be provided either in __init__ or cross_validation()")
        h_int = int(h)
        n_win = int(n_windows)
        step = int(step_size)
        if h_int <= 0 or n_win <= 0 or step <= 0:
            raise ValueError("h, n_windows, and step_size must be positive integers")

        ordered = data[[id_col, time_col, target_col]].sort_values(
            [id_col, time_col], kind="mergesort"
        )
        results = []
        for w in range(n_win):
            offset = (n_win - 1 - w) * step
            train_parts = []
            test_parts = []
            cutoffs = {}
            for uid, grp in ordered.groupby(id_col, sort=False):
                n_g = len(grp)
                end_idx = n_g - offset
                split_idx = end_idx - h_int
                if split_idx < 4:
                    continue
                train_parts.append(grp.iloc[:split_idx])
                test_slice = grp.iloc[split_idx:end_idx]
                test_parts.append(test_slice)
                cutoffs[uid] = grp[time_col].iloc[split_idx - 1]
            if not train_parts:
                continue
            train_df = pd.concat(train_parts, ignore_index=True)
            test_df = pd.concat(test_parts, ignore_index=True)
            fc = self.forecast(
                h=h_int,
                df=train_df,
                level=level,
                id_col=id_col,
                time_col=time_col,
                target_col=target_col,
            )
            fc["cutoff"] = fc[id_col].map(cutoffs)
            fc[target_col] = test_df[target_col].to_numpy()
            results.append(fc)

        if not results:
            raise ValueError("No valid cross-validation windows for the given h and n_windows")
        return pd.concat(results, ignore_index=True)
