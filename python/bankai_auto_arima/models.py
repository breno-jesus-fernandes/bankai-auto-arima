"""Nixtla statsforecast-compatible AutoARIMA model class backed by Rust."""

from __future__ import annotations

from typing import Any

import numpy as np

from bankai_auto_arima._native import FittedAutoArima, auto_arima_fit_single


def _as_contiguous_f64(y: Any) -> np.ndarray:
    arr = np.asarray(y, dtype=np.float64)
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    return np.ascontiguousarray(arr, dtype=np.float64)


def _normalize_levels(level: list[int | float] | tuple[int | float, ...] | None) -> list[float]:
    if level is None:
        return []
    out = [float(v) for v in level]
    for v in out:
        if not (0.0 < v < 100.0):
            raise ValueError(f"Prediction interval level must be in (0, 100), got {v}")
    return out


def _format_level_name(lvl: float) -> str:
    return str(int(lvl)) if lvl.is_integer() else str(lvl)


class AutoARIMA:
    """Automatic ARIMA model following Nixtla's `statsforecast.models.AutoARIMA` API.

    All differencing, unit-root/seasonal tests, CSS screening, differenced Kalman MLE,
    L-BFGS optimization, and forecasting execute inside the pure-Rust native core.
    """

    def __init__(
        self,
        d: int | None = None,
        D: int | None = None,
        max_p: int = 5,
        max_q: int = 5,
        max_P: int = 2,
        max_Q: int = 2,
        max_order: int = 5,
        max_d: int = 2,
        max_D: int = 1,
        start_p: int = 2,
        start_q: int = 2,
        start_P: int = 1,
        start_Q: int = 1,
        stationary: bool = False,
        seasonal: bool = True,
        ic: str = "aicc",
        stepwise: bool = True,
        nmodels: int = 94,
        trace: bool = False,
        approximation: bool | None = None,
        method: str | None = None,
        truncate: int | None = None,
        test: str = "kpss",
        test_kwargs: dict[str, Any] | None = None,
        seasonal_test: str = "seas",
        seasonal_test_kwargs: dict[str, Any] | None = None,
        allowdrift: bool = True,
        allowmean: bool = True,
        blambda: float | None = None,
        biasadj: bool = False,
        season_length: int = 1,
        alias: str = "AutoARIMA",
        prediction_intervals: Any = None,
        max_iter: int = 50,
    ) -> None:
        self.d = d
        self.D = D
        self.max_p = int(max_p)
        self.max_q = int(max_q)
        self.max_P = int(max_P)
        self.max_Q = int(max_Q)
        self.max_order = int(max_order)
        self.max_d = int(max_d)
        self.max_D = int(max_D)
        self.start_p = int(start_p)
        self.start_q = int(start_q)
        self.start_P = int(start_P)
        self.start_Q = int(start_Q)
        self.stationary = bool(stationary)
        self.seasonal = bool(seasonal)
        self.ic = str(ic)
        self.stepwise = bool(stepwise)
        self.nmodels = int(nmodels)
        self.trace = bool(trace)
        self.approximation = approximation
        self.method = method
        self.truncate = truncate
        self.test = str(test)
        self.test_kwargs = test_kwargs
        self.seasonal_test = str(seasonal_test)
        self.seasonal_test_kwargs = seasonal_test_kwargs
        self.allowdrift = bool(allowdrift)
        self.allowmean = bool(allowmean)
        self.blambda = blambda
        self.biasadj = bool(biasadj)
        self.season_length = int(season_length)
        self.alias = str(alias)
        self.prediction_intervals = prediction_intervals
        self.max_iter = int(max_iter)

        self.model_: FittedAutoArima | None = None

    def _rust_kwargs(self) -> dict[str, Any]:
        return {
            "d": self.d,
            "D": self.D,
            "max_p": self.max_p,
            "max_q": self.max_q,
            "max_P": self.max_P,
            "max_Q": self.max_Q,
            "max_order": self.max_order,
            "max_d": self.max_d,
            "max_D": self.max_D,
            "start_p": self.start_p,
            "start_q": self.start_q,
            "start_P": self.start_P,
            "start_Q": self.start_Q,
            "stationary": self.stationary,
            "seasonal": self.seasonal,
            "ic": self.ic,
            "stepwise": self.stepwise,
            "nmodels": self.nmodels,
            "approximation": self.approximation,
            "truncate": self.truncate,
            "test": self.test,
            "seasonal_test": self.seasonal_test,
            "allowdrift": self.allowdrift,
            "allowmean": self.allowmean,
            "blambda": self.blambda,
            "biasadj": self.biasadj,
            "season_length": self.season_length,
            "max_iter": self.max_iter,
        }

    def fit(self, y: Any, X: Any = None, n_jobs: int = 1) -> AutoARIMA:
        y_arr = _as_contiguous_f64(y)
        self.model_ = auto_arima_fit_single(y_arr, n_jobs=int(n_jobs), **self._rust_kwargs())
        if self.trace:
            print(
                f"{self.alias}: order={self.model_.order}, "
                f"seasonal_order={self.model_.seasonal_order}, aicc={self.model_.aicc:.3f}"
            )
        return self

    def predict(
        self,
        h: int,
        X: Any = None,
        level: list[int | float] | None = None,
    ) -> dict[str, np.ndarray]:
        if self.model_ is None:
            raise ValueError("Model has not been fitted yet. Call `fit` first.")
        levels = _normalize_levels(level)
        means, intervals = self.model_.predict(int(h), levels)
        res: dict[str, np.ndarray] = {"mean": means}
        for idx, lvl in enumerate(levels):
            tag = _format_level_name(lvl)
            res[f"lo-{tag}"] = intervals[:, 2 * idx]
            res[f"hi-{tag}"] = intervals[:, 2 * idx + 1]
        return res

    def predict_in_sample(self, level: list[int | float] | None = None) -> dict[str, np.ndarray]:
        if self.model_ is None:
            raise ValueError("Model has not been fitted yet. Call `fit` first.")
        fitted = self.model_.fitted_values()
        res: dict[str, np.ndarray] = {"fitted": fitted}
        levels = _normalize_levels(level)
        if levels:
            se = float(np.sqrt(max(self.model_.sigma2, 0.0)))
            # Use Rust's normal_ppf implicitly via predict(1, levels) half-widths
            one_mean, one_ci = self.model_.predict(1, levels)
            for idx, lvl in enumerate(levels):
                tag = _format_level_name(lvl)
                half = float(one_ci[0, 2 * idx + 1] - one_mean[0])
                if not np.isfinite(half) or half <= 0.0:
                    half = 1.959963984540054 * se
                res[f"fitted-lo-{tag}"] = fitted - half
                res[f"fitted-hi-{tag}"] = fitted + half
        return res

    def forecast(
        self,
        y: Any,
        h: int,
        X: Any = None,
        X_future: Any = None,
        level: list[int | float] | None = None,
        fitted: bool = False,
        n_jobs: int = 1,
    ) -> dict[str, np.ndarray]:
        self.fit(y, X=X, n_jobs=n_jobs)
        out = self.predict(h=h, X=X_future, level=level)
        if fitted:
            out["fitted"] = self.predict_in_sample()["fitted"]
        return out

    def __repr__(self) -> str:
        return self.alias
