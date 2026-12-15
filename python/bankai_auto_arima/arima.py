"""ARIMA estimator class with a pmdarima-compatible Python API backed by Rust."""

from __future__ import annotations

from typing import Any

import numpy as np

from bankai_auto_arima._native import sarimax_fit, sarimax_predict


def _as_contiguous_1d(y: Any) -> np.ndarray:
    arr = np.asarray(y, dtype=np.float64)
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    return np.ascontiguousarray(arr, dtype=np.float64)


def _as_contiguous_2d(X: Any) -> np.ndarray | None:
    if X is None:
        return None
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return np.ascontiguousarray(arr, dtype=np.float64)


class ARIMA:
    """Seasonal ARIMA / SARIMAX estimator backed by the pure-Rust Kalman & L-BFGS engine."""

    def __init__(
        self,
        order: tuple[int, int, int] = (0, 0, 0),
        seasonal_order: tuple[int, int, int, int] = (0, 0, 0, 0),
        start_params: Any = None,
        method: str = "lbfgs",
        maxiter: int = 80,
        suppress_warnings: bool = False,
        out_of_sample_size: int = 0,
        scoring: str = "mse",
        scoring_args: dict[str, Any] | None = None,
        trend: str | None = None,
        with_intercept: bool = True,
        **sarimax_kwargs: Any,
    ) -> None:
        self.order = tuple(int(v) for v in order)
        self.seasonal_order = tuple(int(v) for v in seasonal_order)
        self.start_params = start_params
        self.method = method
        self.maxiter = int(maxiter)
        self.suppress_warnings = bool(suppress_warnings)
        self.out_of_sample_size = int(out_of_sample_size)
        self.scoring = scoring
        self.scoring_args = scoring_args
        self.trend = trend
        self.with_intercept = bool(with_intercept)
        self.sarimax_kwargs = dict(sarimax_kwargs)

        self._fit_dict: dict[str, Any] | None = None
        self._endog: np.ndarray | None = None
        self._exog: np.ndarray | None = None
        self._oob_score: float = np.nan
        self._arima_res_cache: Any = None

    @classmethod
    def _from_fit_dict(
        cls,
        fit_dict: dict[str, Any],
        endog: np.ndarray,
        exog: np.ndarray | None = None,
        out_of_sample_size: int = 0,
        scoring: str = "mse",
        maxiter: int = 80,
    ) -> ARIMA:
        trend_str = fit_dict["trend"]
        inst = cls(
            order=fit_dict["order"],
            seasonal_order=fit_dict["seasonal_order"],
            trend=None if trend_str in ("n", "c") else trend_str,
            with_intercept=(trend_str != "n"),
            out_of_sample_size=out_of_sample_size,
            scoring=scoring,
            maxiter=maxiter,
        )
        inst._fit_dict = fit_dict
        inst._endog = endog
        inst._exog = exog
        if out_of_sample_size > 0 and out_of_sample_size < len(endog):
            inst._oob_score = float(fit_dict.get("best_score", np.nan))
        return inst

    def _effective_trend(self) -> str:
        if self.trend is not None:
            return self.trend
        return "c" if self.with_intercept else "n"

    def _check_is_fitted(self) -> dict[str, Any]:
        if self._fit_dict is None:
            raise ValueError("Model has not been fitted yet. Call `fit` first.")
        return self._fit_dict

    def fit(self, y: Any, X: Any = None, **fit_args: Any) -> ARIMA:
        endog = _as_contiguous_1d(y)
        exog = _as_contiguous_2d(X)

        train_end = (
            len(endog) - self.out_of_sample_size
            if 0 < self.out_of_sample_size < len(endog)
            else len(endog)
        )
        y_train = np.ascontiguousarray(endog[:train_end], dtype=np.float64)
        x_train = (
            np.ascontiguousarray(exog[:train_end], dtype=np.float64)
            if exog is not None
            else None
        )

        enforce_stationarity = bool(self.sarimax_kwargs.get("enforce_stationarity", True))
        enforce_invertibility = bool(self.sarimax_kwargs.get("enforce_invertibility", True))
        max_iter = int(fit_args.get("maxiter", self.maxiter))

        self._fit_dict = sarimax_fit(
            y_train,
            order=self.order,
            seasonal_order=self.seasonal_order,
            trend=self._effective_trend(),
            exog=x_train,
            enforce_stationarity=enforce_stationarity,
            enforce_invertibility=enforce_invertibility,
            max_iter=max_iter,
        )
        self._endog = endog
        self._exog = exog
        self._arima_res_cache = None

        if 0 < self.out_of_sample_size < len(endog):
            future_x = (
                np.ascontiguousarray(exog[train_end:], dtype=np.float64)
                if exog is not None
                else None
            )
            preds = self.predict(n_periods=self.out_of_sample_size, X=future_x)
            err = endog[train_end:] - preds
            if self.scoring == "mae":
                self._oob_score = float(np.mean(np.abs(err)))
            else:
                self._oob_score = float(np.mean(err * err))
        else:
            self._oob_score = np.nan

        return self

    def predict(
        self,
        n_periods: int = 10,
        X: Any = None,
        return_conf_int: bool = False,
        alpha: float = 0.05,
        **kwargs: Any,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        fit_dict = self._check_is_fitted()
        exog = _as_contiguous_2d(X)
        means, ci = sarimax_predict(fit_dict, n_periods=int(n_periods), exog=exog, alpha=float(alpha))
        if return_conf_int:
            return means, ci
        return means

    def predict_in_sample(
        self,
        X: Any = None,
        start: int | None = None,
        end: int | None = None,
        dynamic: bool = False,
        return_conf_int: bool = False,
        alpha: float = 0.05,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        fit_dict = self._check_is_fitted()
        preds = np.asarray(fit_dict["predicted_mean"], dtype=np.float64)
        s = 0 if start is None else int(start)
        e = len(preds) if end is None else int(end) + 1
        sliced = preds[s:e]
        if return_conf_int:
            se = np.sqrt(float(fit_dict["sigma2"]))
            from math import sqrt
            # 1-step-ahead Gaussian interval
            z = 1.959963984540054 if abs(alpha - 0.05) < 1e-12 else abs(
                float(np.quantile(np.random.default_rng(0).standard_normal(200_000), 1.0 - alpha / 2.0))
            )
            _ = sqrt
            ci = np.column_stack([sliced - z * se, sliced + z * se])
            return sliced, ci
        return sliced

    def update(self, y: Any, X: Any = None, maxiter: int | None = None, **kwargs: Any) -> ARIMA:
        self._check_is_fitted()
        assert self._endog is not None
        new_y = _as_contiguous_1d(y)
        combined_y = np.ascontiguousarray(np.concatenate([self._endog, new_y]), dtype=np.float64)
        if self._exog is not None and X is not None:
            new_x = _as_contiguous_2d(X)
            assert new_x is not None
            combined_x = np.ascontiguousarray(np.vstack([self._exog, new_x]), dtype=np.float64)
        else:
            combined_x = self._exog
        fit_kwargs = {}
        if maxiter is not None:
            fit_kwargs["maxiter"] = int(maxiter)
        return self.fit(combined_y, X=combined_x, **fit_kwargs)

    def aic(self) -> float:
        return float(self._check_is_fitted()["aic"])

    def aicc(self) -> float:
        return float(self._check_is_fitted()["aicc"])

    def bic(self) -> float:
        return float(self._check_is_fitted()["bic"])

    def hqic(self) -> float:
        return float(self._check_is_fitted()["hqic"])

    def oob(self) -> float:
        self._check_is_fitted()
        return float(self._oob_score)

    def params(self) -> np.ndarray:
        d = self._check_is_fitted()
        return np.concatenate(
            [
                np.asarray(d["trend_params"], dtype=np.float64),
                np.asarray(d["exog_params"], dtype=np.float64),
                np.asarray(d["ar_params"], dtype=np.float64),
                np.asarray(d["ma_params"], dtype=np.float64),
                np.asarray(d["sar_params"], dtype=np.float64),
                np.asarray(d["sma_params"], dtype=np.float64),
                np.asarray([d["sigma2"]], dtype=np.float64),
            ]
        )

    def arparams(self) -> np.ndarray:
        return np.asarray(self._check_is_fitted()["ar_params"], dtype=np.float64)

    def maparams(self) -> np.ndarray:
        return np.asarray(self._check_is_fitted()["ma_params"], dtype=np.float64)

    def arroots(self) -> np.ndarray:
        ar = self.arparams()
        if len(ar) == 0:
            return np.array([], dtype=np.complex128)
        return np.roots(np.r_[1.0, -ar]) ** -1

    def maroots(self) -> np.ndarray:
        ma = self.maparams()
        if len(ma) == 0:
            return np.array([], dtype=np.complex128)
        return np.roots(np.r_[1.0, ma]) ** -1

    def resid(self) -> np.ndarray:
        return np.asarray(self._check_is_fitted()["residuals"], dtype=np.float64)

    @property
    def arima_res_(self) -> Any:
        """Lazily construct a `statsmodels` SARIMAXResults object on demand."""
        if self._arima_res_cache is not None:
            return self._arima_res_cache
        d = self._check_is_fitted()
        assert self._endog is not None
        try:
            from statsmodels.tsa.statespace.sarimax import SARIMAX
        except ImportError as exc:
            raise ImportError(
                "statsmodels is required for `arima_res_` and `summary()`. "
                "Install with `pip install bankai-auto-arima[summary]`."
            ) from exc

        train_end = int(d["nobs"])
        y_train = self._endog[:train_end]
        x_train = self._exog[:train_end] if self._exog is not None else None
        model = SARIMAX(
            y_train,
            exog=x_train,
            order=self.order,
            seasonal_order=self.seasonal_order,
            trend=d["trend"],
            enforce_stationarity=bool(self.sarimax_kwargs.get("enforce_stationarity", True)),
            enforce_invertibility=bool(self.sarimax_kwargs.get("enforce_invertibility", True)),
        )
        self._arima_res_cache = model.filter(self.params())
        return self._arima_res_cache

    def conf_int(self, alpha: float = 0.05) -> np.ndarray:
        return np.asarray(self.arima_res_.conf_int(alpha=alpha), dtype=np.float64)

    def summary(self) -> Any:
        return self.arima_res_.summary()

    def to_dict(self) -> dict[str, Any]:
        d = self._check_is_fitted()
        return {
            "order": self.order,
            "seasonal_order": self.seasonal_order,
            "trend": d["trend"],
            "params": self.params().tolist(),
            "aic": self.aic(),
            "aicc": self.aicc(),
            "bic": self.bic(),
            "hqic": self.hqic(),
            "llf": float(d["llf"]),
            "sigma2": float(d["sigma2"]),
        }

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        return {
            "order": self.order,
            "seasonal_order": self.seasonal_order,
            "start_params": self.start_params,
            "method": self.method,
            "maxiter": self.maxiter,
            "suppress_warnings": self.suppress_warnings,
            "out_of_sample_size": self.out_of_sample_size,
            "scoring": self.scoring,
            "scoring_args": self.scoring_args,
            "trend": self.trend,
            "with_intercept": self.with_intercept,
        }

    def set_params(self, **params: Any) -> ARIMA:
        for k, v in params.items():
            setattr(self, k, v)
        return self

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        # Do not pickle lazy statsmodels cache
        state["_arima_res_cache"] = None
        return state

    def __repr__(self) -> str:
        return (
            f"ARIMA(order={self.order}, seasonal_order={self.seasonal_order}, "
            f"with_intercept={self.with_intercept})"
        )
