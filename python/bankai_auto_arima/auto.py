"""pmdarima-compatible `auto_arima` function and sklearn-compatible `AutoARIMA` estimator."""

from __future__ import annotations

from typing import Any

import numpy as np

from bankai_auto_arima._native import ndiffs, nsdiffs, sarimax_search
from bankai_auto_arima.arima import ARIMA, _as_contiguous_1d, _as_contiguous_2d
from bankai_auto_arima.context import _get_active_stepwise_context

_SUPPORTED_SARIMAX_KWARGS = {"enforce_stationarity", "enforce_invertibility"}


def _needs_pmdarima_fallback(
    start_params: Any,
    trend: Any,
    method: str,
    offset_test_args: Any,
    seasonal_test_args: Any,
    scoring: Any,
    scoring_args: Any,
    sarimax_kwargs: dict[str, Any] | None,
) -> bool:
    if start_params is not None:
        return True
    if trend is not None and trend not in ("n", "c", "t", "ct"):
        return True
    if method not in ("lbfgs", "bfgs"):
        return True
    if offset_test_args is not None or seasonal_test_args is not None:
        return True
    if callable(scoring) or scoring not in ("mse", "mae"):
        return True
    if scoring_args is not None:
        return True
    if sarimax_kwargs:
        unsupported = set(sarimax_kwargs.keys()) - _SUPPORTED_SARIMAX_KWARGS
        if unsupported:
            return True
    return False


def auto_arima(
    y: Any,
    X: Any = None,
    start_p: int = 2,
    d: int | None = None,
    start_q: int = 2,
    max_p: int = 5,
    max_d: int = 2,
    max_q: int = 5,
    start_P: int = 1,
    D: int | None = None,
    start_Q: int = 1,
    max_P: int = 2,
    max_D: int = 1,
    max_Q: int = 2,
    max_order: int | None = 5,
    m: int = 1,
    seasonal: bool = True,
    stationary: bool = False,
    information_criterion: str = "aic",
    alpha: float = 0.05,
    test: str = "kpss",
    seasonal_test: str = "ocsb",
    stepwise: bool = True,
    n_jobs: int = 1,
    start_params: Any = None,
    trend: str | None = None,
    method: str = "lbfgs",
    maxiter: int = 50,
    offset_test_args: dict[str, Any] | None = None,
    seasonal_test_args: dict[str, Any] | None = None,
    suppress_warnings: bool = True,
    error_action: str = "trace",
    trace: bool = False,
    random: bool = False,
    random_state: int | None = None,
    n_fits: int = 10,
    return_valid_fits: bool = False,
    out_of_sample_size: int = 0,
    scoring: str = "mse",
    scoring_args: dict[str, Any] | None = None,
    with_intercept: str | bool = "auto",
    sarimax_kwargs: dict[str, Any] | None = None,
    **fit_args: Any,
) -> ARIMA | list[ARIMA]:
    """Automatically discover the optimal order for an ARIMA / SARIMAX model.

    Provides the full 40-parameter `pmdarima.auto_arima` signature backed by the
    pure-Rust Kalman filter, L-BFGS optimizer, and Rayon parallel search engine.
    Falls back automatically to `pmdarima.auto_arima` when an unsupported kwarg is passed.
    """
    if _needs_pmdarima_fallback(
        start_params=start_params,
        trend=trend,
        method=method,
        offset_test_args=offset_test_args,
        seasonal_test_args=seasonal_test_args,
        scoring=scoring,
        scoring_args=scoring_args,
        sarimax_kwargs=sarimax_kwargs,
    ):
        try:
            import pmdarima as pm
        except ImportError as exc:
            raise ImportError(
                "An unsupported kwarg triggered fallback to pmdarima, which is not installed. "
                "Install with `pip install bankai-auto-arima[fallback]`."
            ) from exc
        return pm.auto_arima(
            y,
            X=X,
            start_p=start_p,
            d=d,
            start_q=start_q,
            max_p=max_p,
            max_d=max_d,
            max_q=max_q,
            start_P=start_P,
            D=D,
            start_Q=start_Q,
            max_P=max_P,
            max_D=max_D,
            max_Q=max_Q,
            max_order=max_order,
            m=m,
            seasonal=seasonal,
            stationary=stationary,
            information_criterion=information_criterion,
            alpha=alpha,
            test=test,
            seasonal_test=seasonal_test,
            stepwise=stepwise,
            n_jobs=n_jobs,
            start_params=start_params,
            trend=trend,
            method=method,
            maxiter=maxiter,
            offset_test_args=offset_test_args,
            seasonal_test_args=seasonal_test_args,
            suppress_warnings=suppress_warnings,
            error_action=error_action,
            trace=trace,
            random=random,
            random_state=random_state,
            n_fits=n_fits,
            return_valid_fits=return_valid_fits,
            out_of_sample_size=out_of_sample_size,
            scoring=scoring,
            scoring_args=scoring_args,
            with_intercept=with_intercept,
            sarimax_kwargs=sarimax_kwargs,
            **fit_args,
        )

    endog = _as_contiguous_1d(y)
    exog = _as_contiguous_2d(X)

    is_seasonal = bool(seasonal and m > 1)
    if stationary:
        d_val = 0
        D_val = 0
    else:
        if D is None:
            D_val = nsdiffs(endog, m=m, max_D=max_D, test=seasonal_test) if is_seasonal else 0
        else:
            D_val = int(D)

        if d is None:
            y_for_d = endog
            for _ in range(D_val):
                y_for_d = np.ascontiguousarray(y_for_d[m:] - y_for_d[:-m], dtype=np.float64)
            d_val = ndiffs(y_for_d, alpha=alpha, test=test, max_d=max_d)
        else:
            d_val = int(d)

    if isinstance(with_intercept, bool):
        intercept_str = "true" if with_intercept else "false"
    else:
        intercept_str = str(with_intercept)

    if trend == "n":
        intercept_str = "false"
    elif trend == "c":
        intercept_str = "true"

    skw = sarimax_kwargs or {}
    enforce_stationarity = bool(skw.get("enforce_stationarity", True))
    enforce_invertibility = bool(skw.get("enforce_invertibility", True))

    ctx = _get_active_stepwise_context()
    max_steps = ctx.max_steps if ctx is not None else None
    max_dur = ctx.max_dur if ctx is not None else None

    seed = 42 if random_state is None else int(random_state)

    res_dict = sarimax_search(
        endog,
        exog=exog,
        start_p=int(start_p),
        d=d_val,
        start_q=int(start_q),
        max_p=int(max_p),
        max_q=int(max_q),
        start_P=int(start_P),
        D=D_val,
        start_Q=int(start_Q),
        max_P=int(max_P),
        max_Q=int(max_Q),
        max_order=None if max_order is None else int(max_order),
        m=int(m),
        seasonal=is_seasonal,
        stepwise=bool(stepwise),
        random=bool(random),
        n_fits=int(n_fits),
        random_state=seed,
        information_criterion=information_criterion,
        with_intercept=intercept_str,
        enforce_stationarity=enforce_stationarity,
        enforce_invertibility=enforce_invertibility,
        max_iter=int(maxiter),
        n_jobs=int(n_jobs),
        out_of_sample_size=int(out_of_sample_size),
        scoring=scoring,
        max_steps=max_steps,
        max_dur=max_dur,
        return_valid_fits=bool(return_valid_fits),
    )

    if trace:
        print(
            f"Best model: ARIMA{res_dict['order']}{res_dict['seasonal_order']} "
            f"({information_criterion}={res_dict['best_score']:.3f}, "
            f"evaluated={res_dict['n_models_evaluated']})"
        )

    if return_valid_fits:
        return [
            ARIMA._from_fit_dict(
                fd,
                endog=endog,
                exog=exog,
                out_of_sample_size=out_of_sample_size,
                scoring=scoring,
                maxiter=maxiter,
            )
            for fd in res_dict["valid_fits"]
        ]

    return ARIMA._from_fit_dict(
        res_dict,
        endog=endog,
        exog=exog,
        out_of_sample_size=out_of_sample_size,
        scoring=scoring,
        maxiter=maxiter,
    )


class AutoARIMA:
    """Scikit-learn compatible AutoARIMA estimator wrapper around `auto_arima`."""

    def __init__(
        self,
        start_p: int = 2,
        d: int | None = None,
        start_q: int = 2,
        max_p: int = 5,
        max_d: int = 2,
        max_q: int = 5,
        start_P: int = 1,
        D: int | None = None,
        start_Q: int = 1,
        max_P: int = 2,
        max_D: int = 1,
        max_Q: int = 2,
        max_order: int | None = 5,
        m: int = 1,
        seasonal: bool = True,
        stationary: bool = False,
        information_criterion: str = "aic",
        alpha: float = 0.05,
        test: str = "kpss",
        seasonal_test: str = "ocsb",
        stepwise: bool = True,
        n_jobs: int = 1,
        start_params: Any = None,
        trend: str | None = None,
        method: str = "lbfgs",
        maxiter: int = 50,
        offset_test_args: dict[str, Any] | None = None,
        seasonal_test_args: dict[str, Any] | None = None,
        suppress_warnings: bool = True,
        error_action: str = "trace",
        trace: bool = False,
        random: bool = False,
        random_state: int | None = None,
        n_fits: int = 10,
        out_of_sample_size: int = 0,
        scoring: str = "mse",
        scoring_args: dict[str, Any] | None = None,
        with_intercept: str | bool = "auto",
        sarimax_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.start_p = start_p
        self.d = d
        self.start_q = start_q
        self.max_p = max_p
        self.max_d = max_d
        self.max_q = max_q
        self.start_P = start_P
        self.D = D
        self.start_Q = start_Q
        self.max_P = max_P
        self.max_D = max_D
        self.max_Q = max_Q
        self.max_order = max_order
        self.m = m
        self.seasonal = seasonal
        self.stationary = stationary
        self.information_criterion = information_criterion
        self.alpha = alpha
        self.test = test
        self.seasonal_test = seasonal_test
        self.stepwise = stepwise
        self.n_jobs = n_jobs
        self.start_params = start_params
        self.trend = trend
        self.method = method
        self.maxiter = maxiter
        self.offset_test_args = offset_test_args
        self.seasonal_test_args = seasonal_test_args
        self.suppress_warnings = suppress_warnings
        self.error_action = error_action
        self.trace = trace
        self.random = random
        self.random_state = random_state
        self.n_fits = n_fits
        self.out_of_sample_size = out_of_sample_size
        self.scoring = scoring
        self.scoring_args = scoring_args
        self.with_intercept = with_intercept
        self.sarimax_kwargs = sarimax_kwargs
        self.model_: ARIMA | None = None

    def fit(self, y: Any, X: Any = None, **fit_args: Any) -> AutoARIMA:
        self.model_ = auto_arima(
            y,
            X=X,
            start_p=self.start_p,
            d=self.d,
            start_q=self.start_q,
            max_p=self.max_p,
            max_d=self.max_d,
            max_q=self.max_q,
            start_P=self.start_P,
            D=self.D,
            start_Q=self.start_Q,
            max_P=self.max_P,
            max_D=self.max_D,
            max_Q=self.max_Q,
            max_order=self.max_order,
            m=self.m,
            seasonal=self.seasonal,
            stationary=self.stationary,
            information_criterion=self.information_criterion,
            alpha=self.alpha,
            test=self.test,
            seasonal_test=self.seasonal_test,
            stepwise=self.stepwise,
            n_jobs=self.n_jobs,
            start_params=self.start_params,
            trend=self.trend,
            method=self.method,
            maxiter=self.maxiter,
            offset_test_args=self.offset_test_args,
            seasonal_test_args=self.seasonal_test_args,
            suppress_warnings=self.suppress_warnings,
            error_action=self.error_action,
            trace=self.trace,
            random=self.random,
            random_state=self.random_state,
            n_fits=self.n_fits,
            return_valid_fits=False,
            out_of_sample_size=self.out_of_sample_size,
            scoring=self.scoring,
            scoring_args=self.scoring_args,
            with_intercept=self.with_intercept,
            sarimax_kwargs=self.sarimax_kwargs,
            **fit_args,
        )
        return self

    def _check_fitted(self) -> ARIMA:
        if self.model_ is None:
            raise ValueError("AutoARIMA has not been fitted yet.")
        return self.model_

    def predict(
        self,
        n_periods: int = 10,
        X: Any = None,
        return_conf_int: bool = False,
        alpha: float = 0.05,
        **kwargs: Any,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        return self._check_fitted().predict(
            n_periods=n_periods,
            X=X,
            return_conf_int=return_conf_int,
            alpha=alpha,
            **kwargs,
        )

    def predict_in_sample(self, **kwargs: Any) -> Any:
        return self._check_fitted().predict_in_sample(**kwargs)

    def update(self, y: Any, X: Any = None, **kwargs: Any) -> AutoARIMA:
        self._check_fitted().update(y, X=X, **kwargs)
        return self

    def aic(self) -> float:
        return self._check_fitted().aic()

    def aicc(self) -> float:
        return self._check_fitted().aicc()

    def bic(self) -> float:
        return self._check_fitted().bic()

    def hqic(self) -> float:
        return self._check_fitted().hqic()

    def summary(self) -> Any:
        return self._check_fitted().summary()

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if not k.endswith("_")}

    def set_params(self, **params: Any) -> AutoARIMA:
        for k, v in params.items():
            setattr(self, k, v)
        return self
