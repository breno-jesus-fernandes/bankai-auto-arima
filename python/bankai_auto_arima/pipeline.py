"""Pipeline class compatible with `pmdarima.pipeline.Pipeline`."""

from __future__ import annotations

from typing import Any

import numpy as np


class Pipeline:
    """Sequential pipeline of endog/exog transformers followed by an ARIMA/AutoARIMA estimator."""

    def __init__(self, steps: list[tuple[str, Any]]) -> None:
        if not steps:
            raise ValueError("Pipeline requires at least one step")
        self.steps = list(steps)

    @property
    def named_steps(self) -> dict[str, Any]:
        return dict(self.steps)

    def fit(self, y: Any, X: Any = None, **fit_args: Any) -> Pipeline:
        yt, xt = y, X
        for _, step in self.steps[:-1]:
            if hasattr(step, "fit_transform"):
                out = step.fit_transform(yt, xt)
            else:
                step.fit(yt, xt)
                out = step.transform(yt, xt)
            if isinstance(out, tuple) and len(out) == 2:
                yt, xt = out
            else:
                yt = out
        self.steps[-1][1].fit(yt, xt, **fit_args)
        return self

    def predict(
        self,
        n_periods: int = 10,
        X: Any = None,
        return_conf_int: bool = False,
        alpha: float = 0.05,
        **kwargs: Any,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        xt = X
        est = self.steps[-1][1]
        out = est.predict(
            n_periods=n_periods,
            X=xt,
            return_conf_int=return_conf_int,
            alpha=alpha,
            **kwargs,
        )

        if return_conf_int:
            preds, ci = out
            for _, step in reversed(self.steps[:-1]):
                if hasattr(step, "inverse_transform"):
                    preds = step.inverse_transform(preds)
                    ci = np.column_stack(
                        [step.inverse_transform(ci[:, 0]), step.inverse_transform(ci[:, 1])]
                    )
            return preds, ci

        preds = out
        for _, step in reversed(self.steps[:-1]):
            if hasattr(step, "inverse_transform"):
                preds = step.inverse_transform(preds)
        return preds

    def update(self, y: Any, X: Any = None, **kwargs: Any) -> Pipeline:
        yt, xt = y, X
        for _, step in self.steps[:-1]:
            out = step.transform(yt, xt)
            if isinstance(out, tuple) and len(out) == 2:
                yt, xt = out
            else:
                yt = out
        self.steps[-1][1].update(yt, X=xt, **kwargs)
        return self

    def summary(self) -> Any:
        return self.steps[-1][1].summary()

    def aic(self) -> float:
        return self.steps[-1][1].aic()
