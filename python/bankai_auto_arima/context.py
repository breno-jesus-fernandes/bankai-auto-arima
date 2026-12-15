"""Context manager for constraining stepwise AutoARIMA searches."""

from __future__ import annotations

import threading
from typing import Any

_ACTIVE_CONTEXT = threading.local()


def _get_active_stepwise_context() -> StepwiseContext | None:
    return getattr(_ACTIVE_CONTEXT, "current", None)


class StepwiseContext:
    """Constrain stepwise search duration (`max_dur`) or iterations (`max_steps`).

    Compatible with `pmdarima.arima.StepwiseContext`.
    """

    def __init__(self, max_steps: int | None = 100, max_dur: float | None = None) -> None:
        if max_steps is not None and max_steps <= 0:
            raise ValueError("max_steps must be positive or None")
        if max_dur is not None and max_dur <= 0:
            raise ValueError("max_dur must be positive or None")
        self.max_steps = max_steps
        self.max_dur = max_dur
        self._previous: StepwiseContext | None = None

    def __enter__(self) -> StepwiseContext:
        self._previous = _get_active_stepwise_context()
        _ACTIVE_CONTEXT.current = self
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        _ACTIVE_CONTEXT.current = self._previous
        self._previous = None
