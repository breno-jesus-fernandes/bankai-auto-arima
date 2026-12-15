import numpy as np
import pytest

import bankai_auto_arima as baa


def _random_walk(n: int = 120, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.ascontiguousarray(np.cumsum(rng.normal(0.0, 1.0, size=n)), dtype=np.float64)


def _stationary_ar1(n: int = 120, phi: float = 0.4, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    eps = rng.normal(0.0, 1.0, size=n)
    x = np.zeros(n, dtype=np.float64)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + eps[t]
    return x


def test_ndiffs_basic_unit():
    stat = _stationary_ar1(n=150, phi=0.3, seed=1)
    rw = _random_walk(n=150, seed=2)
    assert baa.ndiffs(stat, test="kpss") == 0
    assert baa.ndiffs(rw, test="kpss") >= 1


@pytest.mark.parity
@pytest.mark.parametrize("test", ["kpss", "adf", "pp"])
@pytest.mark.parametrize("dataset", ["wineind", "lynx", "airpassengers"])
def test_ndiffs_parity_with_pmdarima(dataset, test):
    import pmdarima as pm
    from pmdarima.arima import ndiffs as pm_ndiffs

    loader = getattr(pm.datasets, f"load_{dataset}")
    y = np.ascontiguousarray(loader(), dtype=np.float64)

    expected = pm_ndiffs(y, alpha=0.05, test=test, max_d=2)
    actual = baa.ndiffs(y, alpha=0.05, test=test, max_d=2)
    assert actual == expected, f"ndiffs mismatch for {dataset}/{test}: rust={actual}, pm={expected}"


@pytest.mark.parity
@pytest.mark.parametrize("test", ["ocsb", "ch"])
@pytest.mark.parametrize("dataset", ["wineind", "lynx", "airpassengers"])
def test_nsdiffs_parity_with_pmdarima(dataset, test):
    import pmdarima as pm
    from pmdarima.arima import nsdiffs as pm_nsdiffs

    loader = getattr(pm.datasets, f"load_{dataset}")
    y = np.ascontiguousarray(loader(), dtype=np.float64)

    expected = pm_nsdiffs(y, m=12, max_D=1, test=test)
    actual = baa.nsdiffs(y, m=12, max_D=1, test=test)
    assert actual == expected, f"nsdiffs mismatch for {dataset}/{test}: rust={actual}, pm={expected}"
