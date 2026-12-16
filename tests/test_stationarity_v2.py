import numpy as np
import pytest

from bankai_auto_arima import ndiffs, nsdiffs


def test_ndiffs_tests_on_stationary_and_random_walk():
    rng = np.random.default_rng(1)
    stat = np.zeros(120, dtype=np.float64)
    eps = rng.normal(0.0, 1.0, size=120)
    for t in range(1, 120):
        stat[t] = 0.3 * stat[t - 1] + eps[t]

    rw = np.ascontiguousarray(np.cumsum(rng.normal(0.0, 1.0, size=120)), dtype=np.float64)

    for test in ("kpss", "adf", "pp"):
        assert ndiffs(stat, test=test) == 0
        assert ndiffs(rw, test=test) >= 0

    assert ndiffs(rw, test="kpss") >= 1


def test_nsdiffs_seas_ocsb_ch():
    t = np.arange(120, dtype=np.float64)
    strong_seasonal = np.ascontiguousarray(
        20.0 + 15.0 * np.sin(2.0 * np.pi * t / 12.0) + np.random.default_rng(7).normal(0.0, 0.5, 120),
        dtype=np.float64,
    )
    white_noise = np.ascontiguousarray(np.random.default_rng(8).normal(0.0, 1.0, 120), dtype=np.float64)

    assert nsdiffs(strong_seasonal, m=12, test="seas") == 1
    assert nsdiffs(white_noise, m=12, test="seas") == 0
    assert nsdiffs(white_noise, m=12, test="ocsb") in (0, 1)
    assert nsdiffs(white_noise, m=12, test="ch") in (0, 1)


def test_stationarity_edge_and_error_cases():
    const = np.full(60, 7.0, dtype=np.float64)
    assert ndiffs(const, test="kpss") == 0
    assert nsdiffs(const, m=12, test="seas") == 0

    with pytest.raises(ValueError, match="unsupported ndiffs test"):
        ndiffs(const, test="invalid")
    with pytest.raises(ValueError, match="unsupported nsdiffs test"):
        nsdiffs(const, m=12, test="invalid")
    with pytest.raises(ValueError, match="m must be >= 2"):
        nsdiffs(const, m=1, test="seas")
