import numpy as np
import pytest

import bankai_auto_arima as baa


def test_stepwise_search_unit():
    rng = np.random.default_rng(42)
    n = 120
    eps = rng.normal(0.0, 1.0, size=n)
    y = np.zeros(n, dtype=np.float64)
    for t in range(1, n):
        y[t] = 0.7 * y[t - 1] + eps[t]

    res = baa.sarimax_search(
        y,
        d=0,
        D=0,
        m=1,
        seasonal=False,
        stepwise=True,
        information_criterion="aic",
        n_jobs=1,
    )
    assert res["order"][1] == 0
    assert np.isfinite(res["aic"])
    assert res["n_models_evaluated"] >= 4


def test_grid_search_parallel_matches_serial():
    rng = np.random.default_rng(123)
    n = 100
    eps = rng.normal(0.0, 1.0, size=n)
    y = np.zeros(n, dtype=np.float64)
    for t in range(1, n):
        y[t] = 0.5 * y[t - 1] + eps[t]

    serial = baa.sarimax_search(
        y,
        d=0,
        D=0,
        m=1,
        max_p=2,
        max_q=2,
        seasonal=False,
        stepwise=False,
        n_jobs=1,
    )
    parallel = baa.sarimax_search(
        y,
        d=0,
        D=0,
        m=1,
        max_p=2,
        max_q=2,
        seasonal=False,
        stepwise=False,
        n_jobs=-1,
    )
    assert serial["order"] == parallel["order"]
    assert np.isclose(serial["aic"], parallel["aic"], rtol=1e-12, atol=1e-12)


def test_random_search_is_deterministic_with_seed():
    rng = np.random.default_rng(9)
    y = np.ascontiguousarray(np.cumsum(rng.normal(0.0, 1.0, size=90)), dtype=np.float64)

    r1 = baa.sarimax_search(
        y,
        d=1,
        D=0,
        m=1,
        max_p=3,
        max_q=3,
        seasonal=False,
        stepwise=False,
        random=True,
        n_fits=6,
        random_state=42,
        n_jobs=-1,
    )
    r2 = baa.sarimax_search(
        y,
        d=1,
        D=0,
        m=1,
        max_p=3,
        max_q=3,
        seasonal=False,
        stepwise=False,
        random=True,
        n_fits=6,
        random_state=42,
        n_jobs=-1,
    )
    assert r1["order"] == r2["order"]
    assert np.isclose(r1["aic"], r2["aic"], rtol=1e-12, atol=1e-12)


@pytest.mark.parity
@pytest.mark.parametrize(
    "dataset,m,seasonal",
    [
        ("lynx", 1, False),
        ("wineind", 12, True),
        ("airpassengers", 12, True),
    ],
)
def test_stepwise_search_quality_vs_pmdarima(dataset, m, seasonal):
    import pmdarima as pm

    loader = getattr(pm.datasets, f"load_{dataset}")
    y = np.ascontiguousarray(loader(), dtype=np.float64)

    pm_model = pm.auto_arima(
        y,
        m=m,
        seasonal=seasonal,
        stepwise=True,
        suppress_warnings=True,
        error_action="ignore",
    )

    D = baa.nsdiffs(y, m=m, max_D=1, test="ocsb") if seasonal and m > 1 else 0
    y_for_d = np.diff(y, n=D) if D == 0 else y[m:] - y[:-m]
    d = baa.ndiffs(y_for_d, alpha=0.05, test="kpss", max_d=2)

    rs_res = baa.sarimax_search(
        y,
        d=d,
        D=D,
        m=m,
        seasonal=seasonal,
        stepwise=True,
        information_criterion="aic",
        n_jobs=-1,
    )

    # Rust stepwise must achieve AIC as good as or better than pmdarima (within small tolerance)
    assert rs_res["aic"] <= pm_model.aic() + 2.0, (
        f"{dataset}: rust order={rs_res['order']}x{rs_res['seasonal_order']} aic={rs_res['aic']:.3f}, "
        f"pm order={pm_model.order}x{pm_model.seasonal_order} aic={pm_model.aic():.3f}"
    )
