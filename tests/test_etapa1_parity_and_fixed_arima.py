"""TDD tests for Etapa 1: canonical R approximation rule, single/panel determinism,
fixed-order ARIMA API (CSS-ML, pure ML, CSS), and full model metadata exposure.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import bankai_auto_arima as baa
from bankai_auto_arima import AutoARIMA, StatsForecast


def _make_seasonal_panel(n_series: int = 50, m: int = 12, seed: int = 2026) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frames = []
    for i in range(n_series):
        n = int(rng.integers(60, 145))
        t = np.arange(n, dtype=np.float64)
        amp = float(rng.uniform(3.0, 15.0))
        slope = float(rng.uniform(-0.15, 0.35))
        phi = float(rng.uniform(0.2, 0.75))
        eps = rng.normal(0.0, 1.5, size=n)
        ar_comp = np.zeros(n, dtype=np.float64)
        for k in range(1, n):
            ar_comp[k] = phi * ar_comp[k - 1] + eps[k]
        y = 100.0 + slope * t + amp * np.sin(2.0 * np.pi * t / m + i * 0.3) + ar_comp
        frames.append(
            pd.DataFrame(
                {
                    "unique_id": f"S{i:03d}",
                    "ds": pd.date_range("2015-01-31", periods=n, freq="ME"),
                    "y": y,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_approximation_none_matches_canonical_r_rule() -> None:
    """Furo #07: approximation=None must match R forecast::auto.arima (n > 150 || m > 12)."""
    rng = np.random.default_rng(42)
    # 1) Monthly series with n=84 (60 <= n <= 150, m=12): MUST use exact MLE (approx=False)
    t84 = np.arange(84, dtype=np.float64)
    y84 = 50.0 + 0.25 * t84 + 9.0 * np.sin(2.0 * np.pi * t84 / 12.0) + rng.normal(0.0, 1.2, 84)

    m_auto = AutoARIMA(season_length=12, approximation=None).fit(y84)
    m_exact = AutoARIMA(season_length=12, approximation=False).fit(y84)
    assert m_auto.model_ is not None and m_exact.model_ is not None
    assert m_auto.model_.order == m_exact.model_.order
    assert m_auto.model_.seasonal_order == m_exact.model_.seasonal_order
    assert m_auto.model_.llf == m_exact.model_.llf
    assert np.array_equal(m_auto.predict(12)["mean"], m_exact.predict(12)["mean"])

    # 2) Long series with n=180, m=12 (n > 150): MUST use approx=True
    t180 = np.arange(180, dtype=np.float64)
    y180 = 50.0 + 0.1 * t180 + 7.0 * np.sin(2.0 * np.pi * t180 / 12.0) + rng.normal(0.0, 1.2, 180)
    m_auto_long = AutoARIMA(season_length=12, approximation=None).fit(y180)
    m_approx_long = AutoARIMA(season_length=12, approximation=True).fit(y180)
    assert m_auto_long.model_ is not None and m_approx_long.model_ is not None
    assert m_auto_long.model_.order == m_approx_long.model_.order
    assert m_auto_long.model_.seasonal_order == m_approx_long.model_.seasonal_order
    assert np.array_equal(m_auto_long.predict(12)["mean"], m_approx_long.predict(12)["mean"])

    # 3) High-frequency m=24, n=72 (m > 12): MUST use approx=True
    t72 = np.arange(72, dtype=np.float64)
    y72 = 30.0 + 5.0 * np.sin(2.0 * np.pi * t72 / 24.0) + rng.normal(0.0, 0.8, 72)
    m_auto_hf = AutoARIMA(season_length=24, approximation=None).fit(y72)
    m_approx_hf = AutoARIMA(season_length=24, approximation=True).fit(y72)
    assert m_auto_hf.model_ is not None and m_approx_hf.model_ is not None
    assert m_auto_hf.model_.order == m_approx_hf.model_.order
    assert m_auto_hf.model_.seasonal_order == m_approx_hf.model_.seasonal_order
    assert np.array_equal(m_auto_hf.predict(6)["mean"], m_approx_hf.predict(6)["mean"])


def test_single_parallel_equals_panel_bit_identical() -> None:
    """Furo #08: AutoARIMA.fit(y, n_jobs=-1) must be bit-identical to StatsForecast(n_jobs=-1).fit(df)."""
    df = _make_seasonal_panel(n_series=50, m=12, seed=2026)

    sf = StatsForecast(models=[AutoARIMA(season_length=12)], freq="ME", n_jobs=-1)
    sf.fit(df)
    panel_pred = sf.predict(h=12, level=[80, 95])
    assert sf._fitted_panels is not None
    panel_summary = sf._fitted_panels[0].summary()
    assert len(panel_summary) == 50

    max_mean_diff = 0.0
    max_ci_diff = 0.0
    for idx, (uid, grp) in enumerate(df.groupby("unique_id", sort=True)):
        y_i = grp["y"].to_numpy(dtype=np.float64)
        single = AutoARIMA(season_length=12).fit(y_i, n_jobs=-1)
        assert single.model_ is not None
        sp = single.predict(h=12, level=[80, 95])

        p_sub = panel_pred[panel_pred["unique_id"] == uid]
        max_mean_diff = max(
            max_mean_diff,
            float(np.max(np.abs(sp["mean"] - p_sub["AutoARIMA"].to_numpy()))),
        )
        for col_s, col_p in [
            ("lo-80", "AutoARIMA-lo-80"),
            ("hi-80", "AutoARIMA-hi-80"),
            ("lo-95", "AutoARIMA-lo-95"),
            ("hi-95", "AutoARIMA-hi-95"),
        ]:
            max_ci_diff = max(
                max_ci_diff,
                float(np.max(np.abs(sp[col_s] - p_sub[col_p].to_numpy()))),
            )

        info = panel_summary[idx]
        assert single.model_.order == info["order"], f"uid={uid} order mismatch"
        assert single.model_.seasonal_order == info["seasonal_order"], f"uid={uid} seas mismatch"
        assert single.model_.llf == info["llf"], f"uid={uid} llf mismatch"
        assert single.model_.n_models_evaluated == info["n_models_evaluated"]

    assert max_mean_diff == 0.0, f"Expected 0.0 diff between single and panel, got {max_mean_diff}"
    assert max_ci_diff == 0.0, f"Expected 0.0 CI diff between single and panel, got {max_ci_diff}"


def test_fixed_order_arima_methods_and_metadata() -> None:
    """Furo #09: Public fixed-order ARIMA supporting CSS-ML, pure ML, CSS + full parameter getters."""
    ARIMA = getattr(baa, "ARIMA")

    rng = np.random.default_rng(7)
    t = np.arange(96, dtype=np.float64)
    y = 100.0 + 0.3 * t + 8.0 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(0.0, 1.0, 96)

    for method in ("CSS-ML", "ML", "CSS"):
        est = ARIMA(
            order=(1, 1, 1),
            seasonal_order=(0, 1, 1, 12),
            include_mean=False,
            include_drift=False,
            method=method,
        ).fit(y)
        m = est.model_
        assert m is not None
        assert m.order == (1, 1, 1)
        assert m.seasonal_order == (0, 1, 1, 12)
        assert len(m.ar) == 1
        assert len(m.ma) == 1
        assert len(m.sar) == 0
        assert len(m.sma) == 1
        assert isinstance(m.constant, float)
        assert m.has_constant is False
        assert m.n_models_evaluated == 1
        assert np.isfinite(m.llf)
        assert np.isfinite(m.sigma2) and m.sigma2 > 0.0
        assert np.isfinite(m.aic) and np.isfinite(m.aicc) and np.isfinite(m.bic)

        fc = est.predict(h=6, level=[80, 95])
        assert fc["mean"].shape == (6,)
        assert np.all(np.isfinite(fc["mean"]))
        assert np.all(fc["lo-95"] < fc["lo-80"])
        assert np.all(fc["lo-80"] < fc["mean"])
        assert np.all(fc["mean"] < fc["hi-80"])
        assert np.all(fc["hi-80"] < fc["hi-95"])

        ins = est.predict_in_sample(level=[80])
        assert ins["fitted"].shape == (96,)

    # Invalid method raises ValueError
    with pytest.raises(ValueError, match="method"):
        ARIMA(order=(1, 0, 0), method="INVALID").fit(y)

    # Unfitted predict / predict_in_sample raise ValueError; forecast & repr work cleanly
    unfitted = ARIMA(order=(1, 0, 0), alias="AR1")
    assert repr(unfitted) == "AR1"
    with pytest.raises(ValueError, match="not been fitted"):
        unfitted.predict(h=3)
    with pytest.raises(ValueError, match="not been fitted"):
        unfitted.predict_in_sample()
    fc_direct = unfitted.forecast(y, h=4, level=[80], fitted=True)
    assert fc_direct["mean"].shape == (4,)
    assert fc_direct["fitted"].shape == (96,)

    # AutoARIMA also exposes full metadata & n_models_evaluated >= 1
    auto = AutoARIMA(season_length=12, approximation=False).fit(y)
    am = auto.model_
    assert am is not None
    assert len(am.ar) == am.order[0]
    assert len(am.ma) == am.order[2]
    assert len(am.sar) == am.seasonal_order[0]
    assert len(am.sma) == am.seasonal_order[2]
    assert isinstance(am.has_constant, bool)
    assert isinstance(am.constant, float)
    assert am.n_models_evaluated >= 1


def test_fixed_order_r_forecast_parity_drift_boxcox_intervals() -> None:
    """Furo #10: Parity of log-likelihood, point forecasts, and 80%/95% analytical intervals
    against tabulated R `forecast::Arima` / `forecast::forecast` (R 4.6.1, forecast 9.1.0)
    for (1,1,1)+drift (CSS-ML & pure ML), (0,1,1)(0,1,1)[12] (with & without Box-Cox + biasadj),
    and (1,0,0)(0,1,1)[12]+drift.
    """
    ARIMA = getattr(baa, "ARIMA")

    www = np.array(
        [
            88, 84, 85, 85, 84, 85, 83, 85, 88, 89, 91, 99, 104, 112, 126, 138, 146, 151, 150, 148,
            147, 149, 143, 132, 131, 139, 147, 150, 148, 145, 140, 134, 131, 131, 129, 126, 126, 132, 137, 140,
            142, 150, 159, 167, 170, 171, 172, 172, 174, 175, 172, 172, 174, 174, 169, 165, 156, 142, 131, 121,
            112, 104, 102, 99, 99, 95, 88, 84, 84, 87, 89, 88, 85, 86, 89, 91, 91, 94, 101, 110,
            121, 135, 145, 149, 156, 165, 171, 175, 177, 182, 193, 204, 208, 210, 215, 222, 228, 226, 222, 220,
        ],
        dtype=np.float64,
    )
    ap = np.array(
        [
            112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118,
            115, 126, 141, 135, 125, 149, 170, 170, 158, 133, 114, 140,
            145, 150, 178, 163, 172, 178, 199, 199, 184, 162, 146, 166,
            171, 180, 193, 181, 183, 218, 230, 242, 209, 191, 172, 194,
            196, 196, 236, 235, 229, 243, 264, 272, 237, 211, 180, 201,
            204, 188, 235, 227, 234, 264, 302, 293, 259, 229, 203, 229,
            242, 233, 267, 269, 270, 315, 364, 347, 312, 274, 237, 278,
            284, 277, 317, 313, 318, 374, 413, 405, 355, 306, 271, 306,
            315, 301, 356, 348, 355, 422, 465, 467, 404, 347, 305, 336,
            340, 318, 362, 348, 363, 435, 491, 505, 404, 359, 310, 337,
            360, 342, 406, 396, 420, 472, 548, 559, 463, 407, 362, 405,
            417, 391, 419, 461, 472, 535, 622, 606, 508, 461, 390, 432,
        ],
        dtype=np.float64,
    )

    # 1) WWWusage ARIMA(1,1,1) + drift (CSS-ML and pure ML)
    r_www_llf = -253.789655212
    r_www_mean = np.array([219.157228, 219.03228, 219.362698, 219.981984, 220.78452, 221.703305])
    r_www_lo80 = np.array([215.09852, 209.356544, 204.118046, 199.498082, 195.461811, 191.93324])
    r_www_hi80 = np.array([223.215937, 228.708017, 234.607349, 240.465886, 246.10723, 251.473369])
    r_www_lo95 = np.array([212.94997, 204.234519, 196.048015, 188.65456, 182.056778, 176.17392])
    r_www_hi95 = np.array([225.364487, 233.830042, 242.67738, 251.309408, 259.512263, 267.232689])

    for meth in ("CSS-ML", "ML"):
        est = ARIMA(order=(1, 1, 1), include_mean=False, include_drift=True, method=meth).fit(www)
        assert est.model_ is not None
        assert abs(est.model_.llf - r_www_llf) < 1e-2
        assert abs(est.model_.constant - 1.12047427) < 1e-3
        fc = est.predict(6, level=[80, 95])
        assert np.allclose(fc["mean"], r_www_mean, atol=1e-2)
        assert np.allclose(fc["lo-80"], r_www_lo80, atol=1e-2)
        assert np.allclose(fc["hi-80"], r_www_hi80, atol=1e-2)
        assert np.allclose(fc["lo-95"], r_www_lo95, atol=1e-2)
        assert np.allclose(fc["hi-95"], r_www_hi95, atol=1e-2)

    # 2) AirPassengers SARIMA(0,1,1)(0,1,1)[12] (CSS-ML and pure ML)
    r_ap_llf = -507.501443241
    r_ap_mean = np.array([447.05319, 421.877408, 453.526186, 489.900802, 502.18347, 564.224598])
    r_ap_lo95 = np.array([424.068498, 393.934845, 421.381551, 454.04319, 462.962824, 521.907346])
    r_ap_hi95 = np.array([470.037882, 449.81997, 485.670821, 525.758413, 541.404116, 606.54185])

    for meth in ("CSS-ML", "ML"):
        est = ARIMA(
            order=(0, 1, 1),
            seasonal_order=(0, 1, 1, 12),
            include_mean=False,
            include_drift=False,
            method=meth,
        ).fit(ap)
        assert est.model_ is not None
        assert abs(est.model_.llf - r_ap_llf) < 1e-2
        fc = est.predict(6, level=[80, 95])
        assert np.allclose(fc["mean"], r_ap_mean, atol=2e-2)
        assert np.allclose(fc["lo-95"], r_ap_lo95, atol=2e-2)
        assert np.allclose(fc["hi-95"], r_ap_hi95, atol=2e-2)

    # 3) AirPassengers SARIMA(0,1,1)(0,1,1)[12] + Box-Cox (lambda=0, biasadj=False & True)
    r_bc_llf = 244.699530597
    r_bc_mean_no = np.array([450.422374, 425.717204, 479.006846, 492.404461, 509.054958, 583.344946])
    r_bc_mean_bi = np.array([450.731197, 426.113528, 479.570292, 493.104466, 509.903517, 584.460451])
    r_bc_lo95 = np.array([418.889513, 391.193797, 435.567743, 443.541645, 454.586606, 516.755248])
    r_bc_hi95 = np.array([484.328942, 463.287352, 526.778123, 546.650255, 570.049682, 658.515473])

    est_no = ARIMA(
        order=(0, 1, 1), seasonal_order=(0, 1, 1, 12), blambda=0.0, biasadj=False, method="CSS-ML"
    ).fit(ap)
    est_bi = ARIMA(
        order=(0, 1, 1), seasonal_order=(0, 1, 1, 12), blambda=0.0, biasadj=True, method="CSS-ML"
    ).fit(ap)
    assert est_no.model_ is not None and est_bi.model_ is not None
    assert abs(est_no.model_.llf - r_bc_llf) < 1e-2
    fc_no = est_no.predict(6, level=[80, 95])
    fc_bi = est_bi.predict(6, level=[80, 95])
    assert np.allclose(fc_no["mean"], r_bc_mean_no, atol=5e-2)
    assert np.allclose(fc_bi["mean"], r_bc_mean_bi, atol=5e-2)
    assert np.allclose(fc_no["lo-95"], r_bc_lo95, atol=0.1)
    assert np.allclose(fc_no["hi-95"], r_bc_hi95, atol=0.1)

    # 4) AirPassengers SARIMA(1,0,0)(0,1,1)[12] + drift (seasonal D=1 + drift)
    r_sd_llf = -509.477472295
    r_sd_mean = np.array([445.08938, 420.091531, 452.762842, 487.27698, 499.881972, 561.677824])
    est_sd = ARIMA(
        order=(1, 0, 0),
        seasonal_order=(0, 1, 1, 12),
        include_mean=False,
        include_drift=True,
        method="CSS-ML",
    ).fit(ap)
    assert est_sd.model_ is not None
    assert abs(est_sd.model_.llf - r_sd_llf) < 1e-2
    assert abs(est_sd.model_.constant / 12.0 - 2.59847588) < 1e-3
    fc_sd = est_sd.predict(6, level=[80, 95])
    assert np.allclose(fc_sd["mean"], r_sd_mean, atol=2e-2)

