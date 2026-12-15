//! SARIMAX maximum likelihood estimation (L-BFGS), information criteria, and forecasting.

use crate::kalman::{
    KalmanWorkspace, kalman_filter_full, kalman_forecast, sarimax_loglike_with_workspace,
};
use crate::linalg::ols_qr;
use crate::optimizer::{LbfgsConfig, minimize_lbfgs};
use crate::sarima::{SarimaError, SarimaOrder, SarimaStateSpace, Trend};
use crate::stationarity::diff;
use crate::transforms::{constrain_ar, constrain_ma, normal_ppf};

#[derive(Debug, Clone)]
pub struct SarimaxFitResult {
    pub order: (usize, usize, usize),
    pub seasonal_order: (usize, usize, usize, usize),
    pub trend: Trend,
    pub trend_params: Vec<f64>,
    pub exog_params: Vec<f64>,
    pub ar_params: Vec<f64>,
    pub ma_params: Vec<f64>,
    pub sar_params: Vec<f64>,
    pub sma_params: Vec<f64>,
    pub sigma2: f64,
    pub llf: f64,
    pub aic: f64,
    pub aicc: f64,
    pub bic: f64,
    pub hqic: f64,
    pub nobs: usize,
    pub nobs_effective: usize,
    pub k_params: usize,
    pub residuals: Vec<f64>,
    pub predicted_mean: Vec<f64>,
    pub final_a: Vec<f64>,
    pub final_p: Vec<f64>,
    pub converged: bool,
    pub n_iter: usize,
    pub n_evals: usize,
}

fn unpack_params(
    theta: &[f64],
    order: SarimaOrder,
    k_trend: usize,
    k_exog: usize,
    enforce_stationarity: bool,
    enforce_invertibility: bool,
    has_sigma2: bool,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, f64) {
    let mut off = 0;
    let trend_p = theta[off..off + k_trend].to_vec();
    off += k_trend;
    let exog_p = theta[off..off + k_exog].to_vec();
    off += k_exog;

    let ar_raw = &theta[off..off + order.p];
    off += order.p;
    let ma_raw = &theta[off..off + order.q];
    off += order.q;
    let sar_raw = &theta[off..off + order.sp];
    off += order.sp;
    let sma_raw = &theta[off..off + order.sq];
    off += order.sq;

    let ar = if enforce_stationarity {
        constrain_ar(ar_raw)
    } else {
        ar_raw.to_vec()
    };
    let ma = if enforce_invertibility {
        constrain_ma(ma_raw)
    } else {
        ma_raw.to_vec()
    };
    let sar = if enforce_stationarity {
        constrain_ar(sar_raw)
    } else {
        sar_raw.to_vec()
    };
    let sma = if enforce_invertibility {
        constrain_ma(sma_raw)
    } else {
        sma_raw.to_vec()
    };

    let sigma2 = if has_sigma2 {
        theta[off].exp()
    } else {
        1.0
    };

    (trend_p, exog_p, ar, ma, sar, sma, sigma2)
}

fn compute_obs_intercept(exog: &[f64], n: usize, k_exog: usize, beta: &[f64], out: &mut [f64]) {
    for t in 0..n {
        let row = &exog[t * k_exog..(t + 1) * k_exog];
        let mut s = 0.0_f64;
        for j in 0..k_exog {
            s += row[j] * beta[j];
        }
        out[t] = s;
    }
}

/// Fit a SARIMAX model via pure-Rust L-BFGS maximum likelihood estimation.
#[allow(clippy::too_many_arguments)]
pub fn fit_sarimax(
    endog: &[f64],
    exog: Option<(&[f64], usize)>,
    order: (usize, usize, usize),
    seasonal_order: (usize, usize, usize, usize),
    trend: Trend,
    enforce_stationarity: bool,
    enforce_invertibility: bool,
    max_iter: usize,
) -> Result<SarimaxFitResult, SarimaError> {
    let n = endog.len();
    if n == 0 {
        return Err(SarimaError::EmptySeries);
    }

    let sarima_order = SarimaOrder::new(order, seasonal_order)?;
    let k_trend = trend.k_trend();
    let k_exog = match exog {
        Some((data, cols)) => {
            if data.len() != n * cols {
                return Err(SarimaError::InvalidParamLength {
                    name: "exog",
                    expected: n * cols,
                    actual: data.len(),
                });
            }
            cols
        }
        None => 0,
    };

    let n_non_sigma =
        k_trend + k_exog + sarima_order.p + sarima_order.q + sarima_order.sp + sarima_order.sq;

    // Compute natural scale of the differenced series so trend parameters are O(1) in L-BFGS
    let mut y_diff_for_scale = endog.to_vec();
    if sarima_order.sd > 0 && sarima_order.s >= 2 {
        y_diff_for_scale = diff(&y_diff_for_scale, sarima_order.s, sarima_order.sd);
    }
    if sarima_order.d > 0 {
        y_diff_for_scale = diff(&y_diff_for_scale, 1, sarima_order.d);
    }
    let y_scale = if y_diff_for_scale.len() > 1 {
        let mean = y_diff_for_scale.iter().sum::<f64>() / (y_diff_for_scale.len() as f64);
        let var = y_diff_for_scale
            .iter()
            .map(|&v| (v - mean) * (v - mean))
            .sum::<f64>()
            / (y_diff_for_scale.len() as f64);
        var.sqrt().max(1.0)
    } else {
        1.0
    };

    let mut param_scale = vec![1.0_f64; n_non_sigma];
    let trend_scale = (y_scale / (n.max(1) as f64).sqrt()).max(1.0);
    for s in param_scale.iter_mut().take(k_trend) {
        *s = trend_scale;
    }
    let sigma2_rough = (y_scale * y_scale).max(1.0);
    let stage1_diffuse = 1e6 / sigma2_rough;

    // 1. Estimate starting parameters for trend & exog via OLS on differenced / raw series
    let mut x0 = vec![0.0_f64; n_non_sigma];

    if k_exog > 0 {
        let (exog_data, cols) = exog.unwrap();
        let p_ols = cols + usize::from(k_trend > 0);
        let mut design = Vec::with_capacity(n * p_ols);
        for t in 0..n {
            if k_trend > 0 {
                design.push(1.0);
            }
            design.extend_from_slice(&exog_data[t * cols..(t + 1) * cols]);
        }
        if let Some(ols) = ols_qr(&design, endog, n, p_ols) {
            let exog_off = usize::from(k_trend > 0);
            if k_trend > 0 && trend != Trend::Linear {
                x0[0] = ols.params[0] / param_scale[0];
            }
            for j in 0..cols {
                x0[k_trend + j] = ols.params[exog_off + j];
            }
        }
    } else if k_trend > 0 && !y_diff_for_scale.is_empty() {
        let mean = y_diff_for_scale.iter().sum::<f64>() / (y_diff_for_scale.len() as f64);
        match trend {
            Trend::Constant | Trend::ConstantLinear => x0[0] = mean / param_scale[0],
            Trend::Linear => x0[0] = 0.0,
            Trend::None => {}
        }
    }

    // 2. Stage 1: L-BFGS on concentrated log-likelihood (fast, smooth, eliminates sigma2)
    let k_states = sarima_order.k_states();
    let mut ws = KalmanWorkspace::new(k_states);
    let mut obs_int_buf = vec![0.0_f64; n];
    let mut unscaled_buf = vec![0.0_f64; n_non_sigma + 1];

    let cfg1 = LbfgsConfig {
        max_iter,
        ..LbfgsConfig::default()
    };

    let mut total_evals = 0_usize;
    let mut total_iter = 0_usize;

    let n_scale = (n.saturating_sub(sarima_order.n_diff()).max(1)) as f64;
    let stage1 = minimize_lbfgs(&x0, cfg1, |theta_scaled| {
        for i in 0..n_non_sigma {
            unscaled_buf[i] = theta_scaled[i] * param_scale[i];
        }
        let (tp, ep, ar, ma, sar, sma, _) = unpack_params(
            &unscaled_buf[..n_non_sigma],
            sarima_order,
            k_trend,
            k_exog,
            enforce_stationarity,
            enforce_invertibility,
            false,
        );
        let mut ss = match SarimaStateSpace::build_full(
            sarima_order,
            &ar,
            &ma,
            &sar,
            &sma,
            1.0,
            true,
            enforce_stationarity,
            trend,
            &tp,
        ) {
            Ok(s) => s,
            Err(_) => return f64::INFINITY,
        };
        ss.diffuse_var = stage1_diffuse;
        let obs_int = if let Some((exog_data, cols)) = exog {
            compute_obs_intercept(exog_data, n, cols, &ep, &mut obs_int_buf);
            Some(obs_int_buf.as_slice())
        } else {
            None
        };
        let (llf, _) = sarimax_loglike_with_workspace(endog, obs_int, &ss, true, &mut ws);
        if llf.is_finite() {
            -llf / n_scale
        } else {
            f64::INFINITY
        }
    });
    total_evals += stage1.n_evals;
    total_iter += stage1.n_iter;

    // Extract concentrated sigma2_hat
    for i in 0..n_non_sigma {
        unscaled_buf[i] = stage1.x[i] * param_scale[i];
    }
    let (tp1, ep1, ar1, ma1, sar1, sma1, _) = unpack_params(
        &unscaled_buf[..n_non_sigma],
        sarima_order,
        k_trend,
        k_exog,
        enforce_stationarity,
        enforce_invertibility,
        false,
    );
    let mut ss1 = SarimaStateSpace::build_full(
        sarima_order,
        &ar1,
        &ma1,
        &sar1,
        &sma1,
        1.0,
        true,
        enforce_stationarity,
        trend,
        &tp1,
    )?;
    ss1.diffuse_var = stage1_diffuse;
    let obs_int1 = if let Some((exog_data, cols)) = exog {
        compute_obs_intercept(exog_data, n, cols, &ep1, &mut obs_int_buf);
        Some(obs_int_buf.as_slice())
    } else {
        None
    };
    let (_, sigma2_init) = sarimax_loglike_with_workspace(endog, obs_int1, &ss1, true, &mut ws);
    let sigma2_safe = if sigma2_init.is_finite() && sigma2_init > 1e-12 {
        sigma2_init
    } else {
        1.0
    };

    // 3. Stage 2: Exact non-concentrated polish only when differencing states are present
    //    (when n_diff == 0 and enforce_stationarity == true, concentrated MLE is exact).
    let (final_theta_unscaled, converged) = if sarima_order.n_diff() == 0 && enforce_stationarity {
        let mut full = unscaled_buf[..n_non_sigma].to_vec();
        full.push(sigma2_safe.ln());
        (full, stage1.converged)
    } else {
        let mut x2 = stage1.x.clone();
        x2.push(sigma2_safe.ln());

        let cfg2 = LbfgsConfig {
            max_iter: max_iter.min(20),
            gtol: 1e-5,
            ftol: 1e-10,
            ..LbfgsConfig::default()
        };

        let stage2 = minimize_lbfgs(&x2, cfg2, |theta_scaled| {
            for i in 0..n_non_sigma {
                unscaled_buf[i] = theta_scaled[i] * param_scale[i];
            }
            unscaled_buf[n_non_sigma] = theta_scaled[n_non_sigma];
            let (tp, ep, ar, ma, sar, sma, sigma2) = unpack_params(
                &unscaled_buf,
                sarima_order,
                k_trend,
                k_exog,
                enforce_stationarity,
                enforce_invertibility,
                true,
            );
            if !sigma2.is_finite() || sigma2 <= 1e-18 || sigma2 > 1e30 {
                return f64::INFINITY;
            }
            let ss = match SarimaStateSpace::build_full(
                sarima_order,
                &ar,
                &ma,
                &sar,
                &sma,
                sigma2,
                false,
                enforce_stationarity,
                trend,
                &tp,
            ) {
                Ok(s) => s,
                Err(_) => return f64::INFINITY,
            };
            let obs_int = if let Some((exog_data, cols)) = exog {
                compute_obs_intercept(exog_data, n, cols, &ep, &mut obs_int_buf);
                Some(obs_int_buf.as_slice())
            } else {
                None
            };
            let (llf, _) = sarimax_loglike_with_workspace(endog, obs_int, &ss, false, &mut ws);
            if llf.is_finite() {
                -llf / n_scale
            } else {
                f64::INFINITY
            }
        });
        total_evals += stage2.n_evals;
        total_iter += stage2.n_iter;

        let mut full = vec![0.0_f64; n_non_sigma + 1];
        for i in 0..n_non_sigma {
            full[i] = stage2.x[i] * param_scale[i];
        }
        full[n_non_sigma] = stage2.x[n_non_sigma];
        (full, stage2.converged)
    };

    // 4. Final full filter pass to collect residuals, predicted_mean, and final state
    let (trend_params, exog_params, ar_params, ma_params, sar_params, sma_params, sigma2) =
        unpack_params(
            &final_theta_unscaled,
            sarima_order,
            k_trend,
            k_exog,
            enforce_stationarity,
            enforce_invertibility,
            true,
        );

    let ss_final = SarimaStateSpace::build_full(
        sarima_order,
        &ar_params,
        &ma_params,
        &sar_params,
        &sma_params,
        sigma2,
        false,
        enforce_stationarity,
        trend,
        &trend_params,
    )?;

    let obs_int_final = if let Some((exog_data, cols)) = exog {
        compute_obs_intercept(exog_data, n, cols, &exog_params, &mut obs_int_buf);
        Some(obs_int_buf.as_slice())
    } else {
        None
    };

    let filt = kalman_filter_full(endog, obs_int_final, &ss_final, false)?;

    // Information criteria matching statsmodels
    let k_params = n_non_sigma + 1; // includes sigma2
    let n_eff = filt.nobs_effective as f64;
    let k_f = k_params as f64;
    let llf = filt.llf;
    let aic = -2.0 * llf + 2.0 * k_f;
    let bic = -2.0 * llf + k_f * n_eff.ln();
    let hqic = -2.0 * llf + 2.0 * k_f * n_eff.ln().ln();
    let aicc = if n_eff - k_f - 1.0 > 0.0 {
        aic + (2.0 * k_f * (k_f + 1.0)) / (n_eff - k_f - 1.0)
    } else {
        f64::INFINITY
    };

    Ok(SarimaxFitResult {
        order,
        seasonal_order,
        trend,
        trend_params,
        exog_params,
        ar_params,
        ma_params,
        sar_params,
        sma_params,
        sigma2,
        llf,
        aic,
        aicc,
        bic,
        hqic,
        nobs: n,
        nobs_effective: filt.nobs_effective,
        k_params,
        residuals: filt.residuals,
        predicted_mean: filt.predicted_mean,
        final_a: filt.final_a,
        final_p: filt.final_p,
        converged,
        n_iter: total_iter,
        n_evals: total_evals,
    })
}

/// Forecast `n_periods` steps ahead with `(1 - alpha)` confidence intervals.
/// Returns `(means, lower, upper)`.
#[allow(clippy::too_many_arguments)]
pub fn predict_sarimax(
    order: (usize, usize, usize),
    seasonal_order: (usize, usize, usize, usize),
    trend: Trend,
    trend_params: &[f64],
    exog_params: &[f64],
    ar_params: &[f64],
    ma_params: &[f64],
    sar_params: &[f64],
    sma_params: &[f64],
    sigma2: f64,
    final_a: &[f64],
    final_p: &[f64],
    nobs: usize,
    n_periods: usize,
    future_exog: Option<(&[f64], usize)>,
    alpha: f64,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), SarimaError> {
    let sarima_order = SarimaOrder::new(order, seasonal_order)?;
    let ss = SarimaStateSpace::build_full(
        sarima_order,
        ar_params,
        ma_params,
        sar_params,
        sma_params,
        sigma2,
        false,
        true,
        trend,
        trend_params,
    )?;

    let mut obs_int = vec![0.0_f64; n_periods];
    let obs_opt = if let Some((exog_data, cols)) = future_exog {
        if exog_data.len() != n_periods * cols || cols != exog_params.len() {
            return Err(SarimaError::InvalidParamLength {
                name: "future_exog",
                expected: n_periods * exog_params.len(),
                actual: exog_data.len(),
            });
        }
        compute_obs_intercept(exog_data, n_periods, cols, exog_params, &mut obs_int);
        Some(obs_int.as_slice())
    } else {
        None
    };

    let (means, vars) = kalman_forecast(&ss, final_a, final_p, nobs, n_periods, obs_opt);
    let z = normal_ppf(1.0 - alpha / 2.0);
    let mut lower = Vec::with_capacity(n_periods);
    let mut upper = Vec::with_capacity(n_periods);
    for (m, v) in means.iter().zip(vars.iter()) {
        let half = z * v.sqrt();
        lower.push(m - half);
        upper.push(m + half);
    }

    Ok((means, lower, upper))
}
