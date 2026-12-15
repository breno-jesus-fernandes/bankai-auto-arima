//! Structured, zero-allocation-in-loop Kalman filter for univariate SARIMA / SARIMAX.
//!
//! Exploits the sparsity of Z (only d + D + 1 ones), T (companion/shift rows with ~1-3 non-zeros),
//! and R (only non-zero MA lag coefficients) to reduce each step from O(k^3) to O(k^2).

use crate::linalg::solve_discrete_lyapunov;
use crate::sarima::{SarimaError, SarimaStateSpace, Trend};

const LN_2PI: f64 = 1.837_877_066_409_345_3;

/// Preallocated workspace for running the Kalman filter without heap allocations in the time loop.
#[derive(Debug, Clone)]
pub struct KalmanWorkspace {
    k: usize,
    pub a: Vec<f64>,
    a_next: Vec<f64>,
    pub p: Vec<f64>,
    tmp: Vec<f64>,
    pz: Vec<f64>,
    gain: Vec<f64>,
}

/// Full output of a Kalman filtering pass (for residuals, in-sample predictions, and forecasting).
#[derive(Debug, Clone)]
pub struct KalmanFilterOutput {
    pub llf: f64,
    pub sigma2_hat: f64,
    pub nobs_effective: usize,
    pub residuals: Vec<f64>,
    pub predicted_mean: Vec<f64>,
    pub final_a: Vec<f64>,
    pub final_p: Vec<f64>,
}

impl KalmanWorkspace {
    pub fn new(k: usize) -> Self {
        Self {
            k,
            a: vec![0.0; k],
            a_next: vec![0.0; k],
            p: vec![0.0; k * k],
            tmp: vec![0.0; k * k],
            pz: vec![0.0; k],
            gain: vec![0.0; k],
        }
    }

    /// Initialize state mean and covariance matching `statsmodels` SARIMAX.
    fn init_state(&mut self, ss: &SarimaStateSpace) -> bool {
        let k = self.k;
        self.a.fill(0.0);
        self.p.fill(0.0);

        if !ss.stationary_init {
            for i in 0..k {
                self.p[i * k + i] = ss.diffuse_var;
            }
            return true;
        }

        // Diffuse initialization for differencing states 0..n_diff
        let n_diff = ss.n_diff;
        for i in 0..n_diff {
            self.p[i * k + i] = ss.diffuse_var;
        }

        // Stationary initialization for ARMA block n_diff..k
        let r = ss.k_order;
        if ss.ar_reduced.is_empty() {
            // Closed-form O(r^2) exact stationary covariance for pure MA / shift companion matrix:
            // P_arma[i, j] = q_var * sum_{l=0}^{r - 1 - max(i, j)} R[i + l] * R[j + l]
            let mut r_dense = vec![0.0_f64; r];
            for &(ri, rvi) in &ss.r_nz {
                r_dense[ri - n_diff] = rvi;
            }
            for i in 0..r {
                for j in i..r {
                    let max_ij = j; // since j >= i
                    let limit = r - max_ij;
                    let mut acc = 0.0_f64;
                    for l in 0..limit {
                        acc += r_dense[i + l] * r_dense[j + l];
                    }
                    let val = ss.q_var * acc;
                    self.p[(n_diff + i) * k + (n_diff + j)] = val;
                    self.p[(n_diff + j) * k + (n_diff + i)] = val;
                }
            }
        } else {
            let mut t_arma = vec![0.0_f64; r * r];
            for u in 0..r {
                if u < ss.ar_reduced.len() {
                    t_arma[u * r] = ss.ar_reduced[u];
                }
                if u + 1 < r {
                    t_arma[u * r + (u + 1)] = 1.0;
                }
            }
            let mut q_arma = vec![0.0_f64; r * r];
            for &(ri, rvi) in &ss.r_nz {
                let li = ri - n_diff;
                let q_rvi = ss.q_var * rvi;
                for &(rj, rvj) in &ss.r_nz {
                    let lj = rj - n_diff;
                    q_arma[li * r + lj] = q_rvi * rvj;
                }
            }

            let p_arma = match solve_discrete_lyapunov(&t_arma, &q_arma, r) {
                Some(p) => p,
                None => return false,
            };
            for i in 0..r {
                for j in 0..r {
                    self.p[(n_diff + i) * k + (n_diff + j)] = p_arma[i * r + j];
                }
            }
        }

        // Stationary initial mean a_0 for constant trend (only when trend is Constant)
        if ss.trend == Trend::Constant {
            let c0 = ss.trend_params[0];
            let ar_sum: f64 = ss.ar_reduced.iter().sum();
            let denom = 1.0 - ar_sum;
            if denom.abs() > 1e-12 {
                let a0_0 = c0 / denom;
                self.a[n_diff] = a0_0;
                for u in (1..r).rev() {
                    let ar_u = if u < ss.ar_reduced.len() {
                        ss.ar_reduced[u]
                    } else {
                        0.0
                    };
                    let next = if u + 1 < r {
                        self.a[n_diff + u + 1]
                    } else {
                        0.0
                    };
                    self.a[n_diff + u] = ar_u * a0_0 + next;
                }
            }
        }

        true
    }
}

/// Evaluate exact Gaussian log-likelihood for a univariate SARIMA state-space model.
pub fn sarima_loglike_eval(
    endog: &[f64],
    ss: &SarimaStateSpace,
    concentrate_scale: bool,
) -> Result<f64, SarimaError> {
    if endog.is_empty() {
        return Err(SarimaError::EmptySeries);
    }
    let mut ws = KalmanWorkspace::new(ss.k_states);
    Ok(sarima_loglike_with_workspace(
        endog,
        ss,
        concentrate_scale,
        &mut ws,
    ))
}

/// Evaluate log-likelihood reusing a preallocated `KalmanWorkspace` (no obs_intercept).
pub fn sarima_loglike_with_workspace(
    endog: &[f64],
    ss: &SarimaStateSpace,
    concentrate_scale: bool,
    ws: &mut KalmanWorkspace,
) -> f64 {
    sarimax_loglike_with_workspace(endog, None, ss, concentrate_scale, ws).0
}

/// Evaluate log-likelihood with optional observation intercept `obs_intercept` (from `X * beta`),
/// returning `(llf, sigma2_hat)`.
pub fn sarimax_loglike_with_workspace(
    endog: &[f64],
    obs_intercept: Option<&[f64]>,
    ss: &SarimaStateSpace,
    concentrate_scale: bool,
    ws: &mut KalmanWorkspace,
) -> (f64, f64) {
    let k = ss.k_states;
    debug_assert_eq!(ws.k, k);

    if !ws.init_state(ss) {
        return (f64::NEG_INFINITY, f64::NAN);
    }

    let z_ones = &ss.z_ones;
    let t_rows = &ss.t_rows;
    let r_nz = &ss.r_nz;
    let q_var = ss.q_var;
    let burn = ss.loglikelihood_burn;
    let n_diff = ss.n_diff;
    let has_trend = ss.trend != Trend::None;

    let mut sum_log_f = 0.0_f64;
    let mut sum_v2_over_f = 0.0_f64;
    let mut n_obs_effective = 0_usize;

    for (t, &y_t) in endog.iter().enumerate() {
        if !y_t.is_nan() {
            let mut y_hat = match obs_intercept {
                Some(d) => d[t],
                None => 0.0,
            };
            for &zi in z_ones {
                y_hat += ws.a[zi];
            }
            let v_t = y_t - y_hat;

            ws.pz.fill(0.0);
            for &zi in z_ones {
                let row = &ws.p[zi * k..(zi + 1) * k];
                for j in 0..k {
                    ws.pz[j] += row[j];
                }
            }

            let mut f_t = 0.0_f64;
            for &zi in z_ones {
                f_t += ws.pz[zi];
            }

            if f_t <= 0.0 || !f_t.is_finite() {
                return (f64::NEG_INFINITY, f64::NAN);
            }

            let inv_f = 1.0 / f_t;

            if t >= burn {
                sum_log_f += f_t.ln();
                sum_v2_over_f += v_t * v_t * inv_f;
                n_obs_effective += 1;
            }

            let v_inv_f = v_t * inv_f;
            for i in 0..k {
                let pzi = ws.pz[i];
                ws.gain[i] = pzi * inv_f;
                ws.a[i] += pzi * v_inv_f;
            }

            for i in 0..k {
                let gi = ws.gain[i];
                let row = &mut ws.p[i * k..(i + 1) * k];
                for j in i..k {
                    row[j] -= gi * ws.pz[j];
                }
            }
            for i in 0..k {
                for j in (i + 1)..k {
                    ws.p[j * k + i] = ws.p[i * k + j];
                }
            }
        }

        // State prediction: a_{t+1|t} = T * a_{t|t} + c_t
        for i in 0..k {
            let row_t = &t_rows[i];
            let mut acc = 0.0_f64;
            for (&col, &val) in row_t.cols.iter().zip(row_t.vals.iter()) {
                acc += val * ws.a[col];
            }
            ws.a_next[i] = acc;
        }
        if has_trend {
            ws.a_next[n_diff] += ss.trend.eval(&ss.trend_params, t);
        }
        std::mem::swap(&mut ws.a, &mut ws.a_next);

        // Covariance prediction: P_{t+1|t} = T * P_{t|t} * T^T + Q * R * R^T
        time_update_cov(k, t_rows, r_nz, q_var, &mut ws.p, &mut ws.tmp);
    }

    if n_obs_effective == 0 {
        return (0.0, q_var);
    }

    let n_f = n_obs_effective as f64;
    if concentrate_scale {
        let sigma2_hat = sum_v2_over_f / n_f;
        if sigma2_hat <= 0.0 || !sigma2_hat.is_finite() {
            return (f64::NEG_INFINITY, f64::NAN);
        }
        let llf = -0.5 * (n_f * (LN_2PI + sigma2_hat.ln() + 1.0) + sum_log_f);
        (llf, sigma2_hat)
    } else {
        let llf = -0.5 * (n_f * LN_2PI + sum_log_f + sum_v2_over_f);
        (llf, q_var)
    }
}

/// Full Kalman filter pass recording residuals, predicted means, and final state `(a_{T+1|T}, P_{T+1|T})`
/// for out-of-sample forecasting.
pub fn kalman_filter_full(
    endog: &[f64],
    obs_intercept: Option<&[f64]>,
    ss: &SarimaStateSpace,
    concentrate_scale: bool,
) -> Result<KalmanFilterOutput, SarimaError> {
    if endog.is_empty() {
        return Err(SarimaError::EmptySeries);
    }
    let k = ss.k_states;
    let n = endog.len();
    let mut ws = KalmanWorkspace::new(k);
    if !ws.init_state(ss) {
        return Err(SarimaError::NumericalFailure(
            "failed to initialize stationary Kalman state covariance".to_string(),
        ));
    }

    let z_ones = &ss.z_ones;
    let t_rows = &ss.t_rows;
    let r_nz = &ss.r_nz;
    let q_var = ss.q_var;
    let burn = ss.loglikelihood_burn;
    let n_diff = ss.n_diff;
    let has_trend = ss.trend != Trend::None;

    let mut residuals = vec![0.0_f64; n];
    let mut predicted_mean = vec![0.0_f64; n];
    let mut sum_log_f = 0.0_f64;
    let mut sum_v2_over_f = 0.0_f64;
    let mut n_obs_effective = 0_usize;

    for (t, &y_t) in endog.iter().enumerate() {
        let mut y_hat = match obs_intercept {
            Some(d) => d[t],
            None => 0.0,
        };
        for &zi in z_ones {
            y_hat += ws.a[zi];
        }
        predicted_mean[t] = y_hat;

        if !y_t.is_nan() {
            let v_t = y_t - y_hat;
            residuals[t] = v_t;

            ws.pz.fill(0.0);
            for &zi in z_ones {
                let row = &ws.p[zi * k..(zi + 1) * k];
                for j in 0..k {
                    ws.pz[j] += row[j];
                }
            }

            let mut f_t = 0.0_f64;
            for &zi in z_ones {
                f_t += ws.pz[zi];
            }
            if f_t <= 0.0 || !f_t.is_finite() {
                return Err(SarimaError::NumericalFailure(format!(
                    "non-positive forecast variance F_t={f_t} at t={t}"
                )));
            }
            let inv_f = 1.0 / f_t;
            if t >= burn {
                sum_log_f += f_t.ln();
                sum_v2_over_f += v_t * v_t * inv_f;
                n_obs_effective += 1;
            }

            let v_inv_f = v_t * inv_f;
            for i in 0..k {
                let pzi = ws.pz[i];
                ws.gain[i] = pzi * inv_f;
                ws.a[i] += pzi * v_inv_f;
            }
            for i in 0..k {
                let gi = ws.gain[i];
                let row = &mut ws.p[i * k..(i + 1) * k];
                for j in i..k {
                    row[j] -= gi * ws.pz[j];
                }
            }
            for i in 0..k {
                for j in (i + 1)..k {
                    ws.p[j * k + i] = ws.p[i * k + j];
                }
            }
        } else {
            residuals[t] = f64::NAN;
        }

        // Prediction for t + 1
        for i in 0..k {
            let row_t = &t_rows[i];
            let mut acc = 0.0_f64;
            for (&col, &val) in row_t.cols.iter().zip(row_t.vals.iter()) {
                acc += val * ws.a[col];
            }
            ws.a_next[i] = acc;
        }
        if has_trend {
            ws.a_next[n_diff] += ss.trend.eval(&ss.trend_params, t);
        }
        std::mem::swap(&mut ws.a, &mut ws.a_next);

        time_update_cov(k, t_rows, r_nz, q_var, &mut ws.p, &mut ws.tmp);
    }

    let n_f = n_obs_effective as f64;
    let (llf, sigma2_hat) = if n_obs_effective == 0 {
        (0.0, q_var)
    } else if concentrate_scale {
        let s2 = sum_v2_over_f / n_f;
        let ll = -0.5 * (n_f * (LN_2PI + s2.ln() + 1.0) + sum_log_f);
        (ll, s2)
    } else {
        let ll = -0.5 * (n_f * LN_2PI + sum_log_f + sum_v2_over_f);
        (ll, q_var)
    };

    Ok(KalmanFilterOutput {
        llf,
        sigma2_hat,
        nobs_effective: n_obs_effective,
        residuals,
        predicted_mean,
        final_a: ws.a,
        final_p: ws.p,
    })
}

/// Forecast `n_periods` steps ahead starting from `(final_a, final_p)` at time `nobs`.
/// Returns `(means, variances)`.
pub fn kalman_forecast(
    ss: &SarimaStateSpace,
    final_a: &[f64],
    final_p: &[f64],
    nobs: usize,
    n_periods: usize,
    future_obs_intercept: Option<&[f64]>,
) -> (Vec<f64>, Vec<f64>) {
    let k = ss.k_states;
    let z_ones = &ss.z_ones;
    let t_rows = &ss.t_rows;
    let r_nz = &ss.r_nz;
    let q_var = ss.q_var;
    let n_diff = ss.n_diff;
    let has_trend = ss.trend != Trend::None;

    let mut a = final_a.to_vec();
    let mut a_next = vec![0.0_f64; k];
    let mut p = final_p.to_vec();
    let mut tmp = vec![0.0_f64; k * k];
    let mut pz = vec![0.0_f64; k];

    let mut means = Vec::with_capacity(n_periods);
    let mut vars = Vec::with_capacity(n_periods);

    for step in 0..n_periods {
        let mut y_hat = match future_obs_intercept {
            Some(d) => d[step],
            None => 0.0,
        };
        for &zi in z_ones {
            y_hat += a[zi];
        }
        means.push(y_hat);

        pz.fill(0.0);
        for &zi in z_ones {
            let row = &p[zi * k..(zi + 1) * k];
            for j in 0..k {
                pz[j] += row[j];
            }
        }
        let mut f_t = 0.0_f64;
        for &zi in z_ones {
            f_t += pz[zi];
        }
        vars.push(f_t.max(0.0));

        // Propagate forward without observation update
        for i in 0..k {
            let row_t = &t_rows[i];
            let mut acc = 0.0_f64;
            for (&col, &val) in row_t.cols.iter().zip(row_t.vals.iter()) {
                acc += val * a[col];
            }
            a_next[i] = acc;
        }
        if has_trend {
            a_next[n_diff] += ss.trend.eval(&ss.trend_params, nobs + step);
        }
        std::mem::swap(&mut a, &mut a_next);

        time_update_cov(k, t_rows, r_nz, q_var, &mut p, &mut tmp);
    }

    (means, vars)
}

#[inline]
fn time_update_cov(
    k: usize,
    t_rows: &[crate::sarima::SparseRow],
    r_nz: &[(usize, f64)],
    q_var: f64,
    p: &mut [f64],
    tmp: &mut [f64],
) {
    // tmp = T * P
    for i in 0..k {
        let row_t = &t_rows[i];
        let dst = &mut tmp[i * k..(i + 1) * k];
        match row_t.cols.len() {
            0 => dst.fill(0.0),
            1 => {
                let c0 = row_t.cols[0];
                let v0 = row_t.vals[0];
                let src = &p[c0 * k..(c0 + 1) * k];
                if v0 == 1.0 {
                    dst.copy_from_slice(src);
                } else {
                    for j in 0..k {
                        dst[j] = v0 * src[j];
                    }
                }
            }
            2 => {
                let c0 = row_t.cols[0];
                let v0 = row_t.vals[0];
                let c1 = row_t.cols[1];
                let v1 = row_t.vals[1];
                let s0 = &p[c0 * k..(c0 + 1) * k];
                let s1 = &p[c1 * k..(c1 + 1) * k];
                if v0 == 1.0 && v1 == 1.0 {
                    for j in 0..k {
                        dst[j] = s0[j] + s1[j];
                    }
                } else if v1 == 1.0 {
                    for j in 0..k {
                        dst[j] = v0 * s0[j] + s1[j];
                    }
                } else {
                    for j in 0..k {
                        dst[j] = v0 * s0[j] + v1 * s1[j];
                    }
                }
            }
            _ => {
                dst.fill(0.0);
                for (&c, &v) in row_t.cols.iter().zip(row_t.vals.iter()) {
                    let src = &p[c * k..(c + 1) * k];
                    if v == 1.0 {
                        for j in 0..k {
                            dst[j] += src[j];
                        }
                    } else {
                        for j in 0..k {
                            dst[j] += v * src[j];
                        }
                    }
                }
            }
        }
    }

    // P = tmp * T^T (upper triangle)
    for i in 0..k {
        let tmp_row = &tmp[i * k..(i + 1) * k];
        let p_row = &mut p[i * k..(i + 1) * k];
        for j in i..k {
            let row_tj = &t_rows[j];
            let mut acc = 0.0_f64;
            for (&col, &val) in row_tj.cols.iter().zip(row_tj.vals.iter()) {
                acc += val * tmp_row[col];
            }
            p_row[j] = acc;
        }
    }

    // Add sparse Q * R * R^T to upper triangle
    for (idx_a, &(ri, rvi)) in r_nz.iter().enumerate() {
        let q_rvi = q_var * rvi;
        for &(rj, rvj) in &r_nz[idx_a..] {
            p[ri * k + rj] += q_rvi * rvj;
        }
    }

    // Mirror upper triangle to lower triangle
    for i in 0..k {
        for j in (i + 1)..k {
            p[j * k + i] = p[i * k + j];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sarima::SarimaOrder;

    #[test]
    fn finite_loglike_for_simple_ar1() {
        let y = [1.0, 1.5, 1.2, 1.8, 2.0, 1.7, 1.9, 2.3, 2.1, 2.5];
        let order = SarimaOrder::new((1, 0, 0), (0, 0, 0, 0)).unwrap();
        let ss = SarimaStateSpace::build(order, &[0.6], &[], &[], &[], 1.0, false).unwrap();
        let ll = sarima_loglike_eval(&y, &ss, false).unwrap();
        assert!(ll.is_finite());
        assert!(ll < 0.0);
    }
}
