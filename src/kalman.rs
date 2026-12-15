//! Structured, zero-allocation-in-loop Kalman filter for univariate SARIMA log-likelihood.
//!
//! Exploits the sparsity of Z (only d + D + 1 ones), T (companion/shift rows with ~1-3 non-zeros),
//! and R (only non-zero MA lag coefficients) to reduce each step from O(k^3) to O(k^2).

use std::f64::consts::PI;

use crate::sarima::{SarimaError, SarimaStateSpace};

const LN_2PI: f64 = 1.8378770664093453; // ln(2 * pi)

/// Preallocated workspace for running the Kalman filter without heap allocations in the time loop.
#[derive(Debug, Clone)]
pub struct KalmanWorkspace {
    k: usize,
    /// Predicted state vector a_{t|t-1}, length k.
    a: Vec<f64>,
    /// Next state scratch buffer, length k.
    a_next: Vec<f64>,
    /// Predicted state covariance P_{t|t-1}, row-major k x k.
    p: Vec<f64>,
    /// Filtered state covariance / scratch matrix M = T * P_filt, row-major k x k.
    tmp: Vec<f64>,
    /// P * Z^T vector, length k.
    pz: Vec<f64>,
    /// Kalman gain vector K = (P * Z^T) / F, length k.
    gain: Vec<f64>,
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

    /// Initialize approximate diffuse state: a_0 = 0, P_0 = diffuse_var * I_k.
    #[inline]
    fn init_approximate_diffuse(&mut self, diffuse_var: f64) {
        self.a.fill(0.0);
        self.p.fill(0.0);
        let k = self.k;
        for i in 0..k {
            self.p[i * k + i] = diffuse_var;
        }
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

/// Evaluate log-likelihood reusing a preallocated `KalmanWorkspace`.
pub fn sarima_loglike_with_workspace(
    endog: &[f64],
    ss: &SarimaStateSpace,
    concentrate_scale: bool,
    ws: &mut KalmanWorkspace,
) -> f64 {
    let k = ss.k_states;
    debug_assert_eq!(ws.k, k);

    ws.init_approximate_diffuse(ss.diffuse_var);

    let z_ones = &ss.z_ones;
    let t_rows = &ss.t_rows;
    let r_nz = &ss.r_nz;
    let q_var = ss.q_var;
    let burn = ss.loglikelihood_burn;

    let mut sum_log_f = 0.0_f64;
    let mut sum_v2_over_f = 0.0_f64;
    let mut n_obs_effective = 0_usize;

    for (t, &y_t) in endog.iter().enumerate() {
        if !y_t.is_nan() {
            // 1. Forecast error: v_t = y_t - Z * a_t
            let mut y_hat = 0.0_f64;
            for &zi in z_ones {
                y_hat += ws.a[zi];
            }
            let v_t = y_t - y_hat;

            // 2. pz = P * Z^T (sum of the columns of P indexed by z_ones; P is symmetric, so sum rows!)
            // Summing rows is contiguous in row-major layout!
            ws.pz.fill(0.0);
            for &zi in z_ones {
                let row = &ws.p[zi * k..(zi + 1) * k];
                for j in 0..k {
                    ws.pz[j] += row[j];
                }
            }

            // 3. Forecast variance: F_t = Z * pz
            let mut f_t = 0.0_f64;
            for &zi in z_ones {
                f_t += ws.pz[zi];
            }

            if f_t <= 0.0 || !f_t.is_finite() {
                return f64::NEG_INFINITY;
            }

            let inv_f = 1.0 / f_t;

            if t >= burn {
                sum_log_f += f_t.ln();
                sum_v2_over_f += v_t * v_t * inv_f;
                n_obs_effective += 1;
            }

            // 4. Filtered state: a_{t|t} = a_{t|t-1} + (pz / F_t) * v_t
            //    and filtered covariance: P_{t|t} = P_{t|t-1} - (pz * pz^T) / F_t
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
            // Mirror upper triangle to lower triangle so row reads stay contiguous
            for i in 0..k {
                for j in (i + 1)..k {
                    ws.p[j * k + i] = ws.p[i * k + j];
                }
            }
        }

        // 5. Time update (prediction for t + 1):
        //    a_{t+1|t} = T * a_{t|t}
        for i in 0..k {
            let row_t = &t_rows[i];
            let mut acc = 0.0_f64;
            for (&col, &val) in row_t.cols.iter().zip(row_t.vals.iter()) {
                acc += val * ws.a[col];
            }
            ws.a_next[i] = acc;
        }
        std::mem::swap(&mut ws.a, &mut ws.a_next);

        // 6. Covariance time update: P_{t+1|t} = T * P_{t|t} * T^T + Q * R * R^T
        //    Step 6a: tmp = T * P_{t|t} (each row i of tmp is a sparse linear combination of rows of P)
        for i in 0..k {
            let row_t = &t_rows[i];
            let dst = &mut ws.tmp[i * k..(i + 1) * k];
            match row_t.cols.len() {
                0 => dst.fill(0.0),
                1 => {
                    let c0 = row_t.cols[0];
                    let v0 = row_t.vals[0];
                    let src = &ws.p[c0 * k..(c0 + 1) * k];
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
                    let s0 = &ws.p[c0 * k..(c0 + 1) * k];
                    let s1 = &ws.p[c1 * k..(c1 + 1) * k];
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
                        let src = &ws.p[c * k..(c + 1) * k];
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

        //    Step 6b: P_{t+1|t} = tmp * T^T (compute upper triangle only, then mirror)
        for i in 0..k {
            let tmp_row = &ws.tmp[i * k..(i + 1) * k];
            let p_row = &mut ws.p[i * k..(i + 1) * k];
            for j in i..k {
                let row_tj = &t_rows[j];
                let mut acc = 0.0_f64;
                for (&col, &val) in row_tj.cols.iter().zip(row_tj.vals.iter()) {
                    acc += val * tmp_row[col];
                }
                p_row[j] = acc;
            }
        }

        //    Step 6c: Add sparse rank-1 Q * R * R^T to upper triangle
        for (idx_a, &(ri, rvi)) in r_nz.iter().enumerate() {
            let q_rvi = q_var * rvi;
            for &(rj, rvj) in &r_nz[idx_a..] {
                // r_nz is sorted by index, so ri <= rj
                ws.p[ri * k + rj] += q_rvi * rvj;
            }
        }

        // Mirror upper triangle to lower triangle
        for i in 0..k {
            for j in (i + 1)..k {
                ws.p[j * k + i] = ws.p[i * k + j];
            }
        }
    }

    if n_obs_effective == 0 {
        return 0.0;
    }

    let n_f = n_obs_effective as f64;
    if concentrate_scale {
        let sigma2_hat = sum_v2_over_f / n_f;
        if sigma2_hat <= 0.0 || !sigma2_hat.is_finite() {
            return f64::NEG_INFINITY;
        }
        let _ = PI; // keep import clean if needed
        -0.5 * (n_f * (LN_2PI + sigma2_hat.ln() + 1.0) + sum_log_f)
    } else {
        -0.5 * (n_f * LN_2PI + sum_log_f + sum_v2_over_f)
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
