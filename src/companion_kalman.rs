//! Zero-allocation companion-form Kalman filter for stationary differenced ARMA/SARMA models.
//!
//! When `n_diff == 0` (differenced series), the Harvey state-space form has:
//! - Design vector `Z = [1, 0, ..., 0]` (single scalar read `a[0]`, `P[0, j]`, `P[0, 0]`)
//! - Companion transition matrix `T`: first column `ar[0..r]`, superdiagonal `1.0`
//! - Sparse selection vector `R`: non-zero entries `(idx, val)`
//!
//! This eliminates ALL per-evaluation heap allocations (`SarimaStateSpace`, `Vec<SparseRow>`)
//! and pointer chasing inside the L-BFGS inner loop.

use crate::linalg::solve_discrete_lyapunov;
use crate::sarima::{multiply_ar_polynomials, multiply_ma_polynomials};

const LN_2PI: f64 = 1.837_877_066_409_345_3;

/// Preallocated workspace for zero-allocation companion Kalman evaluations inside L-BFGS.
#[derive(Debug, Clone)]
pub struct CompanionWorkspace {
    r: usize,
    ar_pad: Vec<f64>,
    r_dense: Vec<f64>,
    r_nz: Vec<(usize, f64)>,
    a: Vec<f64>,
    a_next: Vec<f64>,
    p: Vec<f64>,
    tmp: Vec<f64>,
    pz: Vec<f64>,
    t_arma: Vec<f64>,
    q_arma: Vec<f64>,
}

impl CompanionWorkspace {
    pub fn new(r: usize) -> Self {
        let r = r.max(1);
        Self {
            r,
            ar_pad: vec![0.0; r],
            r_dense: vec![0.0; r],
            r_nz: Vec::with_capacity(16),
            a: vec![0.0; r],
            a_next: vec![0.0; r],
            p: vec![0.0; r * r],
            tmp: vec![0.0; r * r],
            pz: vec![0.0; r],
            t_arma: vec![0.0; r * r],
            q_arma: vec![0.0; r * r],
        }
    }

    fn populate_polynomials(
        &mut self,
        ar: &[f64],
        ma: &[f64],
        sar: &[f64],
        sma: &[f64],
        s: usize,
    ) -> bool {
        let r = self.r;
        self.ar_pad.fill(0.0);
        let ar_red = multiply_ar_polynomials(ar, sar, s);
        let has_ar = ar_red.iter().any(|&v| v != 0.0);
        for (i, &c) in ar_red.iter().enumerate() {
            if i < r {
                self.ar_pad[i] = c;
            }
        }

        self.r_dense.fill(0.0);
        self.r_dense[0] = 1.0;
        self.r_nz.clear();
        self.r_nz.push((0, 1.0));
        let ma_red = multiply_ma_polynomials(ma, sma, s);
        for (i, &c) in ma_red.iter().enumerate() {
            if c != 0.0 && i + 1 < r {
                self.r_dense[i + 1] = c;
                self.r_nz.push((i + 1, c));
            }
        }
        has_ar
    }

    fn init_stationary(&mut self, has_ar: bool) -> bool {
        let r = self.r;
        self.a.fill(0.0);

        if !has_ar {
            // Exact closed-form O(r^2) stationary covariance for pure MA companion shift matrix
            self.p.fill(0.0);
            for i in 0..r {
                for j in i..r {
                    let limit = r - j;
                    let mut acc = 0.0_f64;
                    for l in 0..limit {
                        acc += self.r_dense[i + l] * self.r_dense[j + l];
                    }
                    self.p[i * r + j] = acc;
                    self.p[j * r + i] = acc;
                }
            }
            return true;
        }

        self.t_arma.fill(0.0);
        for u in 0..r {
            self.t_arma[u * r] = self.ar_pad[u];
            if u + 1 < r {
                self.t_arma[u * r + (u + 1)] = 1.0;
            }
        }
        self.q_arma.fill(0.0);
        for &(ri, rvi) in &self.r_nz {
            for &(rj, rvj) in &self.r_nz {
                self.q_arma[ri * r + rj] = rvi * rvj;
            }
        }

        match solve_discrete_lyapunov(&self.t_arma, &self.q_arma, r) {
            Some(p0) => {
                self.p.copy_from_slice(&p0);
                true
            }
            None => false,
        }
    }

    /// Evaluate concentrated Gaussian log-likelihood and `sigma2_hat` on a zero-mean
    /// differenced series `w` using the fused companion-form Kalman recursion.
    pub fn loglike_concentrated(
        &mut self,
        w: &[f64],
        ar: &[f64],
        ma: &[f64],
        sar: &[f64],
        sma: &[f64],
        s: usize,
    ) -> (f64, f64) {
        let r = self.r;
        let has_ar = self.populate_polynomials(ar, ma, sar, sma, s);
        if !self.init_stationary(has_ar) {
            return (f64::NEG_INFINITY, f64::NAN);
        }

        let mut sum_log_f = 0.0_f64;
        let mut sum_v2_over_f = 0.0_f64;
        let mut n_eff = 0_usize;
        let mut steady_state = false;

        for &y_t in w {
            if steady_state {
                if y_t.is_nan() {
                    // Missing observation breaks the P_{t|t} = 0 fixed point; re-enter full covariance path
                    steady_state = false;
                    self.p.fill(0.0);
                    for (idx_a, &(ri, rvi)) in self.r_nz.iter().enumerate() {
                        for &(rj, rvj) in &self.r_nz[idx_a..] {
                            let val = rvi * rvj;
                            self.p[ri * r + rj] = val;
                            self.p[rj * r + ri] = val;
                        }
                    }
                } else {
                    // Exact Harvey steady-state O(r) step: F_t = 1, log(F_t) = 0, P_{t|t} = 0 => P_{t+1|t} = R R^T
                    let v_t = y_t - self.a[0];
                    sum_v2_over_f += v_t * v_t;
                    n_eff += 1;
                    for i in 0..(r - 1) {
                        self.a_next[i] = self.ar_pad[i] * y_t + self.a[i + 1] + self.r_dense[i + 1] * v_t;
                    }
                    self.a_next[r - 1] = self.ar_pad[r - 1] * y_t;
                    std::mem::swap(&mut self.a, &mut self.a_next);
                    continue;
                }
            }

            if !y_t.is_nan() {
                // Z = [1, 0, ..., 0] => y_hat = a[0], pz = row 0 of P, F_t = P[0, 0]
                let v_t = y_t - self.a[0];
                let f_t = self.p[0];
                if f_t <= 0.0 || !f_t.is_finite() {
                    return (f64::NEG_INFINITY, f64::NAN);
                }
                let inv_f = 1.0 / f_t;
                sum_log_f += f_t.ln();
                sum_v2_over_f += v_t * v_t * inv_f;
                n_eff += 1;

                self.pz.copy_from_slice(&self.p[..r]);
                let v_inv_f = v_t * inv_f;
                for i in 0..r {
                    self.a[i] += self.pz[i] * v_inv_f;
                }

                // Rank-1 filtered covariance update (upper triangle + mirror) & trace check for steady-state
                let mut trace_filt = 0.0_f64;
                for i in 0..r {
                    let gi = self.pz[i] * inv_f;
                    let row = &mut self.p[i * r..(i + 1) * r];
                    for j in i..r {
                        row[j] -= gi * self.pz[j];
                    }
                    trace_filt += row[i].abs();
                }

                if trace_filt < 1e-11 && (f_t - 1.0).abs() < 1e-9 {
                    // Exact fixed point reached: P_{t|t} = 0 => P_{t+1|t} = R R^T forever
                    let a0 = self.a[0];
                    for i in 0..(r - 1) {
                        self.a_next[i] = self.ar_pad[i] * a0 + self.a[i + 1];
                    }
                    self.a_next[r - 1] = self.ar_pad[r - 1] * a0;
                    std::mem::swap(&mut self.a, &mut self.a_next);
                    steady_state = true;
                    continue;
                }

                for i in 0..r {
                    for j in (i + 1)..r {
                        self.p[j * r + i] = self.p[i * r + j];
                    }
                }
            }

            // State prediction: a_{t+1|t}[i] = ar[i] * a[0] + a[i+1]
            let a0 = self.a[0];
            for i in 0..(r - 1) {
                self.a_next[i] = self.ar_pad[i] * a0 + self.a[i + 1];
            }
            self.a_next[r - 1] = self.ar_pad[r - 1] * a0;
            std::mem::swap(&mut self.a, &mut self.a_next);

            // Covariance prediction:
            // Step 1: tmp[i, j] = ar[i] * P[0, j] + (P[i+1, j] if i+1 < r else 0)
            let p_row0 = &self.p[..r];
            for i in 0..(r - 1) {
                let ari = self.ar_pad[i];
                let p_next_row = &self.p[(i + 1) * r..(i + 2) * r];
                let dst = &mut self.tmp[i * r..(i + 1) * r];
                if ari == 0.0 {
                    dst.copy_from_slice(p_next_row);
                } else {
                    for j in 0..r {
                        dst[j] = ari * p_row0[j] + p_next_row[j];
                    }
                }
            }
            {
                let ar_last = self.ar_pad[r - 1];
                let dst = &mut self.tmp[(r - 1) * r..r * r];
                if ar_last == 0.0 {
                    dst.fill(0.0);
                } else {
                    for j in 0..r {
                        dst[j] = ar_last * p_row0[j];
                    }
                }
            }

            // Step 2: P[i, j] = tmp[i, 0] * ar[j] + (tmp[i, j+1] if j+1 < r else 0) (upper triangle)
            for i in 0..r {
                let tmp_row = &self.tmp[i * r..(i + 1) * r];
                let t0 = tmp_row[0];
                let p_row = &mut self.p[i * r..(i + 1) * r];
                for j in i..(r - 1) {
                    p_row[j] = t0 * self.ar_pad[j] + tmp_row[j + 1];
                }
                p_row[r - 1] = t0 * self.ar_pad[r - 1];
            }

            // Step 3: Add sparse R * R^T to upper triangle
            for (idx_a, &(ri, rvi)) in self.r_nz.iter().enumerate() {
                for &(rj, rvj) in &self.r_nz[idx_a..] {
                    self.p[ri * r + rj] += rvi * rvj;
                }
            }

            // Mirror upper triangle to lower triangle
            for i in 0..r {
                for j in (i + 1)..r {
                    self.p[j * r + i] = self.p[i * r + j];
                }
            }
        }

        if n_eff == 0 {
            return (0.0, 1.0);
        }
        let nf = n_eff as f64;
        let sigma2 = sum_v2_over_f / nf;
        if sigma2 <= 0.0 || !sigma2.is_finite() {
            return (f64::NEG_INFINITY, f64::NAN);
        }
        let llf = -0.5 * (nf * (LN_2PI + sigma2.ln() + 1.0) + sum_log_f);
        (llf, sigma2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kalman::{KalmanWorkspace, sarimax_loglike_with_workspace};
    use crate::sarima::{SarimaOrder, SarimaStateSpace, Trend};

    #[test]
    fn companion_kalman_matches_general_kalman_to_machine_precision() {
        let w: Vec<f64> = (0..120)
            .map(|t| {
                let tf = t as f64;
                (tf * 0.25).sin() + 0.3 * (tf * 0.7).cos() + ((t * 13) % 7) as f64 * 0.1
            })
            .collect();

        let ar = [0.45, -0.2];
        let ma = [0.3];
        let sar = [0.35];
        let sma = [-0.25];
        let s = 12;

        let order = SarimaOrder::new((2, 0, 1), (1, 0, 1, s)).unwrap();
        let ss =
            SarimaStateSpace::build_full(order, &ar, &ma, &sar, &sma, 1.0, true, true, Trend::None, &[])
                .unwrap();
        let mut gen_ws = KalmanWorkspace::new(order.k_states());
        let (ll_gen, s2_gen) = sarimax_loglike_with_workspace(&w, None, &ss, true, &mut gen_ws);

        let mut comp_ws = CompanionWorkspace::new(order.k_states());
        let (ll_comp, s2_comp) = comp_ws.loglike_concentrated(&w, &ar, &ma, &sar, &sma, s);

        assert!(
            (ll_gen - ll_comp).abs() < 1e-11,
            "ll mismatch: gen={ll_gen}, comp={ll_comp}"
        );
        assert!(
            (s2_gen - s2_comp).abs() < 1e-11,
            "s2 mismatch: gen={s2_gen}, comp={s2_comp}"
        );
    }
}
