//! Pure-Rust small-matrix linear algebra (no LAPACK).
//!
//! Provides Householder QR OLS, Gaussian elimination with partial pivoting,
//! symmetric Jacobi eigenvalues, and discrete Lyapunov equation solving.

use std::f64::consts::PI;

#[derive(Debug, Clone)]
pub struct OlsResult {
    pub params: Vec<f64>,
    pub residuals: Vec<f64>,
    pub ssr: f64,
    pub bse: Vec<f64>,
    pub tvalues: Vec<f64>,
    pub nobs: usize,
    pub k_params: usize,
}

impl OlsResult {
    /// Gaussian log-likelihood as computed by `statsmodels.regression.linear_model.OLS`.
    pub fn llf(&self) -> f64 {
        let n = self.nobs as f64;
        if self.ssr <= 0.0 || n <= 0.0 {
            return f64::INFINITY;
        }
        -0.5 * n * ((2.0 * PI).ln() + (self.ssr / n).ln() + 1.0)
    }

    pub fn aic(&self) -> f64 {
        -2.0 * self.llf() + 2.0 * (self.k_params as f64)
    }

    pub fn bic(&self) -> f64 {
        -2.0 * self.llf() + (self.nobs as f64).ln() * (self.k_params as f64)
    }

    pub fn aicc(&self) -> f64 {
        let n = self.nobs as f64;
        let k = self.k_params as f64;
        let denom = n - k - 1.0;
        if denom <= 0.0 {
            f64::INFINITY
        } else {
            self.aic() + (2.0 * k * (k + 1.0)) / denom
        }
    }
}

/// Fit OLS `y = X * beta + e` using Householder QR decomposition.
///
/// `x` is stored in row-major order with shape `(n, p)`.
/// Returns `None` if `n <= p` or `R` is numerically singular.
pub fn ols_qr(x: &[f64], y: &[f64], n: usize, p: usize) -> Option<OlsResult> {
    if n == 0 || p == 0 || n < p || x.len() != n * p || y.len() != n {
        return None;
    }

    // Store column-major copy for cache-friendly Householder reflections
    let mut a = vec![0.0_f64; n * p];
    for r in 0..n {
        for c in 0..p {
            a[c * n + r] = x[r * p + c];
        }
    }
    let mut qty = y.to_vec();

    // Householder QR in-place
    for k in 0..p {
        let mut norm_sq = 0.0_f64;
        for r in k..n {
            let v = a[k * n + r];
            norm_sq += v * v;
        }
        let norm = norm_sq.sqrt();
        if norm < 1e-14 || !norm.is_finite() {
            return None;
        }
        let x0 = a[k * n + k];
        let alpha = if x0 >= 0.0 { -norm } else { norm };
        let v0 = x0 - alpha;

        // v = [v0, a[k+1..n, k]], normalized by beta = 2 / ||v||^2
        let mut v_norm_sq = v0 * v0;
        for r in (k + 1)..n {
            let vr = a[k * n + r];
            v_norm_sq += vr * vr;
        }
        if v_norm_sq <= 0.0 {
            return None;
        }
        let beta = 2.0 / v_norm_sq;

        // Apply reflection to column k (known result)
        a[k * n + k] = alpha;

        // Apply reflection to remaining columns j in (k+1)..p
        for j in (k + 1)..p {
            let mut dot = v0 * a[j * n + k];
            for r in (k + 1)..n {
                dot += a[k * n + r] * a[j * n + r];
            }
            let scale = beta * dot;
            a[j * n + k] -= scale * v0;
            for r in (k + 1)..n {
                a[j * n + r] -= scale * a[k * n + r];
            }
        }

        // Apply reflection to qty
        let mut dot_y = v0 * qty[k];
        for r in (k + 1)..n {
            dot_y += a[k * n + r] * qty[r];
        }
        let scale_y = beta * dot_y;
        qty[k] -= scale_y * v0;
        for r in (k + 1)..n {
            qty[r] -= scale_y * a[k * n + r];
        }
    }

    // Back-substitution on upper triangular R (stored in upper p x p of `a`)
    let mut params = vec![0.0_f64; p];
    for i in (0..p).rev() {
        let diag = a[i * n + i];
        if diag.abs() < 1e-12 {
            return None;
        }
        let mut sum = qty[i];
        for j in (i + 1)..p {
            sum -= a[j * n + i] * params[j];
        }
        params[i] = sum / diag;
    }

    // Residuals & SSR
    let mut residuals = vec![0.0_f64; n];
    let mut ssr = 0.0_f64;
    for r in 0..n {
        let mut pred = 0.0_f64;
        for c in 0..p {
            pred += x[r * p + c] * params[c];
        }
        let e = y[r] - pred;
        residuals[r] = e;
        ssr += e * e;
    }

    // Standard errors via R^{-1}: cov(beta) = sigma^2 * R^{-1} * (R^{-1})^T
    let df_resid = if n > p { (n - p) as f64 } else { 1.0 };
    let sigma2 = ssr / df_resid;

    // Invert upper triangular R (column-by-column)
    let mut r_inv = vec![0.0_f64; p * p]; // row-major
    for col in 0..p {
        for row in (0..=col).rev() {
            let mut sum = if row == col { 1.0 } else { 0.0 };
            for k in (row + 1)..=col {
                sum -= a[k * n + row] * r_inv[k * p + col];
            }
            r_inv[row * p + col] = sum / a[row * n + row];
        }
    }

    let mut bse = vec![0.0_f64; p];
    let mut tvalues = vec![0.0_f64; p];
    for i in 0..p {
        let mut diag_xtx_inv = 0.0_f64;
        for k in i..p {
            let v = r_inv[i * p + k];
            diag_xtx_inv += v * v;
        }
        let se = (sigma2 * diag_xtx_inv).max(0.0).sqrt();
        bse[i] = se;
        tvalues[i] = if se > 0.0 {
            params[i] / se
        } else {
            f64::NAN
        };
    }

    Some(OlsResult {
        params,
        residuals,
        ssr,
        bse,
        tvalues,
        nobs: n,
        k_params: p,
    })
}

/// Solve dense linear system `A x = b` via Gaussian elimination with partial pivoting.
/// `a` is row-major `n x n`, `b` has length `n`.
pub fn solve_linear(a: &[f64], b: &[f64], n: usize) -> Option<Vec<f64>> {
    if n == 0 || a.len() != n * n || b.len() != n {
        return None;
    }
    let mut mat = a.to_vec();
    let mut rhs = b.to_vec();

    for col in 0..n {
        // Partial pivot
        let mut pivot_row = col;
        let mut max_abs = mat[col * n + col].abs();
        for row in (col + 1)..n {
            let v = mat[row * n + col].abs();
            if v > max_abs {
                max_abs = v;
                pivot_row = row;
            }
        }
        if max_abs < 1e-14 || !max_abs.is_finite() {
            return None;
        }
        if pivot_row != col {
            for j in col..n {
                mat.swap(col * n + j, pivot_row * n + j);
            }
            rhs.swap(col, pivot_row);
        }

        let pivot = mat[col * n + col];
        for row in (col + 1)..n {
            let factor = mat[row * n + col] / pivot;
            if factor != 0.0 {
                mat[row * n + col] = 0.0;
                for j in (col + 1)..n {
                    mat[row * n + j] -= factor * mat[col * n + j];
                }
                rhs[row] -= factor * rhs[col];
            }
        }
    }

    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut sum = rhs[i];
        for j in (i + 1)..n {
            sum -= mat[i * n + j] * x[j];
        }
        x[i] = sum / mat[i * n + i];
    }
    Some(x)
}

/// Invert an `n x n` row-major matrix via Gaussian elimination with partial pivoting.
pub fn invert_matrix(a: &[f64], n: usize) -> Option<Vec<f64>> {
    if n == 0 || a.len() != n * n {
        return None;
    }
    let mut inv = vec![0.0_f64; n * n];
    let mut e = vec![0.0_f64; n];
    for col in 0..n {
        e.fill(0.0);
        e[col] = 1.0;
        let x = solve_linear(a, &e, n)?;
        for row in 0..n {
            inv[row * n + col] = x[row];
        }
    }
    Some(inv)
}

/// Compute the smallest absolute eigenvalue of a real symmetric `n x n` matrix
/// using cyclic Jacobi rotations. Used for singular-value rank checks without LAPACK.
pub fn min_abs_eigenvalue_symmetric(a: &[f64], n: usize) -> f64 {
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return a[0].abs();
    }
    let mut m = a.to_vec();
    let max_sweeps = 50;
    for _ in 0..max_sweeps {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = m[p * n + q];
                if apq.abs() > max_off {
                    max_off = apq.abs();
                }
                if apq.abs() > 1e-15 {
                    let app = m[p * n + p];
                    let aqq = m[q * n + q];
                    let tau = (aqq - app) / (2.0 * apq);
                    let t = if tau >= 0.0 {
                        1.0 / (tau + (1.0 + tau * tau).sqrt())
                    } else {
                        -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                    };
                    let c = 1.0 / (1.0 + t * t).sqrt();
                    let s = t * c;

                    m[p * n + p] = app - t * apq;
                    m[q * n + q] = aqq + t * apq;
                    m[p * n + q] = 0.0;
                    m[q * n + p] = 0.0;

                    for r in 0..n {
                        if r != p && r != q {
                            let arp = m[r * n + p];
                            let arq = m[r * n + q];
                            let nrp = c * arp - s * arq;
                            let nrq = s * arp + c * arq;
                            m[r * n + p] = nrp;
                            m[p * n + r] = nrp;
                            m[r * n + q] = nrq;
                            m[q * n + r] = nrq;
                        }
                    }
                }
            }
        }
        if max_off < 1e-14 {
            break;
        }
    }
    let mut min_val = f64::INFINITY;
    for i in 0..n {
        let v = m[i * n + i].abs();
        if v < min_val {
            min_val = v;
        }
    }
    min_val
}

/// Solve the discrete Lyapunov equation `P = T * P * T^T + Q` for small/medium `r x r`
/// stationary matrices using the doubling algorithm (converges quadratically in ~10-15 steps).
pub fn solve_discrete_lyapunov(t_mat: &[f64], q_mat: &[f64], r: usize) -> Option<Vec<f64>> {
    if r == 0 || t_mat.len() != r * r || q_mat.len() != r * r {
        return None;
    }
    let mut a = t_mat.to_vec();
    let mut p = q_mat.to_vec();
    let mut a_next = vec![0.0_f64; r * r];
    let mut tmp = vec![0.0_f64; r * r];
    let mut p_next = vec![0.0_f64; r * r];

    for _ in 0..64 {
        // tmp = A * P using cache-friendly (i, k, j) order + sparse zero-skip
        tmp.fill(0.0);
        for i in 0..r {
            let a_row = &a[i * r..(i + 1) * r];
            let tmp_row = &mut tmp[i * r..(i + 1) * r];
            for k in 0..r {
                let aik = a_row[k];
                if aik == 0.0 {
                    continue;
                }
                let p_row = &p[k * r..(k + 1) * r];
                for j in 0..r {
                    tmp_row[j] += aik * p_row[j];
                }
            }
        }
        // p_next = P + tmp * A^T (symmetric: compute upper triangle & mirror, row-major dot products)
        let mut max_delta = 0.0_f64;
        for i in 0..r {
            let tmp_row = &tmp[i * r..(i + 1) * r];
            for j in i..r {
                let aj_row = &a[j * r..(j + 1) * r];
                let mut s = 0.0;
                for k in 0..r {
                    s += tmp_row[k] * aj_row[k];
                }
                if s.abs() > max_delta {
                    max_delta = s.abs();
                }
                let val = p[i * r + j] + s;
                p_next[i * r + j] = val;
                p_next[j * r + i] = val;
            }
        }
        std::mem::swap(&mut p, &mut p_next);

        if !max_delta.is_finite() {
            return None;
        }
        if max_delta < 1e-15 {
            return Some(p);
        }

        // a_next = A * A using cache-friendly (i, k, j) order + sparse zero-skip
        a_next.fill(0.0);
        for i in 0..r {
            let a_row = &a[i * r..(i + 1) * r];
            let dst_row = &mut a_next[i * r..(i + 1) * r];
            for k in 0..r {
                let aik = a_row[k];
                if aik == 0.0 {
                    continue;
                }
                let ak_row = &a[k * r..(k + 1) * r];
                for j in 0..r {
                    dst_row[j] += aik * ak_row[j];
                }
            }
        }
        std::mem::swap(&mut a, &mut a_next);
    }

    Some(p)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ols_qr_recovers_exact_linear_coefficients() {
        // y = 2.0 + 3.0 * x
        let x = [1.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0, 4.0];
        let y = [2.0, 5.0, 8.0, 11.0, 14.0];
        let res = ols_qr(&x, &y, 5, 2).unwrap();
        assert!((res.params[0] - 2.0).abs() < 1e-12);
        assert!((res.params[1] - 3.0).abs() < 1e-12);
        assert!(res.ssr < 1e-24);
    }

    #[test]
    fn discrete_lyapunov_matches_ar1_variance() {
        // P = phi^2 * P + sigma^2 => P = sigma^2 / (1 - phi^2)
        let phi = 0.6_f64;
        let sigma2 = 2.5_f64;
        let p = solve_discrete_lyapunov(&[phi], &[sigma2], 1).unwrap();
        let expected = sigma2 / (1.0 - phi * phi);
        assert!((p[0] - expected).abs() < 1e-13);

        // 2x2 companion matrix Lyapunov check: P = T P T^T + Q
        let t = [0.5, 1.0, -0.2, 0.0];
        let q = [1.0, 0.0, 0.0, 0.0];
        let p2 = solve_discrete_lyapunov(&t, &q, 2).unwrap();
        // Verify P - T P T^T == Q
        let tp = [
            t[0] * p2[0] + t[1] * p2[2],
            t[0] * p2[1] + t[1] * p2[3],
            t[2] * p2[0] + t[3] * p2[2],
            t[2] * p2[1] + t[3] * p2[3],
        ];
        let tpt = [
            tp[0] * t[0] + tp[1] * t[1],
            tp[0] * t[2] + tp[1] * t[3],
            tp[2] * t[0] + tp[3] * t[1],
            tp[2] * t[2] + tp[3] * t[3],
        ];
        for i in 0..4 {
            assert!((p2[i] - tpt[i] - q[i]).abs() < 1e-11);
        }
        assert!(solve_discrete_lyapunov(&[], &[], 0).is_none());
        assert!(solve_discrete_lyapunov(&[2.0], &[1.0], 1).is_none());
    }

    #[test]
    fn ols_qr_criteria_and_singular_inputs() {
        let x = [1.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0, 4.0, 1.0, 5.0];
        let y = [2.1, 4.9, 8.2, 10.8, 14.1, 16.9];
        let res = ols_qr(&x, &y, 6, 2).unwrap();
        assert!(res.llf().is_finite());
        assert!(res.aic().is_finite());
        assert!(res.bic().is_finite());
        assert!(res.aicc() > res.aic());
        // Exact-fit SSR == 0 returns +inf llf and n <= p+1 gives +inf aicc
        let mut exact = ols_qr(&[1.0, 0.0, 1.0, 1.0], &[1.0, 2.0], 2, 2).unwrap();
        assert!(exact.aicc().is_infinite());
        exact.ssr = 0.0;
        assert!(exact.llf().is_infinite());
        // Invalid shapes / rank-deficient design
        assert!(ols_qr(&[], &[], 0, 0).is_none());
        assert!(ols_qr(&[1.0, 1.0, 1.0, 1.0], &[1.0, 2.0], 2, 2).is_none());
    }

    #[test]
    fn solve_linear_and_invert_matrix_handle_pivoting_and_singularity() {
        // Requires row pivoting (a[0,0] == 0)
        let a = [0.0, 2.0, 1.0, 1.0, -2.0, -3.0, -1.0, 1.0, 2.0];
        let b = [-8.0, 0.0, 3.0];
        let x = solve_linear(&a, &b, 3).unwrap();
        assert!((x[0] - (-4.0)).abs() < 1e-12);
        assert!((x[1] - (-5.0)).abs() < 1e-12);
        assert!((x[2] - 2.0).abs() < 1e-12);

        let inv = invert_matrix(&a, 3).unwrap();
        // Verify A * inv == I
        for i in 0..3 {
            for j in 0..3 {
                let mut dot = 0.0;
                for k in 0..3 {
                    dot += a[i * 3 + k] * inv[k * 3 + j];
                }
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((dot - expected).abs() < 1e-12);
            }
        }

        // Singular / invalid inputs
        assert!(solve_linear(&[], &[], 0).is_none());
        assert!(solve_linear(&[1.0, 2.0, 2.0, 4.0], &[1.0, 2.0], 2).is_none());
        assert!(invert_matrix(&[], 0).is_none());
        assert!(invert_matrix(&[1.0, 2.0, 2.0, 4.0], 2).is_none());
    }

    #[test]
    fn min_abs_eigenvalue_symmetric_recovers_exact_spectrum() {
        assert_eq!(min_abs_eigenvalue_symmetric(&[], 0), 0.0);
        assert_eq!(min_abs_eigenvalue_symmetric(&[-3.5], 1), 3.5);
        // Symmetric 3x3 with eigenvalues 1, 2, 5
        // [[3, 1, 0], [1, 3, 0], [0, 0, 1]] -> eigenvalues 1, 2, 4
        let m = [3.0, 1.0, 0.0, 1.0, 3.0, 0.0, 0.0, 0.0, 1.0];
        assert!((min_abs_eigenvalue_symmetric(&m, 3) - 1.0).abs() < 1e-12);
        // Singular rank-1 symmetric matrix -> min |eig| == 0
        let singular = [1.0, 2.0, 2.0, 4.0];
        assert!(min_abs_eigenvalue_symmetric(&singular, 2) < 1e-12);
    }
}
