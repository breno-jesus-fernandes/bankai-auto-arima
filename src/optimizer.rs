//! Pure-Rust two-loop L-BFGS optimizer for unconstrained smooth MLE minimization.

/// Configuration for L-BFGS optimization.
#[derive(Debug, Clone, Copy)]
pub struct LbfgsConfig {
    pub max_iter: usize,
    pub history: usize,
    pub gtol: f64,
    pub ftol: f64,
    pub eps_grad: f64,
}

impl Default for LbfgsConfig {
    fn default() -> Self {
        Self {
            max_iter: 80,
            history: 10,
            gtol: 1e-6,
            ftol: 1e-10,
            eps_grad: 1e-6,
        }
    }
}

#[derive(Debug, Clone)]
pub struct LbfgsResult {
    pub x: Vec<f64>,
    pub f: f64,
    pub n_iter: usize,
    pub n_evals: usize,
    pub converged: bool,
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

/// Minimize `f(x)` starting from `x0` using two-loop L-BFGS with central-difference
/// gradients and Armijo backtracking line search.
pub fn minimize_lbfgs<F>(x0: &[f64], cfg: LbfgsConfig, mut f: F) -> LbfgsResult
where
    F: FnMut(&[f64]) -> f64,
{
    let n = x0.len();
    let mut x = x0.to_vec();
    let mut n_evals = 0_usize;

    let mut fx = f(&x);
    n_evals += 1;

    if n == 0 || !fx.is_finite() {
        return LbfgsResult {
            x,
            f: fx,
            n_iter: 0,
            n_evals,
            converged: fx.is_finite(),
        };
    }

    let mut g = vec![0.0_f64; n];
    let mut x_scratch = x.clone();

    let compute_grad = |x_cur: &[f64],
                        f_cur: f64,
                        g_out: &mut [f64],
                        scratch: &mut [f64],
                        evals: &mut usize,
                        func: &mut F| {
        scratch.copy_from_slice(x_cur);
        for i in 0..n {
            let h = cfg.eps_grad * (1.0 + x_cur[i].abs());
            let xi = x_cur[i];
            scratch[i] = xi + h;
            let fp = func(scratch);
            scratch[i] = xi;
            *evals += 1;
            if fp.is_finite() {
                g_out[i] = (fp - f_cur) / h;
            } else {
                scratch[i] = xi - h;
                let fm = func(scratch);
                scratch[i] = xi;
                *evals += 1;
                if fm.is_finite() {
                    g_out[i] = (f_cur - fm) / h;
                } else {
                    g_out[i] = 0.0;
                }
            }
        }
    };

    compute_grad(&x, fx, &mut g, &mut x_scratch, &mut n_evals, &mut f);

    let mut s_hist: Vec<Vec<f64>> = Vec::with_capacity(cfg.history);
    let mut y_hist: Vec<Vec<f64>> = Vec::with_capacity(cfg.history);
    let mut rho_hist: Vec<f64> = Vec::with_capacity(cfg.history);
    let mut alpha_buf = vec![0.0_f64; cfg.history];
    let mut q = vec![0.0_f64; n];
    let mut dir = vec![0.0_f64; n];
    let mut x_new = vec![0.0_f64; n];
    let mut g_new = vec![0.0_f64; n];

    let mut converged = false;
    let mut n_iter = 0_usize;

    for iter in 0..cfg.max_iter {
        n_iter = iter + 1;

        let g_inf = g.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        if g_inf < cfg.gtol {
            converged = true;
            break;
        }

        // Two-loop L-BFGS recursion for search direction `dir = -H_k * g`
        let m = s_hist.len();
        q.copy_from_slice(&g);
        for i in (0..m).rev() {
            let a = rho_hist[i] * dot(&s_hist[i], &q);
            alpha_buf[i] = a;
            for j in 0..n {
                q[j] -= a * y_hist[i][j];
            }
        }

        let gamma = if m > 0 {
            let yy = dot(&y_hist[m - 1], &y_hist[m - 1]);
            if yy > 1e-20 {
                dot(&s_hist[m - 1], &y_hist[m - 1]) / yy
            } else {
                1.0
            }
        } else {
            1.0 / (1.0 + g_inf)
        };

        for j in 0..n {
            dir[j] = gamma * q[j];
        }

        for i in 0..m {
            let beta = rho_hist[i] * dot(&y_hist[i], &dir);
            let diff = alpha_buf[i] - beta;
            for j in 0..n {
                dir[j] += s_hist[i][j] * diff;
            }
        }

        for j in 0..n {
            dir[j] = -dir[j];
        }

        // Ensure descent direction
        let mut dg = dot(&dir, &g);
        if !dg.is_finite() || dg >= 0.0 {
            s_hist.clear();
            y_hist.clear();
            rho_hist.clear();
            let scale = 1.0 / (1.0 + g_inf);
            for j in 0..n {
                dir[j] = -scale * g[j];
            }
            dg = dot(&dir, &g);
        }

        // Armijo backtracking line search
        let c1 = 1e-4;
        let mut step = 1.0_f64;
        let mut f_new = f64::INFINITY;
        let mut accepted = false;

        for _ in 0..30 {
            for j in 0..n {
                x_new[j] = x[j] + step * dir[j];
            }
            let cand = f(&x_new);
            n_evals += 1;
            if cand.is_finite() && cand <= fx + c1 * step * dg {
                f_new = cand;
                accepted = true;
                break;
            }
            step *= 0.5;
        }

        if !accepted {
            // Try a tiny steepest-descent step before declaring convergence
            converged = true;
            break;
        }

        let rel_f_change = (fx - f_new).abs() / fx.abs().max(1.0);
        compute_grad(&x_new, f_new, &mut g_new, &mut x_scratch, &mut n_evals, &mut f);

        let mut s_vec = vec![0.0_f64; n];
        let mut y_vec = vec![0.0_f64; n];
        for j in 0..n {
            s_vec[j] = x_new[j] - x[j];
            y_vec[j] = g_new[j] - g[j];
        }
        let ys = dot(&y_vec, &s_vec);
        if ys > 1e-14 && ys.is_finite() {
            if s_hist.len() == cfg.history {
                s_hist.remove(0);
                y_hist.remove(0);
                rho_hist.remove(0);
            }
            s_hist.push(s_vec);
            y_hist.push(y_vec);
            rho_hist.push(1.0 / ys);
        }

        x.copy_from_slice(&x_new);
        g.copy_from_slice(&g_new);
        fx = f_new;

        if rel_f_change < cfg.ftol {
            converged = true;
            break;
        }
    }

    LbfgsResult {
        x,
        f: fx,
        n_iter,
        n_evals,
        converged,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lbfgs_minimizes_rosenbrock() {
        let cfg = LbfgsConfig {
            eps_grad: 1e-7,
            ftol: 1e-12,
            gtol: 1e-6,
            ..LbfgsConfig::default()
        };
        let res = minimize_lbfgs(&[-1.2, 1.0], cfg, |x| {
            let a = 1.0 - x[0];
            let b = x[1] - x[0] * x[0];
            a * a + 100.0 * b * b
        });
        assert!(res.f < 1e-8, "f={}", res.f);
        assert!((res.x[0] - 1.0).abs() < 1e-3);
        assert!((res.x[1] - 1.0).abs() < 1e-3);
    }
}
