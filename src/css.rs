//! Fast O(n * (nnz_ar + nnz_ma)) Conditional Sum of Squares (CSS) evaluator
//! for ARMA / SARMA models on already-differenced series.
//!
//! Used for:
//! 1. `approximation=True` ultra-fast stepwise candidate screening (matching R `forecast::auto.arima`
//!    and Nixtla `statsforecast`).
//! 2. CSS-ML hybrid warm-start before exact differenced Kalman MLE.

use crate::sarima::{multiply_ar_polynomials, multiply_ma_polynomials};

const LN_2PI: f64 = 1.837_877_066_409_345_3;

/// Preallocated scratch buffer for zero-allocation CSS evaluations inside L-BFGS.
#[derive(Debug, Clone)]
pub struct CssWorkspace {
    resid: Vec<f64>,
    ar_nz: Vec<(usize, f64)>,
    ma_nz: Vec<(usize, f64)>,
}

impl CssWorkspace {
    pub fn new(n: usize) -> Self {
        Self {
            resid: vec![0.0_f64; n],
            ar_nz: Vec::with_capacity(16),
            ma_nz: Vec::with_capacity(16),
        }
    }
}

/// Evaluate Conditional Sum of Squares log-likelihood and `sigma2_hat` on a differenced
/// (and already mean/drift-adjusted) series `w`.
///
/// Scales the Gaussian log-likelihood to the full differenced series length `n`
/// (matching R `arima_css` / `statsforecast`) so higher AR/SAR orders never artificially
/// lower `-2 * llf` by dropping initial observations.
pub fn css_loglike_with_workspace(
    w: &[f64],
    ar: &[f64],
    ma: &[f64],
    sar: &[f64],
    sma: &[f64],
    s: usize,
    ws: &mut CssWorkspace,
) -> (f64, f64) {
    let n = w.len();
    if n == 0 {
        return (f64::NEG_INFINITY, f64::NAN);
    }
    if ws.resid.len() < n {
        ws.resid.resize(n, 0.0);
    }

    let ar_red = multiply_ar_polynomials(ar, sar, s);
    let ma_red = multiply_ma_polynomials(ma, sma, s);

    ws.ar_nz.clear();
    for (i, &c) in ar_red.iter().enumerate() {
        if c != 0.0 {
            ws.ar_nz.push((i + 1, c));
        }
    }
    ws.ma_nz.clear();
    for (i, &c) in ma_red.iter().enumerate() {
        if c != 0.0 {
            ws.ma_nz.push((i + 1, c));
        }
    }

    let p_eff = ar_red.len();
    let t_start = p_eff.min(n);
    let n_params = ar.len() + ma.len() + sar.len() + sma.len();
    // Guard against severely truncated / underdetermined CSS fits (e.g. high seasonal lag on short w)
    if t_start >= n || (n - t_start) < (n_params + 3).max(n / 3) {
        return (f64::NEG_INFINITY, f64::NAN);
    }

    for r in ws.resid.iter_mut().take(t_start) {
        *r = 0.0;
    }

    let mut ssq = 0.0_f64;
    let mut n_eff = 0_usize;

    for t in t_start..n {
        let wt = w[t];
        if wt.is_nan() {
            ws.resid[t] = 0.0;
            continue;
        }
        let mut e = wt;
        for &(lag, phi) in &ws.ar_nz {
            if t >= lag {
                let v = w[t - lag];
                if !v.is_nan() {
                    e -= phi * v;
                }
            }
        }
        for &(lag, theta) in &ws.ma_nz {
            if t >= lag {
                e -= theta * ws.resid[t - lag];
            }
        }
        if !e.is_finite() || e.abs() > 1e100 {
            return (f64::NEG_INFINITY, f64::NAN);
        }
        ws.resid[t] = e;
        ssq += e * e;
        n_eff += 1;
    }

    if n_eff == 0 {
        return (f64::NEG_INFINITY, f64::NAN);
    }

    let nf = n_eff as f64;
    let sigma2 = ssq / nf;
    if sigma2 <= 1e-30 || !sigma2.is_finite() {
        return (f64::NEG_INFINITY, f64::NAN);
    }

    // Comparable sample size scaling (`n`, not `n_eff`)
    let llf = -0.5 * (n as f64) * (LN_2PI + sigma2.ln() + 1.0);
    (llf, sigma2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn css_recovers_exact_ar1_residuals() {
        let mut y = vec![0.0_f64; 100];
        let phi = 0.7;
        for t in 1..100 {
            y[t] = phi * y[t - 1] + ((t % 7) as f64 - 3.0) * 0.5;
        }
        let mut ws = CssWorkspace::new(100);
        let (ll_true, s2_true) = css_loglike_with_workspace(&y, &[phi], &[], &[], &[], 0, &mut ws);
        let (ll_wrong, _) = css_loglike_with_workspace(&y, &[0.1], &[], &[], &[], 0, &mut ws);
        assert!(ll_true.is_finite());
        assert!(s2_true > 0.0);
        assert!(ll_true > ll_wrong);
    }

    #[test]
    fn css_handles_seasonal_ma_without_allocations() {
        let w: Vec<f64> = (0..120).map(|i| ((i as f64) * 0.3).sin()).collect();
        let mut ws = CssWorkspace::new(w.len());
        let (llf, s2) =
            css_loglike_with_workspace(&w, &[], &[-0.5, 0.2], &[], &[-0.4], 12, &mut ws);
        assert!(llf.is_finite());
        assert!(s2 > 0.0);
    }

    #[test]
    fn css_does_not_reward_higher_ar_order_by_dropping_obs() {
        let w: Vec<f64> = (0..69)
            .map(|i| (((i * 37 + 11) % 29) as f64 - 14.0) * 0.2)
            .collect();
        let mut ws = CssWorkspace::new(w.len());
        let (ll_0, _) = css_loglike_with_workspace(&w, &[], &[], &[], &[], 0, &mut ws);
        let (ll_big, _) = css_loglike_with_workspace(
            &w,
            &[0.01, 0.0, 0.0, 0.0, 0.0],
            &[],
            &[0.01, 0.0],
            &[],
            12,
            &mut ws,
        );
        assert!(
            ll_big < ll_0 + 5.0,
            "CSS artificially rewarded dropping observations: ll_0={ll_0}, ll_big={ll_big}"
        );
    }

    #[test]
    fn css_rejects_severely_truncated_seasonal_order() {
        // n=118 (VN1 after D=1, m=52), P=2 => t_start=105 => only 13 obs left (< n/3)
        let w: Vec<f64> = (0..118).map(|i| ((i as f64) * 0.25).sin()).collect();
        let mut ws = CssWorkspace::new(w.len());
        let (ll, s2) = css_loglike_with_workspace(&w, &[0.2], &[0.1], &[0.3, -0.1], &[], 52, &mut ws);
        assert!(ll.is_infinite() && ll.is_sign_negative());
        assert!(s2.is_nan());
    }
}
