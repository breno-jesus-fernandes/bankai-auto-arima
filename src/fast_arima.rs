//! Fast R-style `forecast::auto.arima` / Nixtla `statsforecast` engine in pure Rust:
//! - Differenced r-state Gardner-Harvey-Phillips sparse Kalman filter (r = max(p + sP, q + sQ + 1))
//! - O(n * (nnz_ar + nnz_ma)) CSS fast approximation & CSS-ML warm start
//! - Exact undifferenced point forecasts & analytical psi-weight prediction intervals
//! - Stepwise & grid search matching R `forecast::auto.arima` (`ic="aicc"` default, `nmodels=94`)

use std::collections::HashSet;

use rayon::prelude::*;

use crate::companion_kalman::CompanionWorkspace;
use crate::css::{CssWorkspace, css_loglike_with_workspace};
use crate::kalman::{kalman_filter_full, kalman_forecast};
use crate::optimizer::{LbfgsConfig, minimize_lbfgs};
use crate::sarima::{
    SarimaError, SarimaOrder, SarimaStateSpace, Trend, multiply_ar_polynomials,
    multiply_ma_polynomials,
};
use crate::stationarity::{diff, ndiffs, nsdiffs};
use crate::transforms::{box_cox, constrain_ar, constrain_ma, has_safe_roots, inv_box_cox, normal_ppf};

const LN_2PI: f64 = 1.837_877_066_409_345_3;
/// Minimum root modulus for AR/SAR polynomials (protects Lyapunov and forecast stability).
const AR_MIN_ROOT: f64 = 1.01;
/// Minimum root modulus for MA/SMA polynomials (matches R `forecast::auto.arima`'s 1.001;
/// invertible MA roots near 1.0 are forecast-stable and required on d=2 series to cancel
/// over-differencing instead of collapsing to ARIMA(0, 2, 0)).
const MA_MIN_ROOT: f64 = 1.001;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FastIc {
    Aic,
    Aicc,
    Bic,
}

impl FastIc {
    pub fn parse(s: &str) -> Result<Self, SarimaError> {
        match s.to_lowercase().as_str() {
            "aic" => Ok(Self::Aic),
            "aicc" => Ok(Self::Aicc),
            "bic" => Ok(Self::Bic),
            other => Err(SarimaError::InvalidOrder(format!(
                "unsupported ic '{other}'; expected 'aic', 'aicc', or 'bic'"
            ))),
        }
    }
}

/// Estimation method for fixed-order ARIMA (`ARIMA` / `fit_arima_fixed`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EstimationMethod {
    /// CSS warm-start followed by exact differenced r-state Kalman MLE (R `method = "CSS-ML"`).
    CssMl,
    /// Pure exact differenced r-state Kalman MLE initialized from zero (R `method = "ML"`).
    Ml,
    /// Conditional Sum of Squares only (R `method = "CSS"`).
    Css,
}

impl EstimationMethod {
    pub fn parse(s: &str) -> Result<Self, SarimaError> {
        match s.to_lowercase().as_str() {
            "css-ml" => Ok(Self::CssMl),
            "ml" => Ok(Self::Ml),
            "css" => Ok(Self::Css),
            other => Err(SarimaError::InvalidOrder(format!(
                "unsupported method '{other}'; expected 'CSS-ML', 'ML', or 'CSS'"
            ))),
        }
    }
}

/// Canonical R `forecast::auto.arima` approximation rule: use CSS screening when `n > 150 || m > 12`.
#[inline]
pub fn default_approximation(n: usize, m: usize) -> bool {
    n > 150 || m > 12
}

#[derive(Debug, Clone)]
pub struct FastAutoArimaConfig {
    pub d: Option<usize>,
    pub sd: Option<usize>,
    pub max_p: usize,
    pub max_q: usize,
    pub max_sp: usize,
    pub max_sq: usize,
    pub max_order: usize,
    pub max_d: usize,
    pub max_sd: usize,
    pub start_p: usize,
    pub start_q: usize,
    pub start_sp: usize,
    pub start_sq: usize,
    pub stationary: bool,
    pub seasonal: bool,
    pub ic: FastIc,
    pub stepwise: bool,
    pub nmodels: usize,
    pub approximation: Option<bool>,
    pub truncate: Option<usize>,
    pub test: String,
    pub seasonal_test: String,
    pub allowdrift: bool,
    pub allowmean: bool,
    pub blambda: Option<f64>,
    pub biasadj: bool,
    pub season_length: usize,
    pub max_iter: usize,
}

impl Default for FastAutoArimaConfig {
    fn default() -> Self {
        Self {
            d: None,
            sd: None,
            max_p: 5,
            max_q: 5,
            max_sp: 2,
            max_sq: 2,
            max_order: 5,
            max_d: 2,
            max_sd: 1,
            start_p: 2,
            start_q: 2,
            start_sp: 1,
            start_sq: 1,
            stationary: false,
            seasonal: true,
            ic: FastIc::Aicc,
            stepwise: true,
            nmodels: 94,
            approximation: None,
            truncate: None,
            test: "kpss".to_string(),
            seasonal_test: "seas".to_string(),
            allowdrift: true,
            allowmean: true,
            blambda: None,
            biasadj: false,
            season_length: 1,
            max_iter: 50,
        }
    }
}

#[derive(Debug, Clone)]
pub struct FastArimaModel {
    pub order: (usize, usize, usize),
    pub seasonal_order: (usize, usize, usize, usize),
    pub ar: Vec<f64>,
    pub ma: Vec<f64>,
    pub sar: Vec<f64>,
    pub sma: Vec<f64>,
    pub constant: f64,
    pub has_constant: bool,
    pub sigma2: f64,
    pub llf: f64,
    pub aic: f64,
    pub aicc: f64,
    pub bic: f64,
    pub blambda: Option<f64>,
    pub biasadj: bool,
    /// Number of candidate models evaluated during model selection (1 for fixed-order fits).
    pub n_models_evaluated: usize,
    /// Original (or Box-Cox transformed) series tail needed for undifferencing forecasts.
    pub y_work: Vec<f64>,
    /// Final r-state Kalman mean and covariance on the differenced series.
    pub final_a: Vec<f64>,
    pub final_p: Vec<f64>,
    /// In-sample fitted values on the original scale.
    pub fitted: Vec<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Spec {
    p: usize,
    q: usize,
    sp: usize,
    sq: usize,
    has_const: bool,
}

#[inline]
fn compute_ics(llf: f64, n_eff: usize, k_params: usize) -> (f64, f64, f64) {
    let nf = n_eff as f64;
    let kf = k_params as f64;
    let aic = -2.0 * llf + 2.0 * kf;
    let bic = -2.0 * llf + kf * nf.max(1.0).ln();
    let aicc = if nf - kf - 1.0 > 0.0 {
        aic + (2.0 * kf * (kf + 1.0)) / (nf - kf - 1.0)
    } else {
        f64::INFINITY
    };
    (aic, aicc, bic)
}

#[inline]
fn select_ic(ic: FastIc, aic: f64, aicc: f64, bic: f64) -> f64 {
    match ic {
        FastIc::Aic => aic,
        FastIc::Aicc => aicc,
        FastIc::Bic => bic,
    }
}

/// Difference `y` by `sd` seasonal differences of lag `s`, then `d` regular differences.
fn difference_series(y: &[f64], d: usize, sd: usize, s: usize) -> Vec<f64> {
    let mut cur = y.to_vec();
    if sd > 0 && s >= 2 {
        cur = diff(&cur, s, sd);
    }
    if d > 0 {
        cur = diff(&cur, 1, d);
    }
    cur
}

/// Invert `d` regular differences and `sd` seasonal differences on `w_fc` using `y_hist`.
fn undifference_forecast(y_hist: &[f64], w_fc: &[f64], d: usize, sd: usize, s: usize) -> Vec<f64> {
    let h = w_fc.len();
    if d == 0 && (sd == 0 || s < 2) {
        return w_fc.to_vec();
    }

    // Build intermediate differenced history levels so we can invert in exact reverse order:
    // Level 0: y_hist
    // Level 1..=sd: seasonal differences
    // Level sd+1..=sd+d: regular differences
    let mut levels: Vec<Vec<f64>> = Vec::with_capacity(sd + d + 1);
    levels.push(y_hist.to_vec());
    for _ in 0..sd {
        let prev = levels.last().unwrap();
        levels.push(diff(prev, s, 1));
    }
    for _ in 0..d {
        let prev = levels.last().unwrap();
        levels.push(diff(prev, 1, 1));
    }

    let mut cur_fc = w_fc.to_vec();

    // Invert regular differences (from deepest back to sd)
    for lvl in (sd..(sd + d)).rev() {
        let hist = &levels[lvl];
        let mut next = Vec::with_capacity(h);
        let mut prev_val = *hist.last().unwrap_or(&0.0);
        for &dw in &cur_fc {
            prev_val += dw;
            next.push(prev_val);
        }
        cur_fc = next;
    }

    // Invert seasonal differences (from sd-1 back to 0)
    for lvl in (0..sd).rev() {
        let hist = &levels[lvl];
        let n_h = hist.len();
        let mut next = Vec::with_capacity(h);
        for step in 0..h {
            let base = if step < s {
                if n_h >= s - step {
                    hist[n_h - (s - step)]
                } else {
                    0.0
                }
            } else {
                next[step - s]
            };
            next.push(base + cur_fc[step]);
        }
        cur_fc = next;
    }

    cur_fc
}

/// Compute exact undifferenced psi-weights `psi[0..h]` where
/// `psi(L) = theta(L) * Theta(L^s) / (phi(L) * Phi(L^s) * (1 - L)^d * (1 - L^s)^D)`.
pub fn compute_psi_weights(
    ar: &[f64],
    ma: &[f64],
    sar: &[f64],
    sma: &[f64],
    d: usize,
    sd: usize,
    s: usize,
    h: usize,
) -> Vec<f64> {
    if h == 0 {
        return Vec::new();
    }
    let ar_red = multiply_ar_polynomials(ar, sar, s);
    let ma_red = multiply_ma_polynomials(ma, sma, s);

    // Denominator polynomial: poly_den[0] = 1, poly_den[k] = -ar_red[k-1]
    let mut den = Vec::with_capacity(ar_red.len() + 1);
    den.push(1.0);
    for &c in &ar_red {
        den.push(-c);
    }
    // Multiply by (1 - L)^d
    for _ in 0..d {
        let mut next = vec![0.0; den.len() + 1];
        for (i, &v) in den.iter().enumerate() {
            next[i] += v;
            next[i + 1] -= v;
        }
        den = next;
    }
    // Multiply by (1 - L^s)^sd
    if sd > 0 && s >= 2 {
        for _ in 0..sd {
            let mut next = vec![0.0; den.len() + s];
            for (i, &v) in den.iter().enumerate() {
                next[i] += v;
                next[i + s] -= v;
            }
            den = next;
        }
    }

    // Combined AR+Diff coefficients a_i = -den[i] for i >= 1
    let a: Vec<f64> = den[1..].iter().map(|&v| -v).collect();

    let mut psi = vec![0.0_f64; h];
    psi[0] = 1.0;
    for k in 1..h {
        let mut val = if k <= ma_red.len() {
            ma_red[k - 1]
        } else {
            0.0
        };
        let lim = k.min(a.len());
        for i in 0..lim {
            val += a[i] * psi[k - 1 - i];
        }
        psi[k] = val;
    }
    psi
}

/// Fast candidate fit on an already-differenced series `w` using either CSS only (`css_only=true`)
/// or CSS warm-start + exact r-state concentrated Kalman MLE (`css_only=false`).
#[allow(clippy::too_many_arguments)]
fn fit_differenced_candidate(
    y_work: &[f64],
    w: &[f64],
    d: usize,
    sd: usize,
    s: usize,
    spec: Spec,
    method: EstimationMethod,
    max_iter: usize,
    blambda: Option<f64>,
    biasadj: bool,
    compute_full_state: bool,
    check_roots: bool,
) -> Option<FastArimaModel> {
    let n_w = w.len();
    if n_w < 3 {
        return None;
    }

    let mut sum_w = 0.0_f64;
    let mut cnt_w = 0_usize;
    for &v in w {
        if !v.is_nan() {
            sum_w += v;
            cnt_w += 1;
        }
    }
    if cnt_w == 0 {
        return None;
    }
    let mean_w = if spec.has_const {
        sum_w / (cnt_w as f64)
    } else {
        0.0
    };
    let var_w = if spec.has_const {
        w.iter()
            .copied()
            .filter(|v| !v.is_nan())
            .map(|v| (v - mean_w) * (v - mean_w))
            .sum::<f64>()
            / (cnt_w as f64)
    } else {
        1.0
    };
    let scale_w = var_w.sqrt().max(1e-6);

    let mut w_adj: Vec<f64> = if spec.has_const {
        w.iter().map(|&v| v - mean_w).collect()
    } else {
        w.to_vec()
    };

    let n_arma = spec.p + spec.q + spec.sp + spec.sq;
    let s_eff = if spec.sp > 0 || spec.sq > 0 || sd > 0 {
        s
    } else {
        0
    };
    let k_params = n_arma + usize::from(spec.has_const) + 1;

    // Closed-form fast path for pure white noise / random walk (p=q=P=Q=0)
    if n_arma == 0 {
        let mut ssq = 0.0_f64;
        let mut cnt = 0_usize;
        for &v in &w_adj {
            if !v.is_nan() {
                ssq += v * v;
                cnt += 1;
            }
        }
        if cnt == 0 {
            return None;
        }
        let sigma2 = (ssq / (cnt as f64)).max(1e-12);
        let llf = -0.5 * (cnt as f64) * (LN_2PI + sigma2.ln() + 1.0);
        let (aic, aicc, bic) = compute_ics(llf, cnt, k_params);

        let fitted = if compute_full_state {
            reconstruct_in_sample_fitted(y_work, &vec![mean_w; n_w], d, sd, s_eff)
        } else {
            Vec::new()
        };
        let dof = cnt.saturating_sub(usize::from(spec.has_const)).max(1);
        let sigma2_unbiased = (ssq / (dof as f64)).max(1e-12);

        return Some(FastArimaModel {
            order: (0, d, 0),
            seasonal_order: (0, sd, 0, s_eff),
            ar: Vec::new(),
            ma: Vec::new(),
            sar: Vec::new(),
            sma: Vec::new(),
            constant: mean_w,
            has_constant: spec.has_const,
            sigma2: if compute_full_state { sigma2_unbiased } else { sigma2 },
            llf,
            aic,
            aicc,
            bic,
            blambda,
            biasadj,
            n_models_evaluated: 1,
            y_work: if compute_full_state {
                y_work.to_vec()
            } else {
                Vec::new()
            },
            final_a: vec![0.0],
            final_p: vec![if compute_full_state { sigma2_unbiased } else { sigma2 }],
            fitted,
        });
    }

    let unpack = |u: &[f64]| -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, f64) {
        let mut off = 0;
        let ar = constrain_ar(&u[off..off + spec.p]);
        off += spec.p;
        let ma = constrain_ma(&u[off..off + spec.q]);
        off += spec.q;
        let sar = constrain_ar(&u[off..off + spec.sp]);
        off += spec.sp;
        let sma = constrain_ma(&u[off..off + spec.sq]);
        off += spec.sq;
        let c_val = if spec.has_const {
            mean_w + u[off] * scale_w
        } else {
            0.0
        };
        (ar, ma, sar, sma, c_val)
    };

    // Stage 1: Ultra-fast O(n * (nnz_ar + nnz_ma)) CSS optimization (skipped for pure ML).
    let n_opt = n_arma + usize::from(spec.has_const);
    let x0 = vec![0.0_f64; n_opt];
    let n_scale = (n_w.max(1)) as f64;
    let css_start_x = if matches!(method, EstimationMethod::Css | EstimationMethod::CssMl) {
        let mut css_ws = CssWorkspace::new(n_w);
        let css_cfg = LbfgsConfig {
            max_iter: max_iter.min(35),
            gtol: 1e-5,
            ftol: 1e-8,
            eps_grad: 1e-6,
            history: 8,
        };

        let css_res = minimize_lbfgs(&x0, css_cfg, |u| {
            let (ar, ma, sar, sma, c_val) = unpack(u);
            if spec.has_const {
                for (dst, &src) in w_adj.iter_mut().zip(w.iter()) {
                    *dst = src - c_val;
                }
            }
            let (llf, _) =
                css_loglike_with_workspace(&w_adj, &ar, &ma, &sar, &sma, s_eff, &mut css_ws);
            if llf.is_finite() {
                -llf / n_scale
            } else {
                f64::INFINITY
            }
        });

        if method == EstimationMethod::Css {
            let (ar, ma, sar, sma, c_val) = unpack(&css_res.x);
            if check_roots
                && (!has_safe_roots(&ar, true, AR_MIN_ROOT)
                    || !has_safe_roots(&ma, false, MA_MIN_ROOT)
                    || !has_safe_roots(&sar, true, AR_MIN_ROOT)
                    || !has_safe_roots(&sma, false, MA_MIN_ROOT))
            {
                return None;
            }
            if spec.has_const {
                for (dst, &src) in w_adj.iter_mut().zip(w.iter()) {
                    *dst = src - c_val;
                }
            }
            let (llf, sigma2_raw) =
                css_loglike_with_workspace(&w_adj, &ar, &ma, &sar, &sma, s_eff, &mut css_ws);
            if !llf.is_finite() || !sigma2_raw.is_finite() {
                return None;
            }
            let (aic, aicc, bic) = compute_ics(llf, n_w, k_params);
            if !compute_full_state {
                return Some(FastArimaModel {
                    order: (spec.p, d, spec.q),
                    seasonal_order: (spec.sp, sd, spec.sq, s_eff),
                    ar,
                    ma,
                    sar,
                    sma,
                    constant: c_val,
                    has_constant: spec.has_const,
                    sigma2: sigma2_raw,
                    llf,
                    aic,
                    aicc,
                    bic,
                    blambda,
                    biasadj,
                    n_models_evaluated: 1,
                    y_work: Vec::new(),
                    final_a: Vec::new(),
                    final_p: Vec::new(),
                    fitted: Vec::new(),
                });
            }
            // Build Kalman state at the CSS parameters so predict() & fitted_values() work seamlessly.
            let arma_order =
                SarimaOrder::new((spec.p, 0, spec.q), (spec.sp, 0, spec.sq, s_eff)).ok()?;
            let ss_unit = SarimaStateSpace::build_full(
                arma_order,
                &ar,
                &ma,
                &sar,
                &sma,
                1.0,
                true,
                true,
                Trend::None,
                &[],
            )
            .ok()?;
            let filt = kalman_filter_full(&w_adj, None, &ss_unit, true).ok()?;
            let dof = n_w.saturating_sub(n_arma + usize::from(spec.has_const)).max(1);
            let sigma2 = ((sigma2_raw * (n_w as f64)) / (dof as f64)).max(1e-12);
            let final_p: Vec<f64> = filt.final_p.iter().map(|&v| v * sigma2).collect();
            let w_pred: Vec<f64> = filt.predicted_mean.iter().map(|&v| v + c_val).collect();
            let fitted = reconstruct_in_sample_fitted(y_work, &w_pred, d, sd, s_eff);
            return Some(FastArimaModel {
                order: (spec.p, d, spec.q),
                seasonal_order: (spec.sp, sd, spec.sq, s_eff),
                ar,
                ma,
                sar,
                sma,
                constant: c_val,
                has_constant: spec.has_const,
                sigma2,
                llf,
                aic,
                aicc,
                bic,
                blambda,
                biasadj,
                n_models_evaluated: 1,
                y_work: y_work.to_vec(),
                final_a: filt.final_a,
                final_p,
                fitted,
            });
        }
        css_res.x
    } else {
        // Pure ML starts directly from zero without CSS warm-start.
        x0
    };

    // Stage 2: Exact r-state differenced concentrated Companion Kalman MLE.
    // Zero per-evaluation heap allocations inside the L-BFGS loop (jointly optimizing constant/drift).
    let arma_order = SarimaOrder::new((spec.p, 0, spec.q), (spec.sp, 0, spec.sq, s_eff)).ok()?;
    let mut comp_ws = CompanionWorkspace::new(arma_order.k_states());

    let ml_cfg = LbfgsConfig {
        max_iter: if method == EstimationMethod::Ml {
            max_iter.max(60)
        } else {
            max_iter.min(40)
        },
        gtol: 1e-5,
        ftol: 1e-9,
        eps_grad: 1e-6,
        history: 8,
    };

    let ml_res = minimize_lbfgs(&css_start_x, ml_cfg, |u| {
        let (ar, ma, sar, sma, c_val) = unpack(u);
        if spec.has_const {
            for (dst, &src) in w_adj.iter_mut().zip(w.iter()) {
                *dst = src - c_val;
            }
        }
        let (llf, _) = comp_ws.loglike_concentrated(&w_adj, &ar, &ma, &sar, &sma, s_eff);
        if llf.is_finite() {
            -llf / n_scale
        } else {
            f64::INFINITY
        }
    });

    let (ar, ma, sar, sma, constant) = unpack(&ml_res.x);

    if check_roots
        && (!has_safe_roots(&ar, true, AR_MIN_ROOT)
            || !has_safe_roots(&ma, false, MA_MIN_ROOT)
            || !has_safe_roots(&sar, true, AR_MIN_ROOT)
            || !has_safe_roots(&sma, false, MA_MIN_ROOT))
    {
        return None;
    }

    if spec.has_const {
        for (dst, &src) in w_adj.iter_mut().zip(w.iter()) {
            *dst = src - constant;
        }
    }

    if !compute_full_state {
        let (llf, sigma2) = comp_ws.loglike_concentrated(&w_adj, &ar, &ma, &sar, &sma, s_eff);
        if !llf.is_finite() || !sigma2.is_finite() {
            return None;
        }
        let (aic, aicc, bic) = compute_ics(llf, n_w, k_params);
        return Some(FastArimaModel {
            order: (spec.p, d, spec.q),
            seasonal_order: (spec.sp, sd, spec.sq, s_eff),
            ar,
            ma,
            sar,
            sma,
            constant,
            has_constant: spec.has_const,
            sigma2,
            llf,
            aic,
            aicc,
            bic,
            blambda,
            biasadj,
            n_models_evaluated: 1,
            y_work: Vec::new(),
            final_a: Vec::new(),
            final_p: Vec::new(),
            fitted: Vec::new(),
        });
    }

    let ss_unit = SarimaStateSpace::build_full(
        arma_order,
        &ar,
        &ma,
        &sar,
        &sma,
        1.0,
        true,
        true,
        Trend::None,
        &[],
    )
    .ok()?;

    let filt = kalman_filter_full(&w_adj, None, &ss_unit, true).ok()?;
    let n_eff = filt.nobs_effective;
    let dof = n_eff.saturating_sub(n_arma + usize::from(spec.has_const)).max(1);
    let sigma2 = ((filt.sigma2_hat * (n_eff as f64)) / (dof as f64)).max(1e-12);
    let llf = filt.llf;
    let (aic, aicc, bic) = compute_ics(llf, n_eff, k_params);

    // Scale final_p by sigma2
    let final_p: Vec<f64> = filt.final_p.iter().map(|&v| v * sigma2).collect();
    let w_pred: Vec<f64> = filt.predicted_mean.iter().map(|&v| v + constant).collect();
    let fitted = reconstruct_in_sample_fitted(y_work, &w_pred, d, sd, s_eff);

    Some(FastArimaModel {
        order: (spec.p, d, spec.q),
        seasonal_order: (spec.sp, sd, spec.sq, s_eff),
        ar,
        ma,
        sar,
        sma,
        constant,
        has_constant: spec.has_const,
        sigma2,
        llf,
        aic,
        aicc,
        bic,
        blambda,
        biasadj,
        n_models_evaluated: 1,
        y_work: y_work.to_vec(),
        final_a: filt.final_a,
        final_p,
        fitted,
    })
}

/// Reconstruct in-sample fitted values on the `y_work` scale from 1-step-ahead differenced predictions `w_pred`.
fn reconstruct_in_sample_fitted(
    y_work: &[f64],
    w_pred: &[f64],
    d: usize,
    sd: usize,
    s: usize,
) -> Vec<f64> {
    let n = y_work.len();
    let offset = d + sd * s;
    let mut out = y_work.to_vec();
    if offset >= n || w_pred.len() + offset != n {
        return out;
    }
    for t in offset..n {
        let pred_w = w_pred[t - offset];
        let fitted_t = match (d, sd) {
            (0, 0) => pred_w,
            (1, 0) => y_work[t - 1] + pred_w,
            (2, 0) => 2.0 * y_work[t - 1] - y_work[t - 2] + pred_w,
            (0, 1) if s >= 2 => y_work[t - s] + pred_w,
            (1, 1) if s >= 2 => y_work[t - 1] + y_work[t - s] - y_work[t - s - 1] + pred_w,
            _ => y_work[t - 1] + pred_w,
        };
        out[t] = fitted_t;
    }
    out
}

impl FastArimaModel {
    /// Forecast `h` steps ahead with optional prediction intervals `levels` (e.g. `[80.0, 95.0]`).
    /// Returns `(means, intervals)` where `intervals` has shape `h x (2 * levels.len())` flattened row-major
    /// with `[lo_lvl0, hi_lvl0, lo_lvl1, hi_lvl1, ...]`.
    pub fn predict(&self, h: usize, levels: &[f64]) -> (Vec<f64>, Vec<f64>) {
        if h == 0 {
            return (Vec::new(), Vec::new());
        }
        let (p, d, q) = self.order;
        let (sp, sd, sq, s) = self.seasonal_order;
        let s_eff = if sp > 0 || sq > 0 || sd > 0 { s } else { 0 };

        let w_fc = if p + q + sp + sq == 0 {
            vec![self.constant; h]
        } else {
            let arma_order = SarimaOrder::new((p, 0, q), (sp, 0, sq, s_eff)).unwrap();
            let ss = SarimaStateSpace::build_full(
                arma_order,
                &self.ar,
                &self.ma,
                &self.sar,
                &self.sma,
                self.sigma2,
                false,
                true,
                Trend::None,
                &[],
            )
            .unwrap();
            let (w_adj_fc, _) =
                kalman_forecast(&ss, &self.final_a, &self.final_p, self.y_work.len(), h, None);
            w_adj_fc.into_iter().map(|v| v + self.constant).collect()
        };

        let y_fc_work = undifference_forecast(&self.y_work, &w_fc, d, sd, s_eff);

        // Analytical multi-step forecast variances via undifferenced psi-weights
        let psi = compute_psi_weights(&self.ar, &self.ma, &self.sar, &self.sma, d, sd, s_eff, h);
        let mut vars = Vec::with_capacity(h);
        let mut cum_psi2 = 0.0_f64;
        for &pk in &psi {
            cum_psi2 += pk * pk;
            vars.push((self.sigma2 * cum_psi2).max(0.0));
        }

        let n_lvl = levels.len();
        let z_vals: Vec<f64> = levels
            .iter()
            .map(|&lvl| normal_ppf(0.5 + lvl / 200.0))
            .collect();

        let mut means = Vec::with_capacity(h);
        let mut intervals = Vec::with_capacity(h * 2 * n_lvl);

        for step in 0..h {
            let m_raw = y_fc_work[step];
            let v_raw = vars[step];
            let sd_step = v_raw.sqrt();

            let mean_out = match self.blambda {
                Some(lam) => inv_box_cox(m_raw, lam, if self.biasadj { Some(v_raw) } else { None }),
                None => m_raw,
            };
            means.push(mean_out);

            for &z in &z_vals {
                let lo_raw = m_raw - z * sd_step;
                let hi_raw = m_raw + z * sd_step;
                let (lo, hi) = match self.blambda {
                    Some(lam) => (inv_box_cox(lo_raw, lam, None), inv_box_cox(hi_raw, lam, None)),
                    None => (lo_raw, hi_raw),
                };
                intervals.push(lo);
                intervals.push(hi);
            }
        }

        (means, intervals)
    }
}

/// Fit `AutoARIMA` on a single series using R `forecast::auto.arima` / `statsforecast` logic.
/// If `parallel_candidates` is true, evaluates stepwise/grid neighbor batches in parallel via Rayon.
pub fn fit_auto_arima_single(
    y: &[f64],
    cfg: &FastAutoArimaConfig,
    parallel_candidates: bool,
) -> Result<FastArimaModel, SarimaError> {
    if y.is_empty() {
        return Err(SarimaError::EmptySeries);
    }

    // Trim leading and trailing NaNs (matching R forecast::auto.arima & Nixtla statsforecast)
    let first_valid = match y.iter().position(|v| !v.is_nan()) {
        Some(idx) => idx,
        None => return Err(SarimaError::EmptySeries),
    };
    let last_valid = y.iter().rposition(|v| !v.is_nan()).unwrap_or(first_valid);
    let y_trimmed = &y[first_valid..=last_valid];

    // Optional truncation for very long series (matches statsforecast `truncate`)
    let y_sliced = match cfg.truncate {
        Some(tr) if tr > 0 && tr < y_trimmed.len() => &y_trimmed[y_trimmed.len() - tr..],
        _ => y_trimmed,
    };

    // Handle constant or very short series gracefully (matches statsforecast)
    let first = y_sliced[0];
    let is_const = y_sliced.iter().all(|&v| (v - first).abs() < 1e-12);
    if is_const || y_sliced.len() < 4 {
        let mean = y_sliced.iter().sum::<f64>() / (y_sliced.len() as f64);
        let n = y_sliced.len();
        return Ok(FastArimaModel {
            order: (0, 0, 0),
            seasonal_order: (0, 0, 0, 0),
            ar: Vec::new(),
            ma: Vec::new(),
            sar: Vec::new(),
            sma: Vec::new(),
            constant: mean,
            has_constant: true,
            sigma2: 1e-12,
            llf: 0.0,
            aic: 2.0,
            aicc: 2.0,
            bic: 2.0,
            blambda: None,
            biasadj: false,
            n_models_evaluated: 1,
            y_work: y_sliced.to_vec(),
            final_a: vec![0.0],
            final_p: vec![1e-12],
            fitted: vec![mean; n],
        });
    }

    let y_work = match cfg.blambda {
        Some(lam) => box_cox(y_sliced, lam),
        None => y_sliced.to_vec(),
    };

    let n = y_work.len();
    let m = if cfg.seasonal && cfg.season_length >= 2 && n >= 2 * cfg.season_length {
        cfg.season_length
    } else {
        1
    };
    let is_seasonal = m >= 2;

    // 1. Determine D and d
    let (d, sd) = if cfg.stationary {
        (0, 0)
    } else {
        let sd_val = match cfg.sd {
            Some(v) => v,
            None if is_seasonal => nsdiffs(&y_work, m, cfg.max_sd, &cfg.seasonal_test).unwrap_or(0),
            None => 0,
        };
        let y_for_d = if sd_val > 0 && is_seasonal {
            diff(&y_work, m, sd_val)
        } else {
            y_work.clone()
        };
        let d_val = match cfg.d {
            Some(v) => v,
            None => ndiffs(&y_for_d, 0.05, &cfg.test, cfg.max_d).unwrap_or(0),
        };
        (d_val, sd_val)
    };

    // Guard against over-differencing short series
    let (d, sd) = if d + sd * m + 4 >= n {
        (d.min(1), 0)
    } else {
        (d, sd)
    };

    let s = if is_seasonal { m } else { 0 };
    let w = difference_series(&y_work, d, sd, s);

    // Determine whether constant/drift is allowed (exact R forecast::auto.arima rule)
    let allow_const = match d + sd {
        0 => cfg.allowmean,
        1 => cfg.allowdrift,
        _ => false,
    };

    // Fast-path for constant differenced series (matches R forecast::auto.arima / statsforecast)
    if let Some(&w0) = w.first() {
        if w.iter().all(|&v| (v - w0).abs() < 1e-12) {
            return fit_differenced_candidate(
                &y_work,
                &w,
                d,
                sd,
                s,
                Spec {
                    p: 0,
                    q: 0,
                    sp: 0,
                    sq: 0,
                    has_const: allow_const,
                },
                EstimationMethod::CssMl,
                cfg.max_iter,
                cfg.blambda,
                cfg.biasadj,
                true,
                true,
            )
            .ok_or_else(|| {
                SarimaError::NumericalFailure("failed to fit constant differenced series".to_string())
            });
        }
    }

    // Canonical R forecast::auto.arima approximation rule: CSS screening when n > 150 || m > 12,
    // followed by exact r-state Kalman MLE refit on the top candidates.
    let approx = cfg.approximation.unwrap_or(default_approximation(n, m));

    // Clamp orders identically to R forecast::auto.arima & Nixtla statsforecast:
    // max_p, max_q <= floor(n / 3) (and <= m - 1 when seasonal),
    // max_P, max_Q <= floor(n / (3 * m))
    let mut max_p = cfg.max_p.min(w.len() / 3);
    let mut max_q = cfg.max_q.min(w.len() / 3);
    if is_seasonal {
        if max_p > 0 {
            max_p = max_p.min(m - 1);
        }
        if max_q > 0 {
            max_q = max_q.min(m - 1);
        }
    }
    let max_seasonal_cap = if is_seasonal { n / (3 * m) } else { 0 };
    let max_sp = if is_seasonal { cfg.max_sp.min(max_seasonal_cap) } else { 0 };
    let max_sq = if is_seasonal { cfg.max_sq.min(max_seasonal_cap) } else { 0 };

    let eval_method = if approx {
        EstimationMethod::Css
    } else {
        EstimationMethod::CssMl
    };
    let eval_one = |spec: Spec| -> Option<(Spec, FastArimaModel, f64)> {
        let model = fit_differenced_candidate(
            &y_work,
            &w,
            d,
            sd,
            s,
            spec,
            eval_method,
            cfg.max_iter,
            cfg.blambda,
            cfg.biasadj,
            false,
            true,
        )?;
        let score = select_ic(cfg.ic, model.aic, model.aicc, model.bic);
        if score.is_finite() {
            Some((spec, model, score))
        } else {
            None
        }
    };

    let eval_batch = |cands: &[Spec]| -> Vec<Option<(Spec, FastArimaModel, f64)>> {
        if parallel_candidates && cands.len() > 1 {
            cands.par_iter().map(|&sp| eval_one(sp)).collect()
        } else {
            cands.iter().map(|&sp| eval_one(sp)).collect()
        }
    };

    let mut best_spec: Option<(Spec, f64)> = None;
    let mut all_scored: Vec<(Spec, f64)> = Vec::new();
    let total_evaluated: usize;

    if !cfg.stepwise {
        let mut grid = Vec::new();
        for p in 0..=max_p {
            for q in 0..=max_q {
                for sp in 0..=max_sp {
                    for sq in 0..=max_sq {
                        if p + q + sp + sq <= cfg.max_order {
                            grid.push(Spec {
                                p,
                                q,
                                sp,
                                sq,
                                has_const: allow_const,
                            });
                        }
                    }
                }
            }
        }
        total_evaluated = grid.len();
        for (spec, _, score) in eval_batch(&grid).into_iter().flatten() {
            all_scored.push((spec, score));
            match best_spec {
                None => best_spec = Some((spec, score)),
                Some((_, bs)) if score < bs => best_spec = Some((spec, score)),
                _ => {}
            }
        }
    } else {
        // R forecast::auto.arima / statsforecast stepwise search
        let mut visited: HashSet<Spec> = HashSet::new();
        let mut evaluated = 0_usize;

        let p0 = cfg.start_p.min(max_p);
        let q0 = cfg.start_q.min(max_q);
        let sp0 = if is_seasonal { cfg.start_sp.min(max_sp) } else { 0 };
        let sq0 = if is_seasonal { cfg.start_sq.min(max_sq) } else { 0 };

        let mut initial = Vec::new();
        let seeds = [
            Spec { p: p0, q: q0, sp: sp0, sq: sq0, has_const: allow_const },
            Spec { p: 0, q: 0, sp: 0, sq: 0, has_const: allow_const },
            Spec {
                p: 1.min(max_p),
                q: 0,
                sp: if is_seasonal { 1.min(max_sp) } else { 0 },
                sq: 0,
                has_const: allow_const,
            },
            Spec {
                p: 0,
                q: 1.min(max_q),
                sp: 0,
                sq: if is_seasonal { 1.min(max_sq) } else { 0 },
                has_const: allow_const,
            },
            Spec { p: 0, q: 0, sp: 0, sq: 0, has_const: false },
        ];
        for sp in seeds {
            if visited.insert(sp) {
                initial.push(sp);
            }
        }
        evaluated += initial.len();
        for (spec, _, score) in eval_batch(&initial).into_iter().flatten() {
            all_scored.push((spec, score));
            match best_spec {
                None => best_spec = Some((spec, score)),
                Some((_, bs)) if score < bs => best_spec = Some((spec, score)),
                _ => {}
            }
        }

        while let Some((cur, cur_score)) = best_spec {
            if evaluated >= cfg.nmodels {
                break;
            }
            let mut neighbors = Vec::with_capacity(18);
            let mut push = |sp: Spec| {
                if sp.p <= max_p
                    && sp.q <= max_q
                    && sp.sp <= max_sp
                    && sp.sq <= max_sq
                    && !visited.contains(&sp)
                    && !neighbors.contains(&sp)
                {
                    neighbors.push(sp);
                }
            };

            if is_seasonal {
                if cur.sp > 0 {
                    push(Spec { sp: cur.sp - 1, ..cur });
                }
                if cur.sq > 0 {
                    push(Spec { sq: cur.sq - 1, ..cur });
                }
                push(Spec { sp: cur.sp + 1, ..cur });
                push(Spec { sq: cur.sq + 1, ..cur });
                if cur.sp > 0 && cur.sq > 0 {
                    push(Spec { sp: cur.sp - 1, sq: cur.sq - 1, ..cur });
                }
                if cur.sp > 0 {
                    push(Spec { sp: cur.sp - 1, sq: cur.sq + 1, ..cur });
                }
                if cur.sq > 0 {
                    push(Spec { sp: cur.sp + 1, sq: cur.sq - 1, ..cur });
                }
                push(Spec { sp: cur.sp + 1, sq: cur.sq + 1, ..cur });
            }

            if cur.p > 0 {
                push(Spec { p: cur.p - 1, ..cur });
            }
            if cur.q > 0 {
                push(Spec { q: cur.q - 1, ..cur });
            }
            push(Spec { p: cur.p + 1, ..cur });
            push(Spec { q: cur.q + 1, ..cur });
            if cur.p > 0 && cur.q > 0 {
                push(Spec { p: cur.p - 1, q: cur.q - 1, ..cur });
            }
            if cur.p > 0 {
                push(Spec { p: cur.p - 1, q: cur.q + 1, ..cur });
            }
            if cur.q > 0 {
                push(Spec { p: cur.p + 1, q: cur.q - 1, ..cur });
            }
            push(Spec { p: cur.p + 1, q: cur.q + 1, ..cur });

            if allow_const {
                push(Spec {
                    has_const: !cur.has_const,
                    ..cur
                });
            }

            if neighbors.is_empty() {
                break;
            }

            let mut improved = false;
            let mut next_best = cur_score;
            let mut next_spec = cur;
            if parallel_candidates {
                // Evaluate canonical neighbors in parallel, then apply exact first-improvement
                // selection in canonical order so AutoARIMA.fit(n_jobs=-1) is bit-identical to
                // StatsForecast(n_jobs=-1).fit(df).
                let remaining = cfg.nmodels.saturating_sub(evaluated);
                neighbors.truncate(remaining);
                let batch_results = eval_batch(&neighbors);
                for (&sp, res) in neighbors.iter().zip(batch_results.into_iter()) {
                    visited.insert(sp);
                    evaluated += 1;
                    if let Some((spec, _, score)) = res {
                        all_scored.push((spec, score));
                        if score < next_best {
                            next_best = score;
                            next_spec = spec;
                            improved = true;
                            break;
                        }
                    }
                }
            } else {
                // Exact R forecast::auto.arima / statsforecast first-improvement stepwise order:
                // mark visited only when evaluated and jump immediately on the first improvement!
                for &sp in &neighbors {
                    if evaluated >= cfg.nmodels {
                        break;
                    }
                    visited.insert(sp);
                    evaluated += 1;
                    if let Some((spec, _, score)) = eval_one(sp) {
                        all_scored.push((spec, score));
                        if score < next_best {
                            next_best = score;
                            next_spec = spec;
                            improved = true;
                            break;
                        }
                    }
                }
            }
            if improved {
                best_spec = Some((next_spec, next_best));
            } else {
                break;
            }
        }
        total_evaluated = evaluated;
    }

    let baseline_spec = Spec {
        p: 0,
        q: 0,
        sp: 0,
        sq: 0,
        has_const: allow_const,
    };

    if approx {
        // Refit top CSS candidates + white-noise/random-walk baseline with exact Kalman MLE
        // and select by true exact MLE IC so CSS approximation artifacts can never win.
        all_scored.sort_by(|a, b| a.1.total_cmp(&b.1));
        let mut refit_specs: Vec<Spec> = Vec::with_capacity(4);
        for &(sp, _) in all_scored.iter().take(3) {
            if !refit_specs.contains(&sp) {
                refit_specs.push(sp);
            }
        }
        if !refit_specs.contains(&baseline_spec) {
            refit_specs.push(baseline_spec);
        }

        let mut best_ml: Option<(FastArimaModel, f64)> = None;
        let mut non_baseline_ok = false;
        for sp in &refit_specs {
            if let Some(m_fit) = fit_differenced_candidate(
                &y_work,
                &w,
                d,
                sd,
                s,
                *sp,
                EstimationMethod::CssMl,
                cfg.max_iter.max(50),
                cfg.blambda,
                cfg.biasadj,
                true,
                true,
            ) {
                let ic_val = select_ic(cfg.ic, m_fit.aic, m_fit.aicc, m_fit.bic);
                if ic_val.is_finite() {
                    if *sp != baseline_spec {
                        non_baseline_ok = true;
                    }
                    match &best_ml {
                        None => best_ml = Some((m_fit, ic_val)),
                        Some((_, cur_ic)) if ic_val < *cur_ic => best_ml = Some((m_fit, ic_val)),
                        _ => {}
                    }
                }
            }
        }
        // Safety net: if every non-baseline top-3 CSS candidate failed exact MLE (e.g., MA
        // boundary root on over-differenced series), try the best pure-AR CSS candidate
        // before settling for ARIMA(0, d, 0)(0, D, 0). Zero overhead in the normal path.
        if !non_baseline_ok {
            if let Some(&(ar_sp, _)) = all_scored
                .iter()
                .find(|(sp, _)| sp.q == 0 && sp.sq == 0 && (sp.p > 0 || sp.sp > 0))
            {
                if !refit_specs.contains(&ar_sp) {
                    if let Some(m_fit) = fit_differenced_candidate(
                        &y_work,
                        &w,
                        d,
                        sd,
                        s,
                        ar_sp,
                        EstimationMethod::CssMl,
                        cfg.max_iter.max(50),
                        cfg.blambda,
                        cfg.biasadj,
                        true,
                        true,
                    ) {
                        let ic_val = select_ic(cfg.ic, m_fit.aic, m_fit.aicc, m_fit.bic);
                        if ic_val.is_finite() {
                            match &best_ml {
                                None => best_ml = Some((m_fit, ic_val)),
                                Some((_, cur_ic)) if ic_val < *cur_ic => {
                                    best_ml = Some((m_fit, ic_val))
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
        }
        if let Some((mut model, _)) = best_ml {
            model.n_models_evaluated = total_evaluated;
            return Ok(model);
        }
    }

    let winner = best_spec.map(|(sp, _)| sp).unwrap_or(baseline_spec);

    // Final exact r-state Kalman MLE refit on the winning specification (with full state & fitted values)
    let mut final_model = fit_differenced_candidate(
        &y_work,
        &w,
        d,
        sd,
        s,
        winner,
        EstimationMethod::CssMl,
        cfg.max_iter.max(50),
        cfg.blambda,
        cfg.biasadj,
        true,
        true,
    )
    .or_else(|| {
        // Fallback to pure random walk / mean model if ML fails on degenerate data
        fit_differenced_candidate(
            &y_work,
            &w,
            d,
            sd,
            s,
            baseline_spec,
            EstimationMethod::CssMl,
            cfg.max_iter,
            cfg.blambda,
            cfg.biasadj,
            true,
            true,
        )
    })
    .ok_or_else(|| SarimaError::NumericalFailure("failed to fit AutoARIMA model".to_string()))?;
    final_model.n_models_evaluated = total_evaluated;
    Ok(final_model)
}

/// Fit a fixed-order SARIMA(p, d, q)(P, D, Q)[s] model with explicit `CSS-ML`, pure `ML`, or `CSS`.
#[allow(clippy::too_many_arguments)]
pub fn fit_arima_fixed(
    y: &[f64],
    order: (usize, usize, usize),
    seasonal_order: (usize, usize, usize, usize),
    include_mean: bool,
    include_drift: bool,
    method: EstimationMethod,
    blambda: Option<f64>,
    biasadj: bool,
    max_iter: usize,
) -> Result<FastArimaModel, SarimaError> {
    if y.is_empty() {
        return Err(SarimaError::EmptySeries);
    }
    let first_valid = match y.iter().position(|v| !v.is_nan()) {
        Some(idx) => idx,
        None => return Err(SarimaError::EmptySeries),
    };
    let last_valid = y.iter().rposition(|v| !v.is_nan()).unwrap_or(first_valid);
    let y_trimmed = &y[first_valid..=last_valid];
    if y_trimmed.len() < 4 {
        return Err(SarimaError::InvalidOrder(format!(
            "series too short (n={}); minimum length is 4",
            y_trimmed.len()
        )));
    }

    let (p, d, q) = order;
    let (sp, sd, sq, raw_s) = seasonal_order;
    let s = if sp > 0 || sq > 0 || sd > 0 {
        if raw_s < 2 {
            return Err(SarimaError::InvalidOrder(format!(
                "seasonal_order has non-zero (P={sp}, D={sd}, Q={sq}) but season_length={raw_s} < 2"
            )));
        }
        raw_s
    } else {
        0
    };

    let y_work = match blambda {
        Some(lam) => box_cox(y_trimmed, lam),
        None => y_trimmed.to_vec(),
    };

    let w = difference_series(&y_work, d, sd, s);
    if w.len() < 3 {
        return Err(SarimaError::InvalidOrder(format!(
            "differenced series too short (n_w={}); minimum length is 3",
            w.len()
        )));
    }

    let has_const = match d + sd {
        0 => include_mean,
        1 => include_drift,
        _ => false,
    };

    let spec = Spec {
        p,
        q,
        sp,
        sq,
        has_const,
    };

    let mut model = fit_differenced_candidate(
        &y_work,
        &w,
        d,
        sd,
        s,
        spec,
        method,
        max_iter,
        blambda,
        biasadj,
        true,
        false,
    )
    .ok_or_else(|| {
        SarimaError::NumericalFailure(format!(
            "failed to fit fixed-order ARIMA({p},{d},{q})({sp},{sd},{sq})[{s}]"
        ))
    })?;
    model.n_models_evaluated = 1;
    Ok(model)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn psi_weights_for_random_walk_are_all_ones() {
        let psi = compute_psi_weights(&[], &[], &[], &[], 1, 0, 0, 5);
        assert_eq!(psi, vec![1.0, 1.0, 1.0, 1.0, 1.0]);
    }

    #[test]
    fn psi_weights_for_ar1_are_geometric() {
        let phi = 0.5;
        let psi = compute_psi_weights(&[phi], &[], &[], &[], 0, 0, 0, 4);
        assert!((psi[0] - 1.0).abs() < 1e-15);
        assert!((psi[1] - 0.5).abs() < 1e-15);
        assert!((psi[2] - 0.25).abs() < 1e-15);
        assert!((psi[3] - 0.125).abs() < 1e-15);
    }

    #[test]
    fn undifference_inverts_regular_and_seasonal_differences() {
        let y: Vec<f64> = (0..36)
            .map(|t| 10.0 + 0.5 * (t as f64) + 3.0 * ((t % 12) as f64))
            .collect();
        let w = difference_series(&y, 1, 1, 12);
        let split = 28;
        let w_hist_len = split - 13;
        let rec = undifference_forecast(&y[..split], &w[w_hist_len..], 1, 1, 12);
        for (a, b) in rec.iter().zip(y[split..].iter()) {
            assert!((a - b).abs() < 1e-12, "rec={a}, actual={b}");
        }
    }

    #[test]
    fn fit_auto_arima_single_handles_seasonal_series() {
        let y: Vec<f64> = (0..96)
            .map(|t| {
                let tf = t as f64;
                50.0 + 0.2 * tf + 8.0 * (2.0 * std::f64::consts::PI * tf / 12.0).sin()
                    + ((t * 17) % 11) as f64 * 0.1
            })
            .collect();
        let cfg = FastAutoArimaConfig {
            season_length: 12,
            max_p: 2,
            max_q: 2,
            max_sp: 1,
            max_sq: 1,
            ..FastAutoArimaConfig::default()
        };
        let model = fit_auto_arima_single(&y, &cfg, false).unwrap();
        let (means, intervals) = model.predict(6, &[80.0, 95.0]);
        assert_eq!(means.len(), 6);
        assert_eq!(intervals.len(), 6 * 4);
        for i in 0..6 {
            assert!(intervals[i * 4 + 2] < intervals[i * 4]); // lo-95 < lo-80
            assert!(intervals[i * 4] < means[i]); // lo-80 < mean
            assert!(means[i] < intervals[i * 4 + 1]); // mean < hi-80
            assert!(intervals[i * 4 + 1] < intervals[i * 4 + 3]); // hi-80 < hi-95
        }
        // Zero horizon returns empty vectors cleanly
        let (m0, ci0) = model.predict(0, &[95.0]);
        assert!(m0.is_empty() && ci0.is_empty());
    }

    #[test]
    fn fast_auto_arima_covers_grid_boxcox_ic_stationary_and_edges() {
        assert!(matches!(FastIc::parse("aic"), Ok(FastIc::Aic)));
        assert!(matches!(FastIc::parse("aicc"), Ok(FastIc::Aicc)));
        assert!(matches!(FastIc::parse("bic"), Ok(FastIc::Bic)));
        assert!(FastIc::parse("hqic").is_err());

        // Empty series errors; very short series falls back cleanly to mean model
        let default_cfg = FastAutoArimaConfig::default();
        assert!(fit_auto_arima_single(&[], &default_cfg, false).is_err());
        let short_m = fit_auto_arima_single(&[1.0, 2.0, 3.0], &default_cfg, false).unwrap();
        assert_eq!(short_m.order, (0, 0, 0));

        // Constant series (degenerate fallback)
        let const_y = vec![42.0; 30];
        let cm = fit_auto_arima_single(&const_y, &default_cfg, false).unwrap();
        let (c_fc, _) = cm.predict(3, &[]);
        assert!(c_fc.iter().all(|&v| (v - 42.0).abs() < 1e-6));

        // Grid search + parallel candidates + BIC + stationary + Box-Cox + biasadj + truncate
        let y: Vec<f64> = (0..60)
            .map(|t| 10.0 + 0.1 * (t as f64) + ((t * 13) % 7) as f64 * 0.25)
            .collect();
        let grid_cfg = FastAutoArimaConfig {
            stationary: true,
            seasonal: false,
            stepwise: false,
            ic: FastIc::Bic,
            max_p: 2,
            max_q: 1,
            max_order: 2,
            blambda: Some(0.5),
            biasadj: true,
            truncate: Some(45),
            approximation: Some(false),
            allowmean: true,
            allowdrift: false,
            ..FastAutoArimaConfig::default()
        };
        let gm = fit_auto_arima_single(&y, &grid_cfg, true).unwrap();
        let (g_fc, g_ci) = gm.predict(4, &[80.0]);
        assert_eq!(g_fc.len(), 4);
        assert_eq!(g_ci.len(), 8);
        assert!(g_fc.iter().all(|v| v.is_finite() && *v > 0.0));

        // AIC + lambda=0 (log Box-Cox) without biasadj + explicit d=1
        let aic_cfg = FastAutoArimaConfig {
            d: Some(1),
            seasonal: false,
            ic: FastIc::Aic,
            max_p: 1,
            max_q: 1,
            blambda: Some(0.0),
            biasadj: false,
            allowdrift: true,
            ..FastAutoArimaConfig::default()
        };
        let am = fit_auto_arima_single(&y, &aic_cfg, false).unwrap();
        let (a_fc, _) = am.predict(3, &[]);
        assert!(a_fc.iter().all(|v| v.is_finite() && *v > 0.0));
    }

    #[test]
    fn d2_overdifferenced_long_series_does_not_collapse_to_020() {
        // Long (n=400) I(1) random walk with slight drift and a sharp drop at the last step.
        // When d=2 is selected (as KPSS often does on smooth trending series with n>150),
        // delta^2 y_t has a near-unit invertible MA root (~1.002..1.009) that cancels the
        // extra differencing. Under approx=true, bankai must NOT reject all MA candidates
        // with minroot=1.01 and collapse to ARIMA(0, 2, 0).
        let n = 400_usize;
        let mut y = Vec::with_capacity(n);
        let mut val = 5000.0_f64;
        let mut state = 123456789_u64;
        for t in 0..n {
            // Deterministic LCG noise ~ N(0, 15)
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u1 = (((state >> 11) as f64) / ((1_u64 << 53) as f64)).max(1e-12);
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u2 = ((state >> 11) as f64) / ((1_u64 << 53) as f64);
            let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
            let shock = if t == n - 1 { -250.0 } else { 15.0 * z };
            val += 2.0 + shock;
            y.push(val);
        }

        let cfg = FastAutoArimaConfig {
            d: Some(2),
            sd: Some(0),
            season_length: 12,
            seasonal: true,
            approximation: Some(true),
            stepwise: true,
            ..FastAutoArimaConfig::default()
        };
        let model = fit_auto_arima_single(&y, &cfg, false).unwrap();
        assert_ne!(
            (model.order, model.seasonal_order.0, model.seasonal_order.2),
            ((0, 2, 0), 0, 0),
            "d=2 long series must not collapse to ARIMA(0,2,0); got order={:?}, seas={:?}, aicc={}",
            model.order,
            model.seasonal_order,
            model.aicc
        );
        // Forecast 18 steps ahead should stay near the series level (~5550), NOT plunge by 18 * -250 = -4500!
        let (fc, _) = model.predict(18, &[]);
        let last = *y.last().unwrap();
        assert!(
            (fc[17] - last).abs() < 800.0,
            "d=2 forecast extrapolated linearly like (0,2,0): last={last:.1}, fc[17]={:.1}",
            fc[17]
        );
    }

    #[test]
    fn default_approximation_and_fixed_arima_unit_tests() {
        // Canonical R rule: n > 150 || m > 12
        assert!(!default_approximation(84, 12));
        assert!(!default_approximation(150, 12));
        assert!(default_approximation(151, 12));
        assert!(default_approximation(60, 24));
        assert!(!default_approximation(60, 1));

        assert_eq!(EstimationMethod::parse("CSS-ML").unwrap(), EstimationMethod::CssMl);
        assert_eq!(EstimationMethod::parse("ml").unwrap(), EstimationMethod::Ml);
        assert_eq!(EstimationMethod::parse("CSS").unwrap(), EstimationMethod::Css);
        assert!(EstimationMethod::parse("ols").is_err());

        let y: Vec<f64> = (0..72)
            .map(|t| {
                let tf = t as f64;
                100.0 + 0.5 * tf + 6.0 * (2.0 * std::f64::consts::PI * tf / 12.0).sin()
                    + ((t * 19) % 13) as f64 * 0.15
            })
            .collect();

        for method in [EstimationMethod::CssMl, EstimationMethod::Ml, EstimationMethod::Css] {
            let m = fit_arima_fixed(&y, (1, 1, 1), (0, 0, 0, 0), false, true, method, None, false, 50)
                .unwrap();
            assert_eq!(m.order, (1, 1, 1));
            assert_eq!(m.n_models_evaluated, 1);
            assert!(m.llf.is_finite());
            let (fc, ci) = m.predict(4, &[80.0, 95.0]);
            assert_eq!(fc.len(), 4);
            assert_eq!(ci.len(), 16);
        }

        // Parallel vs sequential stepwise determinism
        let cfg = FastAutoArimaConfig {
            season_length: 12,
            ..FastAutoArimaConfig::default()
        };
        let m_seq = fit_auto_arima_single(&y, &cfg, false).unwrap();
        let m_par = fit_auto_arima_single(&y, &cfg, true).unwrap();
        assert_eq!(m_seq.order, m_par.order);
        assert_eq!(m_seq.seasonal_order, m_par.seasonal_order);
        assert_eq!(m_seq.llf, m_par.llf);
        assert_eq!(m_seq.n_models_evaluated, m_par.n_models_evaluated);
    }
}
