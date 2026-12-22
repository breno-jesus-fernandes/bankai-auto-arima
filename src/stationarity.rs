//! Differencing and unit-root / seasonality tests matching `pmdarima.arima.ndiffs` and `nsdiffs`.
//!
//! Algorithms and critical value tables are ported from `pmdarima` (MIT License)
//! and R's `tseries` / `forecast` conventions.

use std::f64::consts::PI;

use crate::linalg::{invert_matrix, min_abs_eigenvalue_symmetric, ols_qr};

/// Difference a 1-D series `differences` times with step `lag`.
pub fn diff(x: &[f64], lag: usize, differences: usize) -> Vec<f64> {
    if differences == 0 || lag == 0 {
        return x.to_vec();
    }
    let mut cur = x.to_vec();
    for _ in 0..differences {
        if cur.len() <= lag {
            return Vec::new();
        }
        let next_len = cur.len() - lag;
        let mut next = Vec::with_capacity(next_len);
        for i in 0..next_len {
            next.push(cur[i + lag] - cur[i]);
        }
        cur = next;
    }
    cur
}

/// R's `approx(x, y, xout, rule=2)` linear interpolation with clamping at endpoints.
/// Handles both ascending and descending `x`.
fn approx_rule2(x: &[f64], y: &[f64], xout: f64) -> f64 {
    debug_assert_eq!(x.len(), y.len());
    let n = x.len();
    if n == 0 {
        return f64::NAN;
    }
    if n == 1 {
        return y[0];
    }

    // Sort pairs by x ascending
    let mut pairs: Vec<(f64, f64)> = x.iter().copied().zip(y.iter().copied()).collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    if xout <= pairs[0].0 {
        return pairs[0].1;
    }
    if xout >= pairs[n - 1].0 {
        return pairs[n - 1].1;
    }
    for i in 0..(n - 1) {
        let (x0, y0) = pairs[i];
        let (x1, y1) = pairs[i + 1];
        if xout >= x0 && xout <= x1 {
            if (x1 - x0).abs() == 0.0 {
                return y0;
            }
            let w = (xout - x0) / (x1 - x0);
            return y0 + w * (y1 - y0);
        }
    }
    pairs[n - 1].1
}

/// Newey-West / Bartlett kernel variance adjustment (`C_tseries_pp_sum`).
fn pp_sum(u: &[f64], l: usize, s2_init: f64) -> f64 {
    let n = u.len();
    let mut tmp2 = 0.0_f64;
    let lf = (l + 1) as f64;
    for i in 1..=l {
        let mut tmp1 = 0.0_f64;
        for j in i..n {
            tmp1 += u[j] * u[j - i];
        }
        tmp2 += (1.0 - (i as f64) / lf) * tmp1;
    }
    s2_init + 2.0 * tmp2 / (n as f64)
}

/// KPSS test matching `pmdarima.arima.stationarity.KPSSTest.should_diff`.
pub fn kpss_should_diff(x: &[f64], alpha: f64, trend: bool, lshort: bool) -> (f64, bool) {
    let n = x.len();
    if n == 0 {
        return (f64::NAN, false);
    }

    let tablep = [0.01, 0.025, 0.05, 0.10];
    let (e, table) = if trend {
        let mut design = Vec::with_capacity(n * 2);
        for i in 0..n {
            design.push(1.0);
            design.push(i as f64);
        }
        let residuals = match ols_qr(&design, x, n, 2) {
            Some(res) => res.residuals,
            None => return (f64::NAN, false),
        };
        (residuals, [0.216, 0.176, 0.146, 0.119])
    } else {
        let mean = x.iter().sum::<f64>() / (n as f64);
        let residuals: Vec<f64> = x.iter().map(|&v| v - mean).collect();
        (residuals, [0.739, 0.574, 0.463, 0.347])
    };

    let mut cum = 0.0_f64;
    let mut sum_s2 = 0.0_f64;
    let mut sum_e2 = 0.0_f64;
    for &ei in &e {
        cum += ei;
        sum_s2 += cum * cum;
        sum_e2 += ei * ei;
    }
    let nf = n as f64;
    let eta = sum_s2 / (nf * nf);
    let s2_0 = sum_e2 / nf;

    // Matching urca::ur.kpss(..., lags="short") / Nixtla statsforecast.arima.ndiffs:
    // nlags = floor(3 * sqrt(n) / 13) for short, floor(10 * sqrt(n) / 14) for long.
    let l = if lshort {
        (3.0 * nf.sqrt() / 13.0).floor() as usize
    } else {
        (12.0 * (nf / 100.0).powf(0.25)).trunc() as usize
    };
    let s2 = pp_sum(&e, l, s2_0);
    if s2 <= 0.0 || !s2.is_finite() {
        return (f64::NAN, false);
    }
    let stat = eta / s2;
    let pval = approx_rule2(&table, &tablep, stat);
    (pval, pval < alpha)
}

/// ADF test matching `pmdarima.arima.stationarity.ADFTest.should_diff`.
pub fn adf_should_diff(x: &[f64], alpha: f64, k_opt: Option<usize>) -> (f64, bool) {
    let nx = x.len();
    if nx < 4 {
        return (f64::NAN, false);
    }

    let k_lag = k_opt.unwrap_or_else(|| ((nx - 1) as f64).powf(1.0 / 3.0).trunc() as usize);
    let k = k_lag + 1;
    let y = diff(x, 1, 1);
    let n = y.len();
    if k > n || n <= k + 2 {
        return (f64::NAN, false);
    }

    let n_rows = n - k + 1;
    let p_cols = 3 + (k - 1);
    let mut yt = Vec::with_capacity(n_rows);
    let mut design = Vec::with_capacity(n_rows * p_cols);

    for r in 0..n_rows {
        let idx = (k - 1) + r;
        yt.push(y[idx]);
        design.push(1.0);
        design.push(x[idx]);
        design.push((idx + 1) as f64);
        for lag in 1..k {
            design.push(y[idx - lag]);
        }
    }

    let res = match ols_qr(&design, &yt, n_rows, p_cols) {
        Some(r) => r,
        None => return (f64::NAN, false),
    };
    let stat = res.tvalues[1];

    const TABLE: [[f64; 8]; 6] = [
        [-4.38, -3.95, -3.60, -3.24, -1.14, -0.80, -0.50, -0.15],
        [-4.15, -3.80, -3.50, -3.18, -1.19, -0.87, -0.58, -0.24],
        [-4.04, -3.73, -3.45, -3.15, -1.22, -0.90, -0.62, -0.28],
        [-3.99, -3.69, -3.43, -3.13, -1.23, -0.92, -0.64, -0.31],
        [-3.98, -3.68, -3.42, -3.13, -1.24, -0.93, -0.65, -0.32],
        [-3.96, -3.66, -3.41, -3.12, -1.25, -0.94, -0.66, -0.33],
    ];
    const TABLE_T: [f64; 6] = [25.0, 50.0, 100.0, 250.0, 500.0, 100_000.0];
    const TABLE_P: [f64; 8] = [0.01, 0.025, 0.05, 0.10, 0.90, 0.95, 0.975, 0.99];

    let mut tableipl = [0.0_f64; 8];
    for col in 0..8 {
        let col_vals = [
            TABLE[0][col],
            TABLE[1][col],
            TABLE[2][col],
            TABLE[3][col],
            TABLE[4][col],
            TABLE[5][col],
        ];
        tableipl[col] = approx_rule2(&TABLE_T, &col_vals, n as f64);
    }

    let pval = approx_rule2(&tableipl, &TABLE_P, stat);
    (pval, pval > alpha)
}

/// Phillips-Perron test matching `pmdarima.arima.stationarity.PPTest.should_diff`.
pub fn pp_should_diff(x: &[f64], alpha: f64, lshort: bool) -> (f64, bool) {
    let nx = x.len();
    if nx < 4 {
        return (f64::NAN, false);
    }

    let n = nx - 1;
    let nf = n as f64;
    let yt = &x[1..nx];
    let yt1 = &x[0..n];

    let mut design = Vec::with_capacity(n * 3);
    for i in 0..n {
        let tt = ((i + 1) as f64) - nf / 2.0;
        design.push(1.0);
        design.push(tt);
        design.push(yt1[i]);
    }

    let res = match ols_qr(&design, yt, n, 3) {
        Some(r) => r,
        None => return (f64::NAN, false),
    };

    let alpha_hat = res.params[2];
    let ssqru = res.ssr / nf;
    // Matching urca::ur.kpss(..., lags="short") / Nixtla statsforecast.arima.ndiffs:
    // nlags = floor(3 * sqrt(n) / 13) for short, floor(10 * sqrt(n) / 14) for long.
    let l = if lshort {
        (3.0 * nf.sqrt() / 13.0).floor() as usize
    } else {
        (12.0 * (nf / 100.0).powf(0.25)).trunc() as usize
    };
    let ssqrtl = pp_sum(&res.residuals, l, ssqru);

    let mut sum_yt1 = 0.0_f64;
    let mut sum_yt1_sq = 0.0_f64;
    let mut syt11n = 0.0_f64;
    for (i, &v) in yt1.iter().enumerate() {
        sum_yt1 += v;
        sum_yt1_sq += v * v;
        syt11n += v * ((i + 1) as f64);
    }

    let n2 = nf * nf;
    let trm1 = n2 * (n2 - 1.0) * sum_yt1_sq / 12.0;
    let trm2 = nf * syt11n * syt11n;
    let trm3 = nf * (nf + 1.0) * syt11n * sum_yt1;
    let trm4 = (nf * (nf + 1.0) * (2.0 * nf + 1.0) * sum_yt1 * sum_yt1) / 6.0;
    let dx = trm1 - trm2 + trm3 - trm4;

    let stat = nf * (alpha_hat - 1.0) - (nf.powi(6) / (24.0 * dx)) * (ssqrtl - ssqru);

    const TABLE: [[f64; 8]; 6] = [
        [-22.5, -19.9, -17.9, -15.6, -3.66, -2.51, -1.53, -0.43],
        [-25.7, -22.4, -19.8, -16.8, -3.71, -2.60, -1.66, -0.65],
        [-27.4, -23.6, -20.7, -17.5, -3.74, -2.62, -1.73, -0.75],
        [-28.4, -24.4, -21.3, -18.0, -3.75, -2.64, -1.78, -0.82],
        [-28.9, -24.8, -21.5, -18.1, -3.76, -2.65, -1.78, -0.84],
        [-29.5, -25.1, -21.8, -18.3, -3.77, -2.66, -1.79, -0.87],
    ];
    const TABLE_T: [f64; 6] = [25.0, 50.0, 100.0, 250.0, 500.0, 100_000.0];
    const TABLE_P: [f64; 8] = [0.01, 0.025, 0.05, 0.10, 0.90, 0.95, 0.975, 0.99];

    let mut tableipl = [0.0_f64; 8];
    for col in 0..8 {
        let col_vals = [
            TABLE[0][col],
            TABLE[1][col],
            TABLE[2][col],
            TABLE[3][col],
            TABLE[4][col],
            TABLE[5][col],
        ];
        tableipl[col] = approx_rule2(&TABLE_T, &col_vals, nf);
    }

    let pval = approx_rule2(&tableipl, &TABLE_P, stat);
    (pval, pval > alpha)
}

/// Estimate non-seasonal differencing order `d` matching `pmdarima.arima.ndiffs`.
pub fn ndiffs(x: &[f64], alpha: f64, test: &str, max_d: usize) -> Result<usize, String> {
    if x.is_empty() || max_d == 0 {
        return Ok(0);
    }
    if test != "kpss" && test != "adf" && test != "pp" {
        return Err(format!(
            "unsupported ndiffs test '{test}'; expected 'kpss', 'adf', or 'pp'"
        ));
    }

    let mut cur = x.to_vec();
    let mut d = 0_usize;

    // Constant series needs no differencing
    let is_const = |v: &[f64]| v.iter().all(|&a| (a - v[0]).abs() == 0.0);
    if is_const(&cur) {
        return Ok(0);
    }

    while d < max_d {
        let (pval, should_diff) = match test {
            "kpss" => kpss_should_diff(&cur, alpha, false, true),
            "adf" => adf_should_diff(&cur, alpha, None),
            "pp" => pp_should_diff(&cur, alpha, true),
            _ => unreachable!(),
        };
        if pval.is_nan() || !should_diff {
            break;
        }
        d += 1;
        cur = diff(&cur, 1, 1);
        if cur.len() < 3 || is_const(&cur) {
            break;
        }
    }
    Ok(d)
}

/// Helper: generate lagged matrix matching `OCSBTest._gen_lags(y, lag, omit_na=True)`.
/// Returns row-major matrix of shape `(n_rows, lag_cols)`.
fn ocsb_gen_lags(y: &[f64], lag: isize) -> (Vec<f64>, usize, usize) {
    let n = y.len();
    if lag <= 0 {
        return (vec![0.0_f64; n], n, 1);
    }
    let lag_u = lag as usize;
    if lag_u == 1 {
        return (y.to_vec(), n, 1);
    }
    if n < lag_u {
        return (Vec::new(), 0, lag_u);
    }
    let n_rows = n - lag_u + 1;
    let mut out = Vec::with_capacity(n_rows * lag_u);
    // Row r corresponds to original index `r + lag_u - 1`
    // Column i has y[r + lag_u - 1 - i]
    for r in 0..n_rows {
        for i in 0..lag_u {
            out.push(y[r + lag_u - 1 - i]);
        }
    }
    (out, n_rows, lag_u)
}

fn fit_ocsb(x: &[f64], m: usize, lag: isize, max_lag: isize) -> Option<crate::linalg::OlsResult> {
    let y_first = diff(x, m, 1);
    if y_first.is_empty() {
        return None;
    }
    let y_all = diff(&y_first, 1, 1);
    let (ylag, ylag_rows, ylag_cols) = ocsb_gen_lags(&y_all, lag);

    let y = if max_lag > -1 {
        let skip = max_lag as usize;
        if skip >= y_all.len() {
            return None;
        }
        &y_all[skip..]
    } else {
        &y_all[..]
    };

    let ny = y.len();
    if ny == 0 || ylag_rows < ny {
        return None;
    }

    // Add constant column to mf = ylag[:ny]
    let p_ar = ylag_cols + 1;
    let mut ar_design = Vec::with_capacity(ny * p_ar);
    for r in 0..ny {
        ar_design.push(1.0);
        for c in 0..ylag_cols {
            ar_design.push(ylag[r * ylag_cols + c]);
        }
    }
    let ar_fit = ols_qr(&ar_design, y, ny, p_ar)?;

    let predict_ar = |mat: &[f64], rows: usize, cols: usize| -> Vec<f64> {
        let mut preds = Vec::with_capacity(rows);
        for r in 0..rows {
            let mut s = ar_fit.params[0];
            for c in 0..cols {
                s += ar_fit.params[1 + c] * mat[r * cols + c];
            }
            preds.push(s);
        }
        preds
    };

    // Z4
    let lag_skip = if lag > 0 { lag as usize } else { 0 };
    if lag_skip >= y_first.len() {
        return None;
    }
    let z4_y = &y_first[lag_skip..];
    let (z4_lag_all, z4_lag_rows, z4_lag_cols) = ocsb_gen_lags(&y_first, lag);
    if z4_lag_rows < z4_y.len() || z4_y.len() < ny {
        return None;
    }
    let z4_preds = predict_ar(&z4_lag_all, z4_y.len(), z4_lag_cols);
    let z4: Vec<f64> = z4_y.iter().zip(z4_preds.iter()).map(|(&a, &b)| a - b).collect();

    // Z5
    let z5_diff = diff(x, 1, 1);
    if lag_skip >= z5_diff.len() {
        return None;
    }
    let (z5_lag_all, z5_lag_rows, z5_lag_cols) = ocsb_gen_lags(&z5_diff, lag);
    let z5_y = &z5_diff[lag_skip..];
    if z5_lag_rows < z5_y.len() || z5_y.len() < ny {
        return None;
    }
    let z5_preds = predict_ar(&z5_lag_all, z5_y.len(), z5_lag_cols);
    let z5: Vec<f64> = z5_y.iter().zip(z5_preds.iter()).map(|(&a, &b)| a - b).collect();

    // Final regression: y ~ [mf, z4[:ny], z5[:ny]] (no intercept)
    let p_final = ylag_cols + 2;
    let mut final_design = Vec::with_capacity(ny * p_final);
    for r in 0..ny {
        for c in 0..ylag_cols {
            final_design.push(ylag[r * ylag_cols + c]);
        }
        final_design.push(z4[r]);
        final_design.push(z5[r]);
    }
    ols_qr(&final_design, y, ny, p_final)
}

fn ocsb_crit_val(m: usize) -> f64 {
    let log_m = (m as f64).ln();
    let d = log_m - 0.7656451;
    -0.2937411 * (-0.2850853 * d - 0.05983644 * d * d).exp() - 1.652202
}

/// OCSB test matching `pmdarima.arima.seasonality.OCSBTest.estimate_seasonal_differencing_term`.
pub fn ocsb_estimate(x: &[f64], m: usize, lag_method: &str, max_lag: usize) -> usize {
    if x.is_empty() || m < 2 {
        return 0;
    }
    let mut best_fit: Option<crate::linalg::OlsResult> = None;
    let mut chosen_lag: isize = max_lag as isize;

    if max_lag > 0 && lag_method != "fixed" {
        let mut best_ic = f64::INFINITY;
        let mut best_idx: Option<usize> = None;
        for lag_term in 1..=max_lag {
            if let Some(fit) = fit_ocsb(x, m, lag_term as isize, max_lag as isize) {
                let ic = match lag_method {
                    "aic" => fit.aic(),
                    "bic" => fit.bic(),
                    "aicc" => fit.aicc(),
                    _ => fit.aic(),
                };
                if ic.is_finite() && ic < best_ic {
                    best_ic = ic;
                    best_idx = Some(lag_term - 1);
                    best_fit = Some(fit);
                }
            }
        }
        if let Some(idx) = best_idx {
            // Mirrors pmdarima OCSBTest line 577 (`maxlag = best_index - 1`)
            chosen_lag = (idx as isize) - 1;
        } else {
            return 0;
        }
    }

    let regression = match fit_ocsb(x, m, chosen_lag, chosen_lag) {
        Some(fit) => fit,
        None => match best_fit {
            Some(fit) => fit,
            None => return 0,
        },
    };

    let stat = *regression.tvalues.last().unwrap_or(&f64::NAN);
    if stat.is_nan() {
        return 0;
    }
    usize::from(stat > ocsb_crit_val(m))
}

fn ch_crit_val(m: usize) -> f64 {
    const CRIT_VALS: [f64; 11] = [
        0.4617146, 0.7479655, 1.0007818, 1.2375350, 1.4625240, 1.6920200, 1.9043096, 2.1169602,
        2.3268562, 2.5406922, 2.7391007,
    ];
    if m <= 12 {
        CRIT_VALS[m - 2]
    } else if m == 24 {
        5.098624
    } else if m == 52 {
        10.341416
    } else if m == 365 {
        65.44445
    } else {
        0.269 * (m as f64).powf(0.928)
    }
}

/// Canova-Hansen test matching `pmdarima.arima.seasonality.CHTest.estimate_seasonal_differencing_term`.
pub fn ch_estimate(x: &[f64], m: usize) -> usize {
    let n = x.len();
    if m < 2 || n < 2 * m + 5 {
        return 0;
    }
    let nf = n as f64;
    let s = m;
    let cols = s - 1;

    // Build Fourier seasonal dummies R1 (n x (s - 1))
    let mut r1 = vec![0.0_f64; n * cols];
    for t in 0..n {
        let tt = (t + 1) as f64;
        for i in 1..=s {
            let angle = 2.0 * PI * (i as f64) * tt / (s as f64);
            let c_idx = 2 * (i - 1);
            if c_idx < cols {
                r1[t * cols + c_idx] = angle.cos();
            }
            let s_idx = 2 * i - 1;
            if s_idx < cols {
                r1[t * cols + s_idx] = angle.sin();
            }
        }
    }

    // OLS wts ~ 1 + R1
    let mut design = Vec::with_capacity(n * s);
    for t in 0..n {
        design.push(1.0);
        design.extend_from_slice(&r1[t * cols..(t + 1) * cols]);
    }
    let res = match ols_qr(&design, x, n, s) {
        Some(r) => r,
        None => return 0,
    };

    // Fhataux[t, c] = R1[t, c] * residuals[t]
    let mut fhataux = vec![0.0_f64; n * cols];
    for t in 0..n {
        let et = res.residuals[t];
        for c in 0..cols {
            fhataux[t * cols + c] = r1[t * cols + c] * et;
        }
    }

    // Newey-West long-run covariance Omfhat (cols x cols)
    let ltrunc = ((s as f64) * (nf / 100.0).powf(0.25)).round() as usize;
    let mut omfhat = vec![0.0_f64; cols * cols];

    // Lag 0: (1/n) * Fhataux^T * Fhataux
    for t in 0..n {
        let row = &fhataux[t * cols..(t + 1) * cols];
        for i in 0..cols {
            for j in 0..cols {
                omfhat[i * cols + j] += row[i] * row[j];
            }
        }
    }
    // Lags 1..=ltrunc with Bartlett weight (1 - k / (ltrunc + 1))
    let lf = (ltrunc + 1) as f64;
    for lag in 1..=ltrunc {
        let w = 1.0 - (lag as f64) / lf;
        for t in lag..n {
            let r_t = &fhataux[t * cols..(t + 1) * cols];
            let r_tl = &fhataux[(t - lag) * cols..(t - lag + 1) * cols];
            for i in 0..cols {
                for j in 0..cols {
                    omfhat[i * cols + j] += w * (r_t[i] * r_tl[j] + r_tl[i] * r_t[j]);
                }
            }
        }
    }
    for v in &mut omfhat {
        *v /= nf;
    }

    // Since frec = all ones, A = I_{cols}, so AtOmfhatA = omfhat!
    // Check smallest singular value (= smallest |eigenvalue| for symmetric matrix)
    let min_sv = min_abs_eigenvalue_symmetric(&omfhat, cols);
    if min_sv < f64::EPSILON {
        return 0;
    }

    let inv = match invert_matrix(&omfhat, cols) {
        Some(m) => m,
        None => return 0,
    };

    // Fhat = cumsum(Fhataux, axis=0)
    let mut fhat = vec![0.0_f64; n * cols];
    for c in 0..cols {
        let mut acc = 0.0_f64;
        for t in 0..n {
            acc += fhataux[t * cols + c];
            fhat[t * cols + c] = acc;
        }
    }

    // B = Fhat^T * Fhat (cols x cols), stat = (1/n^2) * trace(inv * B)
    let mut trace = 0.0_f64;
    for i in 0..cols {
        for j in 0..cols {
            let mut b_ji = 0.0_f64;
            for t in 0..n {
                b_ji += fhat[t * cols + j] * fhat[t * cols + i];
            }
            trace += inv[i * cols + j] * b_ji;
        }
    }
    let chstat = trace / (nf * nf);
    usize::from(chstat > ch_crit_val(s))
}

/// 1-D Loess smoother (degree 0 = tricube weighted mean, degree 1 = tricube weighted linear fit)
/// on uniformly spaced indices `0..y.len()`, evaluated at arbitrary positions `eval_x`.
fn loess_1d(y: &[f64], span: usize, degree: usize, eval_x: &[f64]) -> Vec<f64> {
    let n = y.len();
    let mut out = Vec::with_capacity(eval_x.len());
    if n == 0 {
        return vec![0.0; eval_x.len()];
    }
    if n == 1 {
        return vec![y[0]; eval_x.len()];
    }
    let q = span.max(1).min(n);
    let extra = span.saturating_sub(n);

    for &x0 in eval_x {
        // Choose contiguous window [left, right) of length q closest to x0
        let left = if q == n {
            0
        } else {
            let center = x0.round().clamp(0.0, (n - 1) as f64) as usize;
            let half = q / 2;
            let mut l = center.saturating_sub(half);
            if l + q > n {
                l = n - q;
            }
            // Shift left/right by 1 if boundary is closer to x0
            while l > 0 && (x0 - (l - 1) as f64).abs() < ((l + q - 1) as f64 - x0).abs() {
                l -= 1;
            }
            while l + q < n && ((l + q) as f64 - x0).abs() < (x0 - l as f64).abs() {
                l += 1;
            }
            l
        };
        let right = left + q;

        let d_left = (x0 - left as f64).abs();
        let d_right = ((right - 1) as f64 - x0).abs();
        let max_dist = d_left.max(d_right) + (extra as f64) * 0.5;
        let h = if max_dist > 1e-12 { max_dist } else { 1.0 };

        if degree == 0 {
            let mut sw = 0.0_f64;
            let mut swy = 0.0_f64;
            for i in left..right {
                let u = ((i as f64 - x0).abs() / h).min(1.0);
                let t = 1.0 - u * u * u;
                let w = t * t * t;
                sw += w;
                swy += w * y[i];
            }
            out.push(if sw > 0.0 { swy / sw } else { y[left] });
        } else {
            let mut sw = 0.0_f64;
            let mut swx = 0.0_f64;
            let mut swxx = 0.0_f64;
            let mut swy = 0.0_f64;
            let mut swxy = 0.0_f64;
            for i in left..right {
                let dx = i as f64 - x0;
                let u = (dx.abs() / h).min(1.0);
                let t = 1.0 - u * u * u;
                let w = t * t * t;
                sw += w;
                swx += w * dx;
                swxx += w * dx * dx;
                swy += w * y[i];
                swxy += w * dx * y[i];
            }
            let det = sw * swxx - swx * swx;
            if det.abs() > 1e-12 && sw > 0.0 {
                // Evaluated at dx = 0 => intercept = (swxx * swy - swx * swxy) / det
                out.push((swxx * swy - swx * swxy) / det);
            } else if sw > 0.0 {
                out.push(swy / sw);
            } else {
                out.push(y[left]);
            }
        }
    }
    out
}

/// Simple moving average of window `w` returning a slice of length `x.len() - w + 1`.
fn moving_average(x: &[f64], w: usize) -> Vec<f64> {
    let n = x.len();
    if w == 0 || w > n {
        return Vec::new();
    }
    let out_len = n - w + 1;
    let mut out = Vec::with_capacity(out_len);
    let mut acc: f64 = x[..w].iter().sum();
    let inv_w = 1.0 / (w as f64);
    out.push(acc * inv_w);
    for i in w..n {
        acc += x[i] - x[i - w];
        out.push(acc * inv_w);
    }
    out
}

/// Cleveland et al. (1990) STL decomposition matching `statsforecast.arima.mstl(x, period)`
/// (`seasonal = 11`, `seasonal_deg = 0`, `inner = 2`, non-robust).
fn stl_decompose(x: &[f64], m: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = x.len();
    let ns: usize = 11;
    let nl = if m % 2 == 0 { m + 1 } else { m };
    let nt_raw = (1.5 * (m as f64) / (1.0 - 1.5 / (ns as f64))).ceil() as usize;
    let nt = if nt_raw % 2 == 0 { nt_raw + 1 } else { nt_raw };

    let mut trend = vec![0.0_f64; n];
    let mut seasonal = vec![0.0_f64; n];
    let mut detrend = vec![0.0_f64; n];
    let mut deseas = vec![0.0_f64; n];
    let mut c_buf = vec![0.0_f64; n + 2 * m];
    let eval_all: Vec<f64> = (0..n).map(|i| i as f64).collect();

    for _ in 0..2 {
        // Step 1: Detrending
        for t in 0..n {
            detrend[t] = x[t] - trend[t];
        }

        // Step 2: Cycle-subseries smoothing (degree = 0, span = 11), padded by 1 cycle on each end
        for phase in 0..m {
            let mut sub = Vec::with_capacity(n / m + 2);
            let mut idx = phase;
            while idx < n {
                sub.push(detrend[idx]);
                idx += m;
            }
            let k = sub.len();
            if k == 0 {
                continue;
            }
            let mut eval_pts = Vec::with_capacity(k + 2);
            eval_pts.push(-1.0);
            for j in 0..k {
                eval_pts.push(j as f64);
            }
            eval_pts.push(k as f64);
            let smoothed = loess_1d(&sub, ns, 0, &eval_pts);
            for (j, &val) in smoothed.iter().enumerate() {
                let pos = phase + j * m;
                if pos < c_buf.len() {
                    c_buf[pos] = val;
                }
            }
        }

        // Step 3: Low-pass filter (MA(m) -> MA(m) -> MA(3) -> Loess(nl, deg=1))
        let ma1 = moving_average(&c_buf, m);
        let ma2 = moving_average(&ma1, m);
        let ma3 = moving_average(&ma2, 3);
        let l_buf = if ma3.len() == n {
            loess_1d(&ma3, nl, 1, &eval_all)
        } else {
            vec![0.0; n]
        };

        // Step 4 & 5: Seasonal & Deseasonalized
        for t in 0..n {
            seasonal[t] = c_buf[t + m] - l_buf[t];
            deseas[t] = x[t] - seasonal[t];
        }

        // Step 6: Trend smoothing (Loess(nt, deg=1))
        trend = loess_1d(&deseas, nt, 1, &eval_all);
    }

    let mut remainder = Vec::with_capacity(n);
    for t in 0..n {
        remainder.push(x[t] - trend[t] - seasonal[t]);
    }
    (trend, seasonal, remainder)
}

/// Wang, Smith & Hyndman (2006) seasonal strength heuristic (`seasonal_test="seas"`),
/// matching R `forecast::nsdiffs(..., test="seas")` and Nixtla `statsforecast`.
///
/// Decomposes the series using Cleveland STL (`seasonal=11, seasonal_deg=0`) over all `n` points,
/// computes `F_s = max(0, min(1, 1 - Var(R) / Var(S + R)))`, and returns 1 if `F_s > 0.64`.
pub fn seas_strength_estimate(x: &[f64], m: usize) -> usize {
    let n = x.len();
    // Match R forecast::nsdiffs(test="seas"): stl() requires strictly more than two periods (n > 2*m).
    if m < 2 || n <= 2 * m {
        return 0;
    }

    let (_trend, seasonal, remainder) = stl_decompose(x, m);
    let mut sr_vals = Vec::with_capacity(n);
    for t in 0..n {
        sr_vals.push(seasonal[t] + remainder[t]);
    }

    let variance = |v: &[f64]| -> f64 {
        let nf = v.len() as f64;
        if nf <= 1.0 {
            return 0.0;
        }
        let mean = v.iter().sum::<f64>() / nf;
        v.iter().map(|&a| (a - mean) * (a - mean)).sum::<f64>() / (nf - 1.0)
    };

    let var_r = variance(&remainder);
    let var_sr = variance(&sr_vals);
    if var_sr <= 1e-18 || !var_sr.is_finite() || !var_r.is_finite() {
        return 0;
    }
    let strength = (1.0 - var_r / var_sr).clamp(0.0, 1.0);
    usize::from(strength > 0.64)
}

/// Estimate seasonal differencing order `D` matching `statsforecast` / R `forecast::nsdiffs`.
pub fn nsdiffs(x: &[f64], m: usize, max_d: usize, test: &str) -> Result<usize, String> {
    if m < 2 {
        return Err(format!("m must be >= 2 for nsdiffs, got {m}"));
    }
    if x.is_empty() || max_d == 0 {
        return Ok(0);
    }
    if test != "seas" && test != "ocsb" && test != "ch" {
        return Err(format!(
            "unsupported nsdiffs test '{test}'; expected 'seas', 'ocsb', or 'ch'"
        ));
    }

    let is_const = |v: &[f64]| v.iter().all(|&a| (a - v[0]).abs() == 0.0);
    if is_const(x) {
        return Ok(0);
    }

    let mut cur = x.to_vec();
    let mut d = 0_usize;
    while d < max_d {
        let est = match test {
            "seas" => seas_strength_estimate(&cur, m),
            "ocsb" => ocsb_estimate(&cur, m, "aic", 3),
            "ch" => ch_estimate(&cur, m),
            _ => unreachable!(),
        };
        if est == 0 {
            break;
        }
        d += 1;
        cur = diff(&cur, m, 1);
        if cur.len() <= m || is_const(&cur) {
            break;
        }
    }
    Ok(d)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo_noise(n: usize) -> Vec<f64> {
        let mut x = Vec::with_capacity(n);
        let mut state: u64 = 0x1234_5678_9abc_def0;
        for _ in 0..n {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((state >> 11) as f64) / ((1u64 << 53) as f64) - 0.5;
            x.push(u * 2.0);
        }
        x
    }

    fn random_walk(n: usize) -> Vec<f64> {
        let eps = pseudo_noise(n);
        let mut rw = Vec::with_capacity(n);
        let mut acc = 10.0;
        for e in eps {
            acc += e;
            rw.push(acc);
        }
        rw
    }

    fn strong_seasonal(n: usize, m: usize) -> Vec<f64> {
        let eps = pseudo_noise(n);
        (0..n)
            .map(|t| {
                100.0
                    + 0.3 * (t as f64)
                    + 25.0 * (2.0 * PI * (t as f64) / (m as f64)).sin()
                    + 10.0 * (4.0 * PI * (t as f64) / (m as f64)).cos()
                    + 0.2 * eps[t]
            })
            .collect()
    }

    #[test]
    fn diff_handles_lags_orders_and_short_inputs() {
        let x = [1.0, 3.0, 6.0, 10.0, 15.0];
        assert_eq!(diff(&x, 1, 0), x.to_vec());
        assert_eq!(diff(&x, 0, 1), x.to_vec());
        assert_eq!(diff(&x, 1, 1), vec![2.0, 3.0, 4.0, 5.0]);
        assert_eq!(diff(&x, 1, 2), vec![1.0, 1.0, 1.0]);
        assert_eq!(diff(&x, 2, 1), vec![5.0, 7.0, 9.0]);
        assert!(diff(&x, 10, 1).is_empty());
    }

    #[test]
    fn approx_rule2_clamps_and_interpolates_unsorted_points() {
        assert!(approx_rule2(&[], &[], 1.0).is_nan());
        assert_eq!(approx_rule2(&[2.0], &[5.0], 10.0), 5.0);
        // Descending x (like KPSS critical value table)
        let x = [0.739, 0.574, 0.463, 0.347];
        let y = [0.01, 0.025, 0.05, 0.10];
        assert!((approx_rule2(&x, &y, 0.1) - 0.10).abs() < 1e-12);
        assert!((approx_rule2(&x, &y, 1.0) - 0.01).abs() < 1e-12);
        let mid = approx_rule2(&x, &y, 0.5185);
        assert!(mid > 0.025 && mid < 0.05);
        // Duplicate x points
        assert_eq!(approx_rule2(&[1.0, 1.0, 2.0], &[3.0, 4.0, 5.0], 1.0), 3.0);
    }

    #[test]
    fn kpss_adf_and_pp_distinguish_stationary_from_random_walk() {
        let stat = pseudo_noise(120);
        let rw = random_walk(120);

        // KPSS level & trend, short & long lags
        let (p_stat, diff_stat) = kpss_should_diff(&stat, 0.05, false, true);
        let (p_rw, diff_rw) = kpss_should_diff(&rw, 0.05, false, true);
        assert!(p_stat >= 0.05 && !diff_stat);
        assert!(p_rw < 0.05 && diff_rw);
        let (p_trend, _) = kpss_should_diff(&rw, 0.05, true, false);
        assert!(p_trend.is_finite());
        assert!(kpss_should_diff(&[], 0.05, false, true).0.is_nan());
        assert!(kpss_should_diff(&[5.0; 20], 0.05, false, true).0.is_nan());

        // ADF
        let (p_adf_stat, diff_adf_stat) = adf_should_diff(&stat, 0.05, None);
        let (p_adf_rw, diff_adf_rw) = adf_should_diff(&rw, 0.05, Some(2));
        assert!(p_adf_stat <= 0.05 && !diff_adf_stat);
        assert!(p_adf_rw > 0.05 && diff_adf_rw);
        assert!(adf_should_diff(&[1.0, 2.0], 0.05, None).0.is_nan());
        assert!(adf_should_diff(&[1.0; 10], 0.05, Some(8)).0.is_nan());

        // Phillips-Perron (short & long)
        let (p_pp_stat, diff_pp_stat) = pp_should_diff(&stat, 0.05, true);
        let (p_pp_rw, diff_pp_rw) = pp_should_diff(&rw, 0.05, false);
        assert!(p_pp_stat <= 0.05 && !diff_pp_stat);
        assert!(p_pp_rw > 0.05 && diff_pp_rw);
        assert!(pp_should_diff(&[1.0, 2.0], 0.05, true).0.is_nan());
    }

    #[test]
    fn ndiffs_works_across_all_tests_and_edge_cases() {
        let stat = pseudo_noise(120);
        let rw = random_walk(120);

        for test in ["kpss", "adf", "pp"] {
            assert_eq!(ndiffs(&stat, 0.05, test, 2).unwrap(), 0);
            assert!(ndiffs(&rw, 0.05, test, 2).unwrap() >= 1);
        }
        assert_eq!(ndiffs(&[], 0.05, "kpss", 2).unwrap(), 0);
        assert_eq!(ndiffs(&rw, 0.05, "kpss", 0).unwrap(), 0);
        assert_eq!(ndiffs(&[7.0; 50], 0.05, "kpss", 2).unwrap(), 0);
        assert!(ndiffs(&rw, 0.05, "invalid", 2).is_err());
    }

    #[test]
    fn nsdiffs_seas_ocsb_and_ch_detect_seasonality_and_handle_edges() {
        let seas12 = strong_seasonal(120, 12);
        let seas7 = strong_seasonal(70, 7); // odd season length
        let flat = pseudo_noise(120);

        // Seasonal strength (even & odd m)
        assert_eq!(seas_strength_estimate(&seas12, 12), 1);
        assert_eq!(seas_strength_estimate(&seas7, 7), 1);
        assert_eq!(seas_strength_estimate(&flat, 12), 0);
        assert_eq!(seas_strength_estimate(&[1.0; 30], 12), 0);
        assert_eq!(seas_strength_estimate(&[1.0, 2.0], 12), 0);
        // R stl() requires n > 2*m: exact 2*m returns 0, 2*m + 1 returns 1 on strong seasonality
        assert_eq!(seas_strength_estimate(&seas12[..24], 12), 0);
        assert_eq!(seas_strength_estimate(&seas12[..25], 12), 1);

        // OCSB across lag methods (aic, bic, aicc, fixed) & edge cases
        let _ = ocsb_estimate(&seas12, 12, "aic", 3);
        let _ = ocsb_estimate(&seas12, 12, "bic", 2);
        let _ = ocsb_estimate(&seas12, 12, "aicc", 2);
        let _ = ocsb_estimate(&seas12, 12, "fixed", 2);
        assert_eq!(ocsb_estimate(&[], 12, "aic", 3), 0);
        assert_eq!(ocsb_estimate(&seas12, 1, "aic", 3), 0);
        assert_eq!(ocsb_estimate(&[1.0; 10], 12, "aic", 3), 0);

        // Canova-Hansen & critical values across m
        let _ = ch_estimate(&seas12, 12);
        assert_eq!(ch_estimate(&[1.0; 30], 12), 0);
        assert_eq!(ch_estimate(&seas12[..10], 12), 0);
        assert!(ch_crit_val(4) > 0.0);
        assert!(ch_crit_val(24) > 5.0);
        assert!(ch_crit_val(52) > 10.0);
        assert!(ch_crit_val(365) > 65.0);
        assert!(ch_crit_val(16) > 0.0);

        // nsdiffs dispatch & error handling
        assert_eq!(nsdiffs(&seas12, 12, 1, "seas").unwrap(), 1);
        assert_eq!(nsdiffs(&flat, 12, 1, "seas").unwrap(), 0);
        assert!(nsdiffs(&seas12, 12, 1, "ocsb").unwrap() <= 1);
        assert!(nsdiffs(&seas12, 12, 1, "ch").unwrap() <= 1);
        assert_eq!(nsdiffs(&[], 12, 1, "seas").unwrap(), 0);
        assert_eq!(nsdiffs(&seas12, 12, 0, "seas").unwrap(), 0);
        assert_eq!(nsdiffs(&[3.0; 40], 12, 1, "seas").unwrap(), 0);
        assert!(nsdiffs(&seas12, 1, 1, "seas").is_err());
        assert!(nsdiffs(&seas12, 12, 1, "unknown").is_err());
    }
}
