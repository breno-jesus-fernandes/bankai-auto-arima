//! Stationarity/invertibility parameter transforms (Jones 1980 / Monahan 1984)
//! matching `statsmodels.tsa.statespace.tools.constrain_stationary_univariate`,
//! plus inverse standard normal CDF (Acklam's approximation) for confidence intervals.

/// Map unconstrained real vector `u` to stationary lag polynomial coefficients
/// matching `statsmodels.tsa.statespace.tools.constrain_stationary_univariate`.
pub fn constrain_stationary_univariate(unconstrained: &[f64]) -> Vec<f64> {
    let p = unconstrained.len();
    if p == 0 {
        return Vec::new();
    }
    let r: Vec<f64> = unconstrained
        .iter()
        .map(|&u| u / (1.0 + u * u).sqrt())
        .collect();

    let mut y = vec![0.0_f64; p];
    let mut prev = vec![0.0_f64; p];
    y[0] = r[0];
    for k in 1..p {
        prev[..k].copy_from_slice(&y[..k]);
        let rk = r[k];
        for i in 0..k {
            y[i] = prev[i] + rk * prev[k - 1 - i];
        }
        y[k] = rk;
    }

    for v in &mut y {
        *v = -*v;
    }
    y
}

/// Inverse of `constrain_stationary_univariate`.
pub fn unconstrain_stationary_univariate(constrained: &[f64]) -> Vec<f64> {
    let p = constrained.len();
    if p == 0 {
        return Vec::new();
    }
    let mut y: Vec<f64> = constrained.iter().map(|&c| -c).collect();
    let mut prev = vec![0.0_f64; p];
    let mut r = vec![0.0_f64; p];

    for k in (1..p).rev() {
        let rk = y[k].clamp(-0.999_999, 0.999_999);
        r[k] = rk;
        let denom = 1.0 - rk * rk;
        prev[..k].copy_from_slice(&y[..k]);
        for i in 0..k {
            y[i] = (prev[i] - rk * prev[k - 1 - i]) / denom;
        }
    }
    r[0] = y[0].clamp(-0.999_999, 0.999_999);

    r.into_iter()
        .map(|rk| rk / (1.0 - rk * rk).sqrt())
        .collect()
}

/// Constrain AR parameters (polynomial `1 - phi_1 L - ... - phi_p L^p`).
#[inline]
pub fn constrain_ar(unconstrained: &[f64]) -> Vec<f64> {
    constrain_stationary_univariate(unconstrained)
}

/// Constrain MA parameters (polynomial `1 + theta_1 L + ... + theta_q L^q`).
#[inline]
pub fn constrain_ma(unconstrained: &[f64]) -> Vec<f64> {
    constrain_stationary_univariate(unconstrained)
        .into_iter()
        .map(|v| -v)
        .collect()
}

/// Acklam's rational approximation to the inverse standard normal CDF `Phi^{-1}(p)`.
/// Maximum relative error < 1.15e-9 across `(0, 1)`.
pub fn normal_ppf(p: f64) -> f64 {
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }

    const A: [f64; 6] = [
        -3.969_683_028_665_376e+01,
        2.209_460_984_245_205e+02,
        -2.759_285_104_469_687e+02,
        1.383_577_518_672_690e+02,
        -3.066_479_806_614_716e+01,
        2.506_628_277_459_239e+00,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e+01,
        1.615_858_368_580_409e+02,
        -1.556_989_798_598_866e+02,
        6.680_131_188_771_972e+01,
        -1.328_068_155_288_572e+01,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-03,
        -3.223_964_580_411_365e-01,
        -2.400_758_277_161_838e+00,
        -2.549_732_539_343_734e+00,
        4.374_664_141_464_968e+00,
        2.938_163_982_698_783e+00,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-03,
        3.224_671_290_700_398e-01,
        2.445_134_137_142_996e+00,
        3.754_408_661_907_416e+00,
    ];

    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

/// Box-Cox forward transformation.
#[inline]
pub fn box_cox(y: &[f64], lambda: f64) -> Vec<f64> {
    if lambda.abs() < 1e-12 {
        y.iter().map(|&v| v.max(1e-12).ln()).collect()
    } else {
        y.iter()
            .map(|&v| (v.max(1e-12).powf(lambda) - 1.0) / lambda)
            .collect()
    }
}

/// Inverse Box-Cox transformation with optional bias adjustment (`biasadj`).
#[inline]
pub fn inv_box_cox(y_t: f64, lambda: f64, fvar: Option<f64>) -> f64 {
    let base = if lambda.abs() < 1e-12 {
        y_t.exp()
    } else {
        let inner = lambda * y_t + 1.0;
        if inner <= 0.0 {
            0.0
        } else {
            inner.powf(1.0 / lambda)
        }
    };
    match fvar {
        Some(v) if v > 0.0 && v.is_finite() => {
            if lambda.abs() < 1e-12 {
                base * (1.0 + 0.5 * v)
            } else {
                let inner = (lambda * y_t + 1.0).max(1e-12);
                base * (1.0 + v * (1.0 - lambda) / (2.0 * inner * inner))
            }
        }
        _ => base,
    }
}

/// Exact O(p^2) Schur-Cohn check that all roots of the AR (`1 - sum phi_k z^k`) or
/// MA (`1 + sum theta_k z^k`) polynomial lie strictly outside `|z| >= min_modulus`.
/// Matches R `forecast::auto.arima` / Nixtla `statsforecast` `minroot >= 1.01` guard.
pub fn has_safe_roots(coeffs: &[f64], is_ar: bool, min_modulus: f64) -> bool {
    // Trim trailing near-zero coefficients
    let mut k = coeffs.len();
    while k > 0 && coeffs[k - 1].abs() <= 1e-8 {
        k -= 1;
    }
    if k == 0 {
        return true;
    }
    let sign = if is_ar { 1.0 } else { -1.0 };
    let mut a = Vec::with_capacity(k);
    let mut rho_pow = min_modulus;
    for &c in &coeffs[..k] {
        if !c.is_finite() {
            return false;
        }
        a.push(sign * c * rho_pow);
        rho_pow *= min_modulus;
    }

    // Backward Levinson-Durbin / Schur-Cohn recursion
    for m in (1..=k).rev() {
        let r = a[m - 1];
        if !r.is_finite() || r.abs() >= 1.0 {
            return false;
        }
        let denom = 1.0 - r * r;
        if denom <= 0.0 {
            return false;
        }
        if m > 1 {
            let mut next = vec![0.0_f64; m - 1];
            for j in 0..(m - 1) {
                next[j] = (a[j] + r * a[m - 2 - j]) / denom;
            }
            a = next;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schur_cohn_matches_root_modulus_threshold() {
        // AR(1) with phi = 0.95 => root = 1/0.95 = 1.0526 > 1.01 => safe
        assert!(has_safe_roots(&[0.95], true, 1.01));
        // AR(1) with phi = 0.995 => root = 1.005 < 1.01 => rejected
        assert!(!has_safe_roots(&[0.995], true, 1.01));
        // AR(2) with double root at z = 2.0 => (1 - 0.5z)^2 = 1 - z + 0.25z^2 => phi = [1.0, -0.25]
        assert!(has_safe_roots(&[1.0, -0.25], true, 1.01));
        // MA(1) with theta = -0.995 => root = 1.005 < 1.01 => rejected
        assert!(!has_safe_roots(&[-0.995], false, 1.01));
        assert!(has_safe_roots(&[-0.5], false, 1.01));
    }

    #[test]
    fn constrain_matches_statsmodels_reference() {
        let u = [0.4, -0.3, 0.2];
        let c = constrain_stationary_univariate(&u);
        assert!((c[0] - (-0.20831879)).abs() < 1e-7);
        assert!((c[1] - 0.23544137).abs() < 1e-7);
        assert!((c[2] - (-0.19611614)).abs() < 1e-7);

        let rt = unconstrain_stationary_univariate(&c);
        for i in 0..3 {
            assert!((rt[i] - u[i]).abs() < 1e-12);
        }
    }

    #[test]
    fn normal_ppf_matches_95_percent_critical_value() {
        let z = normal_ppf(0.975);
        assert!((z - 1.959_963_984_540_054).abs() < 1e-8);
        // Lower and upper tails + boundaries
        assert!((normal_ppf(0.01) + 2.326_347_874_040_840_8).abs() < 1e-8);
        assert!((normal_ppf(0.99) - 2.326_347_874_040_840_8).abs() < 1e-8);
        assert!(normal_ppf(0.0).is_infinite() && normal_ppf(0.0).is_sign_negative());
        assert!(normal_ppf(1.0).is_infinite() && normal_ppf(1.0).is_sign_positive());
    }

    #[test]
    fn constrain_empty_ar_ma_and_box_cox_roundtrips() {
        assert!(constrain_stationary_univariate(&[]).is_empty());
        assert!(unconstrain_stationary_univariate(&[]).is_empty());
        let ar = constrain_ar(&[0.5]);
        let ma = constrain_ma(&[0.5]);
        assert!((ar[0] + ma[0]).abs() < 1e-14);

        let y = [1.0, 4.0, 9.0, 16.0];
        // lambda == 0 (log / exp)
        let bc0 = box_cox(&y, 0.0);
        for (&orig, &t) in y.iter().zip(bc0.iter()) {
            assert!((inv_box_cox(t, 0.0, None) - orig).abs() < 1e-12);
            assert!(inv_box_cox(t, 0.0, Some(0.1)) > orig);
        }
        // lambda == 0.5
        let bc_half = box_cox(&y, 0.5);
        for (&orig, &t) in y.iter().zip(bc_half.iter()) {
            assert!((inv_box_cox(t, 0.5, None) - orig).abs() < 1e-12);
            assert!(inv_box_cox(t, 0.5, Some(0.2)) > orig);
        }
        // Clamped non-positive inner value
        assert_eq!(inv_box_cox(-10.0, 0.5, None), 0.0);
    }
}
