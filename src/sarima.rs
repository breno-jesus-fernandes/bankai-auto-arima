//! SARIMA / SARIMAX state-space representation matching `statsmodels.tsa.statespace.sarimax.SARIMAX`
//! (Harvey companion form with sparse transition, design, and selection structures).

use std::fmt;

/// Deterministic trend specification matching `statsmodels` SARIMAX.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Trend {
    None,
    Constant,
    Linear,
    ConstantLinear,
}

impl Trend {
    pub fn parse(s: &str) -> Result<Self, SarimaError> {
        match s {
            "n" | "none" | "" => Ok(Self::None),
            "c" => Ok(Self::Constant),
            "t" => Ok(Self::Linear),
            "ct" => Ok(Self::ConstantLinear),
            other => Err(SarimaError::InvalidOrder(format!(
                "unsupported trend '{other}'; expected 'n', 'c', 't', or 'ct'"
            ))),
        }
    }

    #[inline]
    pub fn k_trend(self) -> usize {
        match self {
            Self::None => 0,
            Self::Constant | Self::Linear => 1,
            Self::ConstantLinear => 2,
        }
    }

    /// Evaluate the state intercept at 0-based time index `t` (statsmodels uses 1-based `t + 1` for linear trend).
    #[inline]
    pub fn eval(self, params: &[f64], t: usize) -> f64 {
        match self {
            Self::None => 0.0,
            Self::Constant => params[0],
            Self::Linear => params[0] * ((t + 1) as f64),
            Self::ConstantLinear => params[0] + params[1] * ((t + 1) as f64),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "n",
            Self::Constant => "c",
            Self::Linear => "t",
            Self::ConstantLinear => "ct",
        }
    }
}

/// Specification of a SARIMA(p, d, q)(P, D, Q)_s model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SarimaOrder {
    pub p: usize,
    pub d: usize,
    pub q: usize,
    pub sp: usize,
    pub sd: usize,
    pub sq: usize,
    pub s: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub enum SarimaError {
    InvalidOrder(String),
    InvalidParamLength {
        name: &'static str,
        expected: usize,
        actual: usize,
    },
    InvalidSigma2(f64),
    EmptySeries,
    NumericalFailure(String),
}

impl fmt::Display for SarimaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidOrder(msg) => write!(f, "invalid SARIMA order: {msg}"),
            Self::InvalidParamLength {
                name,
                expected,
                actual,
            } => write!(
                f,
                "invalid length for {name}: expected {expected}, got {actual}"
            ),
            Self::InvalidSigma2(v) => write!(f, "sigma2 must be positive and finite, got {v}"),
            Self::EmptySeries => write!(f, "endogenous series must not be empty"),
            Self::NumericalFailure(msg) => write!(f, "numerical failure: {msg}"),
        }
    }
}

impl std::error::Error for SarimaError {}

impl SarimaOrder {
    pub fn new(
        order: (usize, usize, usize),
        seasonal_order: (usize, usize, usize, usize),
    ) -> Result<Self, SarimaError> {
        let (p, d, q) = order;
        let (sp, sd, sq, raw_s) = seasonal_order;
        let has_seasonal = sp > 0 || sd > 0 || sq > 0;
        let s = if has_seasonal {
            if raw_s < 2 {
                return Err(SarimaError::InvalidOrder(format!(
                    "seasonal period s must be >= 2 when seasonal orders are non-zero, got {raw_s}"
                )));
            }
            raw_s
        } else {
            0
        };
        Ok(Self {
            p,
            d,
            q,
            sp,
            sd,
            sq,
            s,
        })
    }

    #[inline]
    pub fn n_diff(&self) -> usize {
        self.d + self.sd * self.s
    }

    #[inline]
    pub fn p_eff(&self) -> usize {
        self.p + self.s * self.sp
    }

    #[inline]
    pub fn q_eff(&self) -> usize {
        self.q + self.s * self.sq
    }

    /// Dimension of the stationary ARMA companion subsystem.
    #[inline]
    pub fn k_order(&self) -> usize {
        let r = self.p_eff().max(self.q_eff() + 1);
        r.max(1)
    }

    /// Total state dimension k = d + D*s + k_order.
    #[inline]
    pub fn k_states(&self) -> usize {
        self.n_diff() + self.k_order()
    }
}

/// Sparse representation of a single row of the transition matrix T:
/// `row_i(x) = sum_{(col, val)} val * x[col]`.
#[derive(Debug, Clone)]
pub struct SparseRow {
    pub cols: Vec<usize>,
    pub vals: Vec<f64>,
}

/// Sparse SARIMA / SARIMAX state-space matrices matching statsmodels SARIMAX.
#[derive(Debug, Clone)]
pub struct SarimaStateSpace {
    pub k_states: usize,
    pub n_diff: usize,
    pub k_order: usize,
    /// Indices where the design vector Z has entry 1.0 (all other entries are 0.0).
    pub z_ones: Vec<usize>,
    /// Sparse rows of the transition matrix T (length = k_states).
    pub t_rows: Vec<SparseRow>,
    /// Non-zero entries (index, value) of the selection vector R.
    pub r_nz: Vec<(usize, f64)>,
    /// Reduced AR coefficients (length = p_eff) for stationary initialization.
    pub ar_reduced: Vec<f64>,
    /// Innovation variance Q = [[sigma2]] (or 1.0 when concentrated).
    pub q_var: f64,
    /// Number of initial observations burned from log-likelihood.
    pub loglikelihood_burn: usize,
    /// Approximate diffuse initial variance (statsmodels default = 1e6).
    pub diffuse_var: f64,
    /// Whether the ARMA subsystem uses exact stationary initialization.
    pub stationary_init: bool,
    /// Deterministic trend specification & parameters.
    pub trend: Trend,
    pub trend_params: Vec<f64>,
}

/// Multiply AR lag polynomials:
/// (1 - phi_1 L - ... - phi_p L^p) * (1 - Phi_1 L^s - ... - Phi_P L^(P*s))
pub fn multiply_ar_polynomials(ar: &[f64], sar: &[f64], s: usize) -> Vec<f64> {
    let p = ar.len();
    let sp = sar.len();
    let p_eff = p + s * sp;
    if p_eff == 0 {
        return Vec::new();
    }
    let mut non_seasonal = vec![0.0; p + 1];
    non_seasonal[0] = 1.0;
    for (i, &c) in ar.iter().enumerate() {
        non_seasonal[i + 1] = -c;
    }

    let mut prod = vec![0.0; p_eff + 1];
    for (i, &v) in non_seasonal.iter().enumerate() {
        prod[i] += v;
    }
    for (j, &sc) in sar.iter().enumerate() {
        let lag = (j + 1) * s;
        for (i, &v) in non_seasonal.iter().enumerate() {
            prod[i + lag] -= sc * v;
        }
    }

    prod[1..].iter().map(|&v| -v).collect()
}

/// Multiply MA lag polynomials:
/// (1 + theta_1 L + ... + theta_q L^q) * (1 + Theta_1 L^s + ... + Theta_Q L^(Q*s))
pub fn multiply_ma_polynomials(ma: &[f64], sma: &[f64], s: usize) -> Vec<f64> {
    let q = ma.len();
    let sq = sma.len();
    let q_eff = q + s * sq;
    if q_eff == 0 {
        return Vec::new();
    }
    let mut non_seasonal = vec![0.0; q + 1];
    non_seasonal[0] = 1.0;
    for (i, &c) in ma.iter().enumerate() {
        non_seasonal[i + 1] = c;
    }

    let mut prod = vec![0.0; q_eff + 1];
    for (i, &v) in non_seasonal.iter().enumerate() {
        prod[i] += v;
    }
    for (j, &sc) in sma.iter().enumerate() {
        let lag = (j + 1) * s;
        for (i, &v) in non_seasonal.iter().enumerate() {
            prod[i + lag] += sc * v;
        }
    }

    prod[1..].to_vec()
}

impl SarimaStateSpace {
    pub fn build(
        order: SarimaOrder,
        ar_params: &[f64],
        ma_params: &[f64],
        sar_params: &[f64],
        sma_params: &[f64],
        sigma2: f64,
        concentrate_scale: bool,
    ) -> Result<Self, SarimaError> {
        Self::build_full(
            order,
            ar_params,
            ma_params,
            sar_params,
            sma_params,
            sigma2,
            concentrate_scale,
            false,
            Trend::None,
            &[],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_full(
        order: SarimaOrder,
        ar_params: &[f64],
        ma_params: &[f64],
        sar_params: &[f64],
        sma_params: &[f64],
        sigma2: f64,
        concentrate_scale: bool,
        stationary_init: bool,
        trend: Trend,
        trend_params: &[f64],
    ) -> Result<Self, SarimaError> {
        if ar_params.len() != order.p {
            return Err(SarimaError::InvalidParamLength {
                name: "ar_params",
                expected: order.p,
                actual: ar_params.len(),
            });
        }
        if ma_params.len() != order.q {
            return Err(SarimaError::InvalidParamLength {
                name: "ma_params",
                expected: order.q,
                actual: ma_params.len(),
            });
        }
        if sar_params.len() != order.sp {
            return Err(SarimaError::InvalidParamLength {
                name: "sar_params",
                expected: order.sp,
                actual: sar_params.len(),
            });
        }
        if sma_params.len() != order.sq {
            return Err(SarimaError::InvalidParamLength {
                name: "sma_params",
                expected: order.sq,
                actual: sma_params.len(),
            });
        }
        if trend_params.len() != trend.k_trend() {
            return Err(SarimaError::InvalidParamLength {
                name: "trend_params",
                expected: trend.k_trend(),
                actual: trend_params.len(),
            });
        }
        let q_var = if concentrate_scale {
            1.0
        } else {
            if !sigma2.is_finite() || sigma2 <= 0.0 {
                return Err(SarimaError::InvalidSigma2(sigma2));
            }
            sigma2
        };

        let d = order.d;
        let sd = order.sd;
        let s = order.s;
        let n_diff = order.n_diff();
        let k_order = order.k_order();
        let k_states = order.k_states();

        let mut z_ones = Vec::with_capacity(d + sd + 1);
        for i in 0..d {
            z_ones.push(i);
        }
        for j in 0..sd {
            z_ones.push(d + (j + 1) * s - 1);
        }
        z_ones.push(n_diff);

        let ar_reduced = multiply_ar_polynomials(ar_params, sar_params, s);
        let ma_reduced = multiply_ma_polynomials(ma_params, sma_params, s);

        let mut t_rows = Vec::with_capacity(k_states);

        for i in 0..d {
            let mut cols = Vec::with_capacity((d - i) + sd + 1);
            let mut vals = Vec::with_capacity((d - i) + sd + 1);
            for col in i..d {
                cols.push(col);
                vals.push(1.0);
            }
            for j in 0..sd {
                cols.push(d + (j + 1) * s - 1);
                vals.push(1.0);
            }
            cols.push(n_diff);
            vals.push(1.0);
            t_rows.push(SparseRow { cols, vals });
        }

        for j in 0..sd {
            let block_start = d + j * s;
            let mut cols = Vec::with_capacity((sd - j) + 1);
            let mut vals = Vec::with_capacity((sd - j) + 1);
            for l in j..sd {
                cols.push(d + (l + 1) * s - 1);
                vals.push(1.0);
            }
            cols.push(n_diff);
            vals.push(1.0);
            t_rows.push(SparseRow { cols, vals });

            for t in 1..s {
                t_rows.push(SparseRow {
                    cols: vec![block_start + t - 1],
                    vals: vec![1.0],
                });
            }
        }

        for u in 0..k_order {
            let mut cols = Vec::with_capacity(2);
            let mut vals = Vec::with_capacity(2);
            if u < ar_reduced.len() && ar_reduced[u] != 0.0 {
                cols.push(n_diff);
                vals.push(ar_reduced[u]);
            }
            if u + 1 < k_order {
                cols.push(n_diff + u + 1);
                vals.push(1.0);
            }
            t_rows.push(SparseRow { cols, vals });
        }

        let mut r_nz = Vec::with_capacity(ma_reduced.len() + 1);
        r_nz.push((n_diff, 1.0));
        for (i, &c) in ma_reduced.iter().enumerate() {
            if c != 0.0 {
                r_nz.push((n_diff + 1 + i, c));
            }
        }

        let loglikelihood_burn = if stationary_init { n_diff } else { k_states };

        Ok(Self {
            k_states,
            n_diff,
            k_order,
            z_ones,
            t_rows,
            r_nz,
            ar_reduced,
            q_var,
            loglikelihood_burn,
            diffuse_var: 1e6,
            stationary_init,
            trend,
            trend_params: trend_params.to_vec(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multiplies_seasonal_ma_polynomials_correctly() {
        let ma = [-0.62, 0.14];
        let sma = [-0.48];
        let reduced = multiply_ma_polynomials(&ma, &sma, 12);
        assert_eq!(reduced.len(), 14);
        assert!((reduced[0] - (-0.62)).abs() < 1e-15);
        assert!((reduced[1] - 0.14).abs() < 1e-15);
        for &z in &reduced[2..11] {
            assert_eq!(z, 0.0);
        }
        assert!((reduced[11] - (-0.48)).abs() < 1e-15);
        assert!((reduced[12] - 0.2976).abs() < 1e-15);
        assert!((reduced[13] - (-0.0672)).abs() < 1e-15);
    }

    #[test]
    fn builds_wineind_state_space_dimensions() {
        let order = SarimaOrder::new((0, 1, 2), (0, 1, 1, 12)).unwrap();
        let ss = SarimaStateSpace::build(order, &[], &[-0.62, 0.14], &[], &[-0.48], 4.5e6, false)
            .unwrap();
        assert_eq!(ss.k_states, 28);
        assert_eq!(ss.z_ones, vec![0, 12, 13]);
        assert_eq!(ss.r_nz.len(), 6);
        assert_eq!(ss.loglikelihood_burn, 28);
    }

    #[test]
    fn trend_parsing_eval_and_error_validation() {
        assert_eq!(Trend::parse("n").unwrap().k_trend(), 0);
        assert_eq!(Trend::parse("c").unwrap().k_trend(), 1);
        assert_eq!(Trend::parse("t").unwrap().k_trend(), 1);
        assert_eq!(Trend::parse("ct").unwrap().k_trend(), 2);
        assert!(Trend::parse("invalid").is_err());

        assert_eq!(Trend::None.eval(&[], 5), 0.0);
        assert_eq!(Trend::Constant.eval(&[2.5], 5), 2.5);
        assert_eq!(Trend::Linear.eval(&[0.5], 5), 3.0);
        assert_eq!(Trend::ConstantLinear.eval(&[1.0, 0.5], 5), 4.0);

        // Invalid seasonal order (s < 2 when seasonal terms > 0)
        let bad = SarimaOrder::new((1, 0, 0), (1, 0, 0, 1));
        assert!(bad.is_err());
        assert!(!bad.unwrap_err().to_string().is_empty());

        // Invalid param lengths and sigma2
        let ord = SarimaOrder::new((1, 0, 1), (0, 0, 0, 0)).unwrap();
        assert!(SarimaStateSpace::build(ord, &[], &[0.2], &[], &[], 1.0, false).is_err());
        assert!(SarimaStateSpace::build(ord, &[0.5], &[], &[], &[], 1.0, false).is_err());
        assert!(SarimaStateSpace::build(ord, &[0.5], &[0.2], &[], &[], -1.0, false).is_err());
        assert!(
            SarimaStateSpace::build_full(
                ord,
                &[0.5],
                &[0.2],
                &[],
                &[],
                1.0,
                false,
                true,
                Trend::Constant,
                &[],
            )
            .is_err()
        );
        // Display impls for all error variants
        let _ = SarimaError::EmptySeries.to_string();
        let _ = SarimaError::InvalidSigma2(-1.0).to_string();
        let _ = SarimaError::NumericalFailure("x".into()).to_string();
    }
}
