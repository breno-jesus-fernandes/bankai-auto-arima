//! Model selection engine: deterministic Hyndman-Khandakar / pmdarima stepwise search,
//! grid search, and random search with Rayon parallel candidate evaluation.

use std::collections::HashSet;
use std::time::Instant;

use rayon::prelude::*;

use crate::fit::{SarimaxFitResult, fit_sarimax, predict_sarimax};
use crate::sarima::{SarimaError, Trend};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CandidateSpec {
    pub p: usize,
    pub d: usize,
    pub q: usize,
    pub sp: usize,
    pub sd: usize,
    pub sq: usize,
    pub s: usize,
    pub with_intercept: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InfoCriterion {
    Aic,
    Aicc,
    Bic,
    Hqic,
    Oob,
}

impl InfoCriterion {
    pub fn parse(s: &str) -> Result<Self, SarimaError> {
        match s.to_lowercase().as_str() {
            "aic" => Ok(Self::Aic),
            "aicc" => Ok(Self::Aicc),
            "bic" => Ok(Self::Bic),
            "hqic" => Ok(Self::Hqic),
            "oob" => Ok(Self::Oob),
            other => Err(SarimaError::InvalidOrder(format!(
                "unsupported information_criterion '{other}'"
            ))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterceptMode {
    Auto,
    True,
    False,
}

impl InterceptMode {
    pub fn parse(s: &str) -> Result<Self, SarimaError> {
        match s.to_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "true" | "c" => Ok(Self::True),
            "false" | "n" => Ok(Self::False),
            other => Err(SarimaError::InvalidOrder(format!(
                "unsupported with_intercept '{other}'"
            ))),
        }
    }
}

#[derive(Debug, Clone)]
pub struct SearchConfig {
    pub start_p: usize,
    pub d: usize,
    pub start_q: usize,
    pub max_p: usize,
    pub max_q: usize,
    pub start_sp: usize,
    pub sd: usize,
    pub start_sq: usize,
    pub max_sp: usize,
    pub max_sq: usize,
    pub max_order: Option<usize>,
    pub m: usize,
    pub seasonal: bool,
    pub stepwise: bool,
    pub random: bool,
    pub n_fits: usize,
    pub random_state: u64,
    pub information_criterion: InfoCriterion,
    pub with_intercept: InterceptMode,
    pub enforce_stationarity: bool,
    pub enforce_invertibility: bool,
    pub max_iter: usize,
    pub n_jobs: isize,
    pub out_of_sample_size: usize,
    pub scoring_mae: bool,
    pub max_steps: Option<usize>,
    pub max_dur_secs: Option<f64>,
    pub return_valid_fits: bool,
}

#[derive(Debug, Clone)]
pub struct SearchResult {
    pub best: SarimaxFitResult,
    pub best_score: f64,
    pub n_models_evaluated: usize,
    pub valid_fits: Vec<SarimaxFitResult>,
}

fn score_fit(
    fit: &SarimaxFitResult,
    ic: InfoCriterion,
    endog: &[f64],
    exog: Option<(&[f64], usize)>,
    oob_size: usize,
    scoring_mae: bool,
) -> f64 {
    match ic {
        InfoCriterion::Aic => fit.aic,
        InfoCriterion::Aicc => fit.aicc,
        InfoCriterion::Bic => fit.bic,
        InfoCriterion::Hqic => fit.hqic,
        InfoCriterion::Oob => {
            if oob_size == 0 || oob_size >= endog.len() {
                return fit.aic;
            }
            let train_len = endog.len() - oob_size;
            let future_exog = exog.map(|(data, cols)| (&data[train_len * cols..], cols));
            let pred = match predict_sarimax(
                fit.order,
                fit.seasonal_order,
                fit.trend,
                &fit.trend_params,
                &fit.exog_params,
                &fit.ar_params,
                &fit.ma_params,
                &fit.sar_params,
                &fit.sma_params,
                fit.sigma2,
                &fit.final_a,
                &fit.final_p,
                fit.nobs,
                oob_size,
                future_exog,
                0.05,
            ) {
                Ok((m, _, _)) => m,
                Err(_) => return f64::INFINITY,
            };
            let actual = &endog[train_len..];
            let sum: f64 = actual
                .iter()
                .zip(pred.iter())
                .map(|(&a, &p)| {
                    let e = a - p;
                    if scoring_mae { e.abs() } else { e * e }
                })
                .sum();
            sum / (oob_size as f64)
        }
    }
}

fn eval_candidate(
    spec: CandidateSpec,
    endog: &[f64],
    exog: Option<(&[f64], usize)>,
    cfg: &SearchConfig,
) -> Option<(CandidateSpec, SarimaxFitResult, f64)> {
    let train_end = if cfg.out_of_sample_size > 0 && cfg.out_of_sample_size < endog.len() {
        endog.len() - cfg.out_of_sample_size
    } else {
        endog.len()
    };
    let y_train = &endog[..train_end];
    let x_train = exog.map(|(data, cols)| (&data[..train_end * cols], cols));

    let trend = if spec.with_intercept {
        Trend::Constant
    } else {
        Trend::None
    };

    let fit = fit_sarimax(
        y_train,
        x_train,
        (spec.p, spec.d, spec.q),
        (spec.sp, spec.sd, spec.sq, spec.s),
        trend,
        cfg.enforce_stationarity,
        cfg.enforce_invertibility,
        cfg.max_iter,
    )
    .ok()?;

    let score = score_fit(
        &fit,
        cfg.information_criterion,
        endog,
        exog,
        cfg.out_of_sample_size,
        cfg.scoring_mae,
    );
    if !score.is_finite() {
        return None;
    }
    Some((spec, fit, score))
}

fn eval_batch(
    candidates: &[CandidateSpec],
    endog: &[f64],
    exog: Option<(&[f64], usize)>,
    cfg: &SearchConfig,
) -> Vec<Option<(CandidateSpec, SarimaxFitResult, f64)>> {
    if candidates.is_empty() {
        return Vec::new();
    }
    if cfg.n_jobs == 1 || candidates.len() == 1 {
        candidates
            .iter()
            .map(|&spec| eval_candidate(spec, endog, exog, cfg))
            .collect()
    } else if cfg.n_jobs < 0 {
        candidates
            .par_iter()
            .map(|&spec| eval_candidate(spec, endog, exog, cfg))
            .collect()
    } else {
        let threads = cfg.n_jobs as usize;
        match rayon::ThreadPoolBuilder::new().num_threads(threads).build() {
            Ok(pool) => pool.install(|| {
                candidates
                    .par_iter()
                    .map(|&spec| eval_candidate(spec, endog, exog, cfg))
                    .collect()
            }),
            Err(_) => candidates
                .par_iter()
                .map(|&spec| eval_candidate(spec, endog, exog, cfg))
                .collect(),
        }
    }
}

#[inline]
fn within_bounds(spec: CandidateSpec, cfg: &SearchConfig) -> bool {
    if spec.p > cfg.max_p || spec.q > cfg.max_q {
        return false;
    }
    if cfg.seasonal {
        if spec.sp > cfg.max_sp || spec.sq > cfg.max_sq {
            return false;
        }
    } else if spec.sp > 0 || spec.sq > 0 {
        return false;
    }
    if !cfg.stepwise
        && let Some(max_ord) = cfg.max_order
        && spec.p + spec.q + spec.sp + spec.sq > max_ord
    {
        return false;
    }
    true
}

/// Deterministic SplitMix64 shuffle for `random=True`.
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

pub fn run_search(
    endog: &[f64],
    exog: Option<(&[f64], usize)>,
    cfg: &SearchConfig,
) -> Result<SearchResult, SarimaError> {
    if endog.is_empty() {
        return Err(SarimaError::EmptySeries);
    }

    let s = if cfg.seasonal && cfg.m >= 2 { cfg.m } else { 0 };
    let sd = if s >= 2 { cfg.sd } else { 0 };

    let default_intercept = match cfg.with_intercept {
        InterceptMode::True => true,
        InterceptMode::False => false,
        InterceptMode::Auto => (cfg.d + sd) <= 1,
    };

    if !cfg.stepwise {
        // Grid or random search
        let max_sp = if s >= 2 { cfg.max_sp } else { 0 };
        let max_sq = if s >= 2 { cfg.max_sq } else { 0 };
        let mut grid = Vec::new();
        for p in 0..=cfg.max_p {
            for q in 0..=cfg.max_q {
                for sp in 0..=max_sp {
                    for sq in 0..=max_sq {
                        let spec = CandidateSpec {
                            p,
                            d: cfg.d,
                            q,
                            sp,
                            sd,
                            sq,
                            s,
                            with_intercept: default_intercept,
                        };
                        if within_bounds(spec, cfg) {
                            grid.push(spec);
                        }
                    }
                }
            }
        }

        if cfg.random && cfg.n_fits < grid.len() {
            let mut rng = cfg.random_state;
            for i in (1..grid.len()).rev() {
                let j = (splitmix64(&mut rng) as usize) % (i + 1);
                grid.swap(i, j);
            }
            grid.truncate(cfg.n_fits);
        }

        let results = eval_batch(&grid, endog, exog, cfg);
        let n_eval = grid.len();
        let mut best: Option<(SarimaxFitResult, f64)> = None;
        let mut valid_fits = Vec::new();

        // Deterministic tie-breaking: strict `<` preserves grid order
        for (_, fit, score) in results.into_iter().flatten() {
            if cfg.return_valid_fits {
                valid_fits.push(fit.clone());
            }
            match &best {
                None => best = Some((fit, score)),
                Some((_, best_score)) if score < *best_score => best = Some((fit, score)),
                _ => {}
            }
        }

        let (best_fit, best_score) = best.ok_or_else(|| {
            SarimaError::NumericalFailure("no candidate ARIMA model converged".to_string())
        })?;
        return Ok(SearchResult {
            best: best_fit,
            best_score,
            n_models_evaluated: n_eval,
            valid_fits,
        });
    }

    // Deterministic Hyndman-Khandakar / pmdarima stepwise search
    let start_time = Instant::now();
    let mut visited: HashSet<CandidateSpec> = HashSet::new();
    let mut valid_fits = Vec::new();
    let mut n_evaluated = 0_usize;

    let make_spec = |p: usize, q: usize, sp: usize, sq: usize, c: bool| CandidateSpec {
        p,
        d: cfg.d,
        q,
        sp: if s >= 2 { sp } else { 0 },
        sd,
        sq: if s >= 2 { sq } else { 0 },
        s,
        with_intercept: c,
    };

    // Initial candidates matching pmdarima stepwise
    let mut initial = Vec::new();
    let p0 = cfg.start_p.min(cfg.max_p);
    let q0 = cfg.start_q.min(cfg.max_q);
    let sp0 = if s >= 2 { cfg.start_sp.min(cfg.max_sp) } else { 0 };
    let sq0 = if s >= 2 { cfg.start_sq.min(cfg.max_sq) } else { 0 };

    let seeds = [
        make_spec(p0, q0, sp0, sq0, default_intercept),
        make_spec(0, 0, 0, 0, default_intercept),
        make_spec(
            1.min(cfg.max_p),
            0,
            if s >= 2 { 1.min(cfg.max_sp) } else { 0 },
            0,
            default_intercept,
        ),
        make_spec(
            0,
            1.min(cfg.max_q),
            0,
            if s >= 2 { 1.min(cfg.max_sq) } else { 0 },
            default_intercept,
        ),
        make_spec(0, 0, 0, 0, false),
    ];

    for spec in seeds {
        if (cfg.with_intercept == InterceptMode::True && !spec.with_intercept)
            || (cfg.with_intercept == InterceptMode::False && spec.with_intercept)
        {
            continue;
        }
        if within_bounds(spec, cfg) && visited.insert(spec) {
            initial.push(spec);
        }
    }

    let init_results = eval_batch(&initial, endog, exog, cfg);
    n_evaluated += initial.len();

    let mut best: Option<(CandidateSpec, SarimaxFitResult, f64)> = None;
    for (spec, fit, score) in init_results.into_iter().flatten() {
        if cfg.return_valid_fits {
            valid_fits.push(fit.clone());
        }
        match &best {
            None => best = Some((spec, fit, score)),
            Some((_, _, best_score)) if score < *best_score => best = Some((spec, fit, score)),
            _ => {}
        }
    }

    let mut steps = 0_usize;
    while let Some((cur_spec, _, cur_best_score)) = best.as_ref() {
        if let Some(ms) = cfg.max_steps
            && steps >= ms
        {
            break;
        }
        if let Some(md) = cfg.max_dur_secs
            && start_time.elapsed().as_secs_f64() >= md
        {
            break;
        }
        steps += 1;

        let cur = *cur_spec;
        let mut neighbors: Vec<CandidateSpec> = Vec::with_capacity(20);

        let mut push_neighbor = |spec: CandidateSpec| {
            if within_bounds(spec, cfg) && visited.insert(spec) {
                neighbors.push(spec);
            }
        };

        // Seasonal variations
        if s >= 2 {
            if cur.sp > 0 {
                push_neighbor(make_spec(cur.p, cur.q, cur.sp - 1, cur.sq, cur.with_intercept));
            }
            push_neighbor(make_spec(cur.p, cur.q, cur.sp + 1, cur.sq, cur.with_intercept));
            if cur.sq > 0 {
                push_neighbor(make_spec(cur.p, cur.q, cur.sp, cur.sq - 1, cur.with_intercept));
            }
            push_neighbor(make_spec(cur.p, cur.q, cur.sp, cur.sq + 1, cur.with_intercept));
            if cur.sp > 0 && cur.sq > 0 {
                push_neighbor(make_spec(cur.p, cur.q, cur.sp - 1, cur.sq - 1, cur.with_intercept));
            }
            if cur.sp > 0 {
                push_neighbor(make_spec(cur.p, cur.q, cur.sp - 1, cur.sq + 1, cur.with_intercept));
            }
            if cur.sq > 0 {
                push_neighbor(make_spec(cur.p, cur.q, cur.sp + 1, cur.sq - 1, cur.with_intercept));
            }
            push_neighbor(make_spec(cur.p, cur.q, cur.sp + 1, cur.sq + 1, cur.with_intercept));
        }

        // Non-seasonal variations
        if cur.p > 0 {
            push_neighbor(make_spec(cur.p - 1, cur.q, cur.sp, cur.sq, cur.with_intercept));
        }
        push_neighbor(make_spec(cur.p + 1, cur.q, cur.sp, cur.sq, cur.with_intercept));
        if cur.q > 0 {
            push_neighbor(make_spec(cur.p, cur.q - 1, cur.sp, cur.sq, cur.with_intercept));
        }
        push_neighbor(make_spec(cur.p, cur.q + 1, cur.sp, cur.sq, cur.with_intercept));
        if cur.p > 0 && cur.q > 0 {
            push_neighbor(make_spec(cur.p - 1, cur.q - 1, cur.sp, cur.sq, cur.with_intercept));
        }
        if cur.p > 0 {
            push_neighbor(make_spec(cur.p - 1, cur.q + 1, cur.sp, cur.sq, cur.with_intercept));
        }
        if cur.q > 0 {
            push_neighbor(make_spec(cur.p + 1, cur.q - 1, cur.sp, cur.sq, cur.with_intercept));
        }
        push_neighbor(make_spec(cur.p + 1, cur.q + 1, cur.sp, cur.sq, cur.with_intercept));

        // Toggle intercept when auto
        if cfg.with_intercept == InterceptMode::Auto {
            push_neighbor(make_spec(cur.p, cur.q, cur.sp, cur.sq, !cur.with_intercept));
        }

        if neighbors.is_empty() {
            break;
        }

        let batch_res = eval_batch(&neighbors, endog, exog, cfg);
        n_evaluated += neighbors.len();

        let mut improved = false;
        let mut round_best_score = *cur_best_score;
        let mut round_best: Option<(CandidateSpec, SarimaxFitResult, f64)> = None;

        for (spec, fit, score) in batch_res.into_iter().flatten() {
            if cfg.return_valid_fits {
                valid_fits.push(fit.clone());
            }
            if score < round_best_score {
                round_best_score = score;
                round_best = Some((spec, fit, score));
                improved = true;
            }
        }

        if improved {
            best = round_best;
        } else {
            break;
        }
    }

    let (_, best_fit, best_score) = best.ok_or_else(|| {
        SarimaError::NumericalFailure("no candidate ARIMA model converged".to_string())
    })?;

    Ok(SearchResult {
        best: best_fit,
        best_score,
        n_models_evaluated: n_evaluated,
        valid_fits,
    })
}
