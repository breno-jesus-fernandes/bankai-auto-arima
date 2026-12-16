//! Zero-copy multi-series panel engine backed by Rayon shared-memory parallelism.
//!
//! Accepts a single contiguous flattened `y_flat: &[f64]` array and group offset array
//! `indptr: &[usize]` (length `n_series + 1`), releasing the Python GIL once and fitting
//! / forecasting all series in parallel across CPU cores with zero IPC or pickling.

use rayon::prelude::*;

use crate::fast_arima::{FastArimaModel, FastAutoArimaConfig, fit_auto_arima_single};
use crate::sarima::SarimaError;

pub struct PanelForecastOutput {
    pub means: Vec<f64>,
    pub intervals: Vec<f64>,
    pub fitted: Vec<f64>,
    pub orders: Vec<(usize, usize, usize)>,
    pub seasonal_orders: Vec<(usize, usize, usize, usize)>,
}

fn run_in_pool<T, F>(n_jobs: isize, f: F) -> T
where
    T: Send,
    F: FnOnce() -> T + Send,
{
    if n_jobs <= 0 {
        f()
    } else {
        let threads = n_jobs as usize;
        match rayon::ThreadPoolBuilder::new().num_threads(threads).build() {
            Ok(pool) => pool.install(f),
            Err(_) => f(),
        }
    }
}

/// Fit `AutoARIMA` across all series in a zero-copy flattened panel `(y_flat, indptr)`.
pub fn panel_fit(
    y_flat: &[f64],
    indptr: &[usize],
    cfg: &FastAutoArimaConfig,
    n_jobs: isize,
) -> Result<Vec<FastArimaModel>, SarimaError> {
    if indptr.len() < 2 {
        return Err(SarimaError::EmptySeries);
    }
    let n_series = indptr.len() - 1;
    if indptr[n_series] > y_flat.len() {
        return Err(SarimaError::InvalidOrder(format!(
            "indptr tail {} exceeds y_flat length {}",
            indptr[n_series],
            y_flat.len()
        )));
    }

    if n_series == 1 {
        let y = &y_flat[indptr[0]..indptr[1]];
        let parallel_cands = n_jobs != 1;
        let model = run_in_pool(n_jobs, || fit_auto_arima_single(y, cfg, parallel_cands))?;
        return Ok(vec![model]);
    }

    if n_jobs == 1 {
        let mut models = Vec::with_capacity(n_series);
        for i in 0..n_series {
            let y = &y_flat[indptr[i]..indptr[i + 1]];
            models.push(fit_auto_arima_single(y, cfg, false)?);
        }
        return Ok(models);
    }

    run_in_pool(n_jobs, || {
        (0..n_series)
            .into_par_iter()
            .map(|i| {
                let y = &y_flat[indptr[i]..indptr[i + 1]];
                fit_auto_arima_single(y, cfg, false)
            })
            .collect()
    })
}

/// Fit and forecast `h` steps ahead across all series in a zero-copy flattened panel.
pub fn panel_fit_predict(
    y_flat: &[f64],
    indptr: &[usize],
    h: usize,
    levels: &[f64],
    cfg: &FastAutoArimaConfig,
    n_jobs: isize,
    return_fitted: bool,
) -> Result<PanelForecastOutput, SarimaError> {
    let models = panel_fit(y_flat, indptr, cfg, n_jobs)?;
    let n_series = models.len();
    let n_lvl = levels.len();

    let mut means = Vec::with_capacity(n_series * h);
    let mut intervals = Vec::with_capacity(n_series * h * 2 * n_lvl);
    let mut orders = Vec::with_capacity(n_series);
    let mut seasonal_orders = Vec::with_capacity(n_series);
    let mut fitted = if return_fitted {
        Vec::with_capacity(y_flat.len())
    } else {
        Vec::new()
    };

    for m in &models {
        let (fc_m, fc_ci) = m.predict(h, levels);
        means.extend_from_slice(&fc_m);
        intervals.extend_from_slice(&fc_ci);
        orders.push(m.order);
        seasonal_orders.push(m.seasonal_order);
        if return_fitted {
            fitted.extend_from_slice(&m.fitted);
        }
    }

    Ok(PanelForecastOutput {
        means,
        intervals,
        fitted,
        orders,
        seasonal_orders,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn panel_fit_predict_matches_serial_and_parallel() {
        let mut y_flat = Vec::new();
        let mut indptr = vec![0usize];
        for s_idx in 0..4 {
            for t in 0..48 {
                let tf = t as f64;
                let val = 20.0
                    + (s_idx as f64) * 5.0
                    + 0.3 * tf
                    + 3.0 * (2.0 * std::f64::consts::PI * tf / 4.0).sin()
                    + ((t * (s_idx + 3)) % 7) as f64 * 0.1;
                y_flat.push(val);
            }
            indptr.push(y_flat.len());
        }
        let cfg = FastAutoArimaConfig {
            season_length: 4,
            max_p: 2,
            max_q: 2,
            ..FastAutoArimaConfig::default()
        };
        let serial = panel_fit_predict(&y_flat, &indptr, 4, &[80.0, 95.0], &cfg, 1, true).unwrap();
        let parallel =
            panel_fit_predict(&y_flat, &indptr, 4, &[80.0, 95.0], &cfg, -1, true).unwrap();

        assert_eq!(serial.means.len(), 16);
        assert_eq!(serial.intervals.len(), 16 * 4);
        assert_eq!(serial.fitted.len(), y_flat.len());
        assert_eq!(serial.orders, parallel.orders);
        for (a, b) in serial.means.iter().zip(parallel.means.iter()) {
            assert!((a - b).abs() < 1e-12);
        }

        // Single-series panel + explicit n_jobs=2 thread pool + return_fitted=false
        let single =
            panel_fit_predict(&y_flat[..48], &[0, 48], 3, &[], &cfg, 2, false).unwrap();
        assert_eq!(single.means.len(), 3);
        assert!(single.fitted.is_empty());

        // Error paths on invalid indptr
        assert!(panel_fit(&y_flat, &[0], &cfg, 1).is_err());
        assert!(panel_fit(&y_flat, &[0, y_flat.len() + 10], &cfg, 1).is_err());
    }
}
