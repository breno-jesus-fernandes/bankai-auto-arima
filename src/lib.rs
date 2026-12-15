pub mod fit;
pub mod kalman;
pub mod linalg;
pub mod optimizer;
pub mod sarima;
pub mod search;
pub mod stationarity;
pub mod transforms;

use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::fit::{SarimaxFitResult, fit_sarimax, predict_sarimax};
use crate::kalman::sarima_loglike_eval;
use crate::sarima::{SarimaOrder, SarimaStateSpace, Trend};
use crate::search::{InfoCriterion, InterceptMode, SearchConfig, run_search};

#[pyfunction]
#[pyo3(signature = (endog, order, seasonal_order, ar_params, ma_params, sar_params, sma_params, sigma2, concentrate_scale=false, simple_differencing=false))]
#[allow(clippy::too_many_arguments)]
fn sarima_loglike<'py>(
    py: Python<'py>,
    endog: PyReadonlyArray1<'py, f64>,
    order: (usize, usize, usize),
    seasonal_order: (usize, usize, usize, usize),
    ar_params: Vec<f64>,
    ma_params: Vec<f64>,
    sar_params: Vec<f64>,
    sma_params: Vec<f64>,
    sigma2: f64,
    concentrate_scale: bool,
    simple_differencing: bool,
) -> PyResult<f64> {
    if simple_differencing {
        return Err(PyValueError::new_err(
            "simple_differencing=True is not yet implemented",
        ));
    }

    let endog_slice = endog.as_slice().map_err(|_| {
        PyValueError::new_err("endog must be a contiguous 1-D float64 NumPy array")
    })?;

    let sarima_order =
        SarimaOrder::new(order, seasonal_order).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let ss = SarimaStateSpace::build(
        sarima_order,
        &ar_params,
        &ma_params,
        &sar_params,
        &sma_params,
        sigma2,
        concentrate_scale,
    )
    .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let result = py.detach(|| sarima_loglike_eval(endog_slice, &ss, concentrate_scale));
    result.map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (endog, order=(1, 0, 0), seasonal_order=(0, 0, 0, 0), trend="n", exog=None, enforce_stationarity=true, enforce_invertibility=true, max_iter=120))]
#[allow(clippy::too_many_arguments)]
fn sarimax_fit<'py>(
    py: Python<'py>,
    endog: PyReadonlyArray1<'py, f64>,
    order: (usize, usize, usize),
    seasonal_order: (usize, usize, usize, usize),
    trend: &str,
    exog: Option<PyReadonlyArray2<'py, f64>>,
    enforce_stationarity: bool,
    enforce_invertibility: bool,
    max_iter: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let endog_slice = endog.as_slice().map_err(|_| {
        PyValueError::new_err("endog must be a contiguous 1-D float64 NumPy array")
    })?;
    let trend_enum = Trend::parse(trend).map_err(|e| PyValueError::new_err(e.to_string()))?;

    let exog_slice_and_cols = match exog.as_ref() {
        Some(arr) => {
            let cols = arr.shape()[1];
            let s = arr.as_slice().map_err(|_| {
                PyValueError::new_err("exog must be a contiguous 2-D float64 NumPy array")
            })?;
            Some((s, cols))
        }
        None => None,
    };

    let res = py
        .detach(|| {
            fit_sarimax(
                endog_slice,
                exog_slice_and_cols,
                order,
                seasonal_order,
                trend_enum,
                enforce_stationarity,
                enforce_invertibility,
                max_iter,
            )
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let d = PyDict::new(py);
    d.set_item("order", res.order)?;
    d.set_item("seasonal_order", res.seasonal_order)?;
    d.set_item("trend", res.trend.as_str())?;
    d.set_item("trend_params", PyArray1::from_vec(py, res.trend_params))?;
    d.set_item("exog_params", PyArray1::from_vec(py, res.exog_params))?;
    d.set_item("ar_params", PyArray1::from_vec(py, res.ar_params))?;
    d.set_item("ma_params", PyArray1::from_vec(py, res.ma_params))?;
    d.set_item("sar_params", PyArray1::from_vec(py, res.sar_params))?;
    d.set_item("sma_params", PyArray1::from_vec(py, res.sma_params))?;
    d.set_item("sigma2", res.sigma2)?;
    d.set_item("llf", res.llf)?;
    d.set_item("aic", res.aic)?;
    d.set_item("aicc", res.aicc)?;
    d.set_item("bic", res.bic)?;
    d.set_item("hqic", res.hqic)?;
    d.set_item("nobs", res.nobs)?;
    d.set_item("nobs_effective", res.nobs_effective)?;
    d.set_item("k_params", res.k_params)?;
    d.set_item("residuals", PyArray1::from_vec(py, res.residuals))?;
    d.set_item("predicted_mean", PyArray1::from_vec(py, res.predicted_mean))?;
    d.set_item("final_a", PyArray1::from_vec(py, res.final_a))?;
    d.set_item("final_p", PyArray1::from_vec(py, res.final_p))?;
    d.set_item("converged", res.converged)?;
    d.set_item("n_iter", res.n_iter)?;
    d.set_item("n_evals", res.n_evals)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (fit_dict, n_periods=10, exog=None, alpha=0.05))]
fn sarimax_predict<'py>(
    py: Python<'py>,
    fit_dict: &Bound<'py, PyDict>,
    n_periods: usize,
    exog: Option<PyReadonlyArray2<'py, f64>>,
    alpha: f64,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>)> {
    let get_item = |key: &str| {
        fit_dict
            .get_item(key)?
            .ok_or_else(|| PyValueError::new_err(format!("missing key '{key}' in fit_dict")))
    };

    let order: (usize, usize, usize) = get_item("order")?.extract()?;
    let seasonal_order: (usize, usize, usize, usize) = get_item("seasonal_order")?.extract()?;
    let trend_str: String = get_item("trend")?.extract()?;
    let trend = Trend::parse(&trend_str).map_err(|e| PyValueError::new_err(e.to_string()))?;

    let trend_params: Vec<f64> = get_item("trend_params")?.extract::<PyReadonlyArray1<'py, f64>>()?.as_slice()?.to_vec();
    let exog_params: Vec<f64> = get_item("exog_params")?.extract::<PyReadonlyArray1<'py, f64>>()?.as_slice()?.to_vec();
    let ar_params: Vec<f64> = get_item("ar_params")?.extract::<PyReadonlyArray1<'py, f64>>()?.as_slice()?.to_vec();
    let ma_params: Vec<f64> = get_item("ma_params")?.extract::<PyReadonlyArray1<'py, f64>>()?.as_slice()?.to_vec();
    let sar_params: Vec<f64> = get_item("sar_params")?.extract::<PyReadonlyArray1<'py, f64>>()?.as_slice()?.to_vec();
    let sma_params: Vec<f64> = get_item("sma_params")?.extract::<PyReadonlyArray1<'py, f64>>()?.as_slice()?.to_vec();
    let sigma2: f64 = get_item("sigma2")?.extract()?;
    let final_a: Vec<f64> = get_item("final_a")?.extract::<PyReadonlyArray1<'py, f64>>()?.as_slice()?.to_vec();
    let final_p: Vec<f64> = get_item("final_p")?.extract::<PyReadonlyArray1<'py, f64>>()?.as_slice()?.to_vec();
    let nobs: usize = get_item("nobs")?.extract()?;

    let exog_slice_and_cols = match exog.as_ref() {
        Some(arr) => {
            let cols = arr.shape()[1];
            let s = arr.as_slice().map_err(|_| {
                PyValueError::new_err("exog must be a contiguous 2-D float64 NumPy array")
            })?;
            Some((s, cols))
        }
        None => None,
    };

    let (means, lower, upper) = py
        .detach(|| {
            predict_sarimax(
                order,
                seasonal_order,
                trend,
                &trend_params,
                &exog_params,
                &ar_params,
                &ma_params,
                &sar_params,
                &sma_params,
                sigma2,
                &final_a,
                &final_p,
                nobs,
                n_periods,
                exog_slice_and_cols,
                alpha,
            )
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let mean_arr = PyArray1::from_vec(py, means);
    let mut ci_rows = Vec::with_capacity(n_periods);
    for (lo, hi) in lower.into_iter().zip(upper.into_iter()) {
        ci_rows.push(vec![lo, hi]);
    }
    let ci_arr = PyArray2::from_vec2(py, &ci_rows)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;

    Ok((mean_arr, ci_arr))
}

#[pyfunction]
#[pyo3(signature = (x, alpha=0.05, test="kpss", max_d=2))]
fn ndiffs<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    alpha: f64,
    test: &str,
    max_d: usize,
) -> PyResult<usize> {
    let slice = x
        .as_slice()
        .map_err(|_| PyValueError::new_err("x must be a contiguous 1-D float64 NumPy array"))?;
    let test_owned = test.to_string();
    py.detach(|| stationarity::ndiffs(slice, alpha, &test_owned, max_d))
        .map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (x, m, max_D=1, test="ocsb"))]
#[allow(non_snake_case)]
fn nsdiffs<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    m: usize,
    max_D: usize,
    test: &str,
) -> PyResult<usize> {
    let slice = x
        .as_slice()
        .map_err(|_| PyValueError::new_err("x must be a contiguous 1-D float64 NumPy array"))?;
    let test_owned = test.to_string();
    py.detach(|| stationarity::nsdiffs(slice, m, max_D, &test_owned))
        .map_err(PyValueError::new_err)
}

fn fit_result_to_pydict<'py>(
    py: Python<'py>,
    res: SarimaxFitResult,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("order", res.order)?;
    d.set_item("seasonal_order", res.seasonal_order)?;
    d.set_item("trend", res.trend.as_str())?;
    d.set_item("trend_params", PyArray1::from_vec(py, res.trend_params))?;
    d.set_item("exog_params", PyArray1::from_vec(py, res.exog_params))?;
    d.set_item("ar_params", PyArray1::from_vec(py, res.ar_params))?;
    d.set_item("ma_params", PyArray1::from_vec(py, res.ma_params))?;
    d.set_item("sar_params", PyArray1::from_vec(py, res.sar_params))?;
    d.set_item("sma_params", PyArray1::from_vec(py, res.sma_params))?;
    d.set_item("sigma2", res.sigma2)?;
    d.set_item("llf", res.llf)?;
    d.set_item("aic", res.aic)?;
    d.set_item("aicc", res.aicc)?;
    d.set_item("bic", res.bic)?;
    d.set_item("hqic", res.hqic)?;
    d.set_item("nobs", res.nobs)?;
    d.set_item("nobs_effective", res.nobs_effective)?;
    d.set_item("k_params", res.k_params)?;
    d.set_item("residuals", PyArray1::from_vec(py, res.residuals))?;
    d.set_item("predicted_mean", PyArray1::from_vec(py, res.predicted_mean))?;
    d.set_item("final_a", PyArray1::from_vec(py, res.final_a))?;
    d.set_item("final_p", PyArray1::from_vec(py, res.final_p))?;
    d.set_item("converged", res.converged)?;
    d.set_item("n_iter", res.n_iter)?;
    d.set_item("n_evals", res.n_evals)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (
    endog,
    exog=None,
    start_p=2,
    d=0,
    start_q=2,
    max_p=5,
    max_q=5,
    start_P=1,
    D=0,
    start_Q=1,
    max_P=2,
    max_Q=2,
    max_order=5,
    m=1,
    seasonal=true,
    stepwise=true,
    random=false,
    n_fits=10,
    random_state=42,
    information_criterion="aic",
    with_intercept="auto",
    enforce_stationarity=true,
    enforce_invertibility=true,
    max_iter=80,
    n_jobs=1,
    out_of_sample_size=0,
    scoring="mse",
    max_steps=None,
    max_dur=None,
    return_valid_fits=false
))]
#[allow(clippy::too_many_arguments, non_snake_case)]
fn sarimax_search<'py>(
    py: Python<'py>,
    endog: PyReadonlyArray1<'py, f64>,
    exog: Option<PyReadonlyArray2<'py, f64>>,
    start_p: usize,
    d: usize,
    start_q: usize,
    max_p: usize,
    max_q: usize,
    start_P: usize,
    D: usize,
    start_Q: usize,
    max_P: usize,
    max_Q: usize,
    max_order: Option<usize>,
    m: usize,
    seasonal: bool,
    stepwise: bool,
    random: bool,
    n_fits: usize,
    random_state: u64,
    information_criterion: &str,
    with_intercept: &str,
    enforce_stationarity: bool,
    enforce_invertibility: bool,
    max_iter: usize,
    n_jobs: isize,
    out_of_sample_size: usize,
    scoring: &str,
    max_steps: Option<usize>,
    max_dur: Option<f64>,
    return_valid_fits: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let endog_slice = endog.as_slice().map_err(|_| {
        PyValueError::new_err("endog must be a contiguous 1-D float64 NumPy array")
    })?;
    let exog_slice_and_cols = match exog.as_ref() {
        Some(arr) => {
            let cols = arr.shape()[1];
            let s = arr.as_slice().map_err(|_| {
                PyValueError::new_err("exog must be a contiguous 2-D float64 NumPy array")
            })?;
            Some((s, cols))
        }
        None => None,
    };

    let ic = InfoCriterion::parse(information_criterion)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let intercept = InterceptMode::parse(with_intercept)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let cfg = SearchConfig {
        start_p,
        d,
        start_q,
        max_p,
        max_q,
        start_sp: start_P,
        sd: D,
        start_sq: start_Q,
        max_sp: max_P,
        max_sq: max_Q,
        max_order,
        m,
        seasonal,
        stepwise,
        random,
        n_fits,
        random_state,
        information_criterion: ic,
        with_intercept: intercept,
        enforce_stationarity,
        enforce_invertibility,
        max_iter,
        n_jobs,
        out_of_sample_size,
        scoring_mae: scoring.eq_ignore_ascii_case("mae"),
        max_steps,
        max_dur_secs: max_dur,
        return_valid_fits,
    };

    let search_res = py
        .detach(|| run_search(endog_slice, exog_slice_and_cols, &cfg))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let out = fit_result_to_pydict(py, search_res.best)?;
    out.set_item("best_score", search_res.best_score)?;
    out.set_item("n_models_evaluated", search_res.n_models_evaluated)?;
    if return_valid_fits {
        let list = PyList::empty(py);
        for fit in search_res.valid_fits {
            list.append(fit_result_to_pydict(py, fit)?)?;
        }
        out.set_item("valid_fits", list)?;
    }
    Ok(out)
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(sarima_loglike, m)?)?;
    m.add_function(wrap_pyfunction!(sarimax_fit, m)?)?;
    m.add_function(wrap_pyfunction!(sarimax_predict, m)?)?;
    m.add_function(wrap_pyfunction!(sarimax_search, m)?)?;
    m.add_function(wrap_pyfunction!(ndiffs, m)?)?;
    m.add_function(wrap_pyfunction!(nsdiffs, m)?)?;
    Ok(())
}
