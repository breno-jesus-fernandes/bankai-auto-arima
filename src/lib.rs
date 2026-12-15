pub mod kalman;
pub mod linalg;
pub mod sarima;
pub mod stationarity;

use numpy::PyReadonlyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::kalman::sarima_loglike_eval;
use crate::sarima::{SarimaOrder, SarimaStateSpace};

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

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(sarima_loglike, m)?)?;
    m.add_function(wrap_pyfunction!(ndiffs, m)?)?;
    m.add_function(wrap_pyfunction!(nsdiffs, m)?)?;
    Ok(())
}
