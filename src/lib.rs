pub mod kalman;
pub mod sarima;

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
            "simple_differencing=True is not yet implemented in Phase 0 spike",
        ));
    }

    // Zero-copy slice borrow from NumPy array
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

    // Release the GIL during numerical evaluation
    let result = py.detach(|| sarima_loglike_eval(endog_slice, &ss, concentrate_scale));
    result.map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(sarima_loglike, m)?)?;
    Ok(())
}
