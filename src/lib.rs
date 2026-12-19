pub mod companion_kalman;
pub mod css;
pub mod fast_arima;
pub mod kalman;
pub mod linalg;
pub mod optimizer;
pub mod panel;
pub mod sarima;
pub mod stationarity;
pub mod transforms;

use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::fast_arima::{
    EstimationMethod, FastArimaModel, FastAutoArimaConfig, FastIc, fit_arima_fixed,
    fit_auto_arima_single,
};
use crate::panel::{panel_fit, panel_fit_predict};

/// Rust-backed fitted panel of AutoARIMA models (lives in Rust memory for zero-overhead `predict`).
#[pyclass]
pub struct FittedPanel {
    models: Vec<FastArimaModel>,
}

#[pymethods]
impl FittedPanel {
    #[pyo3(signature = (h, levels=vec![]))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        h: usize,
        levels: Vec<f64>,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>)> {
        let n_series = self.models.len();
        let n_lvl = levels.len();
        let (means, intervals) = py.detach(|| {
            let mut m_all = Vec::with_capacity(n_series * h);
            let mut ci_all = Vec::with_capacity(n_series * h * 2 * n_lvl);
            for m in &self.models {
                let (fm, fci) = m.predict(h, &levels);
                m_all.extend_from_slice(&fm);
                ci_all.extend_from_slice(&fci);
            }
            (m_all, ci_all)
        });
        let mean_arr = PyArray1::from_vec(py, means);
        let ci_arr = flat_to_pyarray2(py, intervals, n_series * h, 2 * n_lvl)?;
        Ok((mean_arr, ci_arr))
    }

    fn fitted_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let total: usize = self.models.iter().map(|m| m.fitted.len()).sum();
        let mut out = Vec::with_capacity(total);
        for m in &self.models {
            out.extend_from_slice(&m.fitted);
        }
        PyArray1::from_vec(py, out)
    }

    fn orders<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        for m in &self.models {
            list.append((m.order, m.seasonal_order))?;
        }
        Ok(list)
    }

    /// Return per-series fitted metadata (orders, parameters, constant/drift, likelihood, ICs,
    /// and candidate model evaluation count) as a list of Python dicts.
    fn summary<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        for m in &self.models {
            let d = PyDict::new(py);
            d.set_item("order", m.order)?;
            d.set_item("seasonal_order", m.seasonal_order)?;
            d.set_item("ar", PyArray1::from_vec(py, m.ar.clone()))?;
            d.set_item("ma", PyArray1::from_vec(py, m.ma.clone()))?;
            d.set_item("sar", PyArray1::from_vec(py, m.sar.clone()))?;
            d.set_item("sma", PyArray1::from_vec(py, m.sma.clone()))?;
            d.set_item("constant", m.constant)?;
            d.set_item("has_constant", m.has_constant)?;
            d.set_item("llf", m.llf)?;
            d.set_item("sigma2", m.sigma2)?;
            d.set_item("aic", m.aic)?;
            d.set_item("aicc", m.aicc)?;
            d.set_item("bic", m.bic)?;
            d.set_item("n_models_evaluated", m.n_models_evaluated)?;
            list.append(d)?;
        }
        Ok(list)
    }
}

/// Rust-backed fitted single AutoARIMA model.
#[pyclass]
pub struct FittedAutoArima {
    model: FastArimaModel,
}

#[pymethods]
impl FittedAutoArima {
    #[getter]
    fn order(&self) -> (usize, usize, usize) {
        self.model.order
    }

    #[getter]
    fn seasonal_order(&self) -> (usize, usize, usize, usize) {
        self.model.seasonal_order
    }

    #[getter]
    fn aic(&self) -> f64 {
        self.model.aic
    }

    #[getter]
    fn aicc(&self) -> f64 {
        self.model.aicc
    }

    #[getter]
    fn bic(&self) -> f64 {
        self.model.bic
    }

    #[getter]
    fn sigma2(&self) -> f64 {
        self.model.sigma2
    }

    #[getter]
    fn llf(&self) -> f64 {
        self.model.llf
    }

    #[getter]
    fn ar<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.model.ar.clone())
    }

    #[getter]
    fn ma<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.model.ma.clone())
    }

    #[getter]
    fn sar<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.model.sar.clone())
    }

    #[getter]
    fn sma<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.model.sma.clone())
    }

    #[getter]
    fn constant(&self) -> f64 {
        self.model.constant
    }

    #[getter]
    fn has_constant(&self) -> bool {
        self.model.has_constant
    }

    #[getter]
    fn n_models_evaluated(&self) -> usize {
        self.model.n_models_evaluated
    }

    #[pyo3(signature = (h, levels=vec![]))]
    fn predict<'py>(
        &self,
        py: Python<'py>,
        h: usize,
        levels: Vec<f64>,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>)> {
        let n_lvl = levels.len();
        let (means, intervals) = py.detach(|| self.model.predict(h, &levels));
        let mean_arr = PyArray1::from_vec(py, means);
        let ci_arr = flat_to_pyarray2(py, intervals, h, 2 * n_lvl)?;
        Ok((mean_arr, ci_arr))
    }

    fn fitted_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        PyArray1::from_vec(py, self.model.fitted.clone())
    }
}

fn flat_to_pyarray2<'py>(
    py: Python<'py>,
    data: Vec<f64>,
    rows: usize,
    cols: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    if cols == 0 || rows == 0 {
        let empty: Vec<Vec<f64>> = Vec::new();
        return PyArray2::from_vec2(py, &empty).map_err(|e| PyValueError::new_err(e.to_string()));
    }
    let arr = ndarray::Array2::from_shape_vec((rows, cols), data)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(PyArray2::from_owned_array(py, arr))
}

#[allow(clippy::too_many_arguments)]
fn build_config(
    d: Option<usize>,
    sd: Option<usize>,
    max_p: usize,
    max_q: usize,
    max_sp: usize,
    max_sq: usize,
    max_order: usize,
    max_d: usize,
    max_sd: usize,
    start_p: usize,
    start_q: usize,
    start_sp: usize,
    start_sq: usize,
    stationary: bool,
    seasonal: bool,
    ic: &str,
    stepwise: bool,
    nmodels: usize,
    approximation: Option<bool>,
    truncate: Option<usize>,
    test: &str,
    seasonal_test: &str,
    allowdrift: bool,
    allowmean: bool,
    blambda: Option<f64>,
    biasadj: bool,
    season_length: usize,
    max_iter: usize,
) -> PyResult<FastAutoArimaConfig> {
    let ic_enum = FastIc::parse(ic).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(FastAutoArimaConfig {
        d,
        sd,
        max_p,
        max_q,
        max_sp,
        max_sq,
        max_order,
        max_d,
        max_sd,
        start_p,
        start_q,
        start_sp,
        start_sq,
        stationary,
        seasonal,
        ic: ic_enum,
        stepwise,
        nmodels,
        approximation,
        truncate,
        test: test.to_string(),
        seasonal_test: seasonal_test.to_string(),
        allowdrift,
        allowmean,
        blambda,
        biasadj,
        season_length,
        max_iter,
    })
}

#[pyfunction]
#[pyo3(signature = (
    y,
    d=None,
    D=None,
    max_p=5,
    max_q=5,
    max_P=2,
    max_Q=2,
    max_order=5,
    max_d=2,
    max_D=1,
    start_p=2,
    start_q=2,
    start_P=1,
    start_Q=1,
    stationary=false,
    seasonal=true,
    ic="aicc",
    stepwise=true,
    nmodels=94,
    approximation=None,
    truncate=None,
    test="kpss",
    seasonal_test="seas",
    allowdrift=true,
    allowmean=true,
    blambda=None,
    biasadj=false,
    season_length=1,
    max_iter=50,
    n_jobs=1
))]
#[allow(clippy::too_many_arguments, non_snake_case)]
fn auto_arima_fit_single<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    d: Option<usize>,
    D: Option<usize>,
    max_p: usize,
    max_q: usize,
    max_P: usize,
    max_Q: usize,
    max_order: usize,
    max_d: usize,
    max_D: usize,
    start_p: usize,
    start_q: usize,
    start_P: usize,
    start_Q: usize,
    stationary: bool,
    seasonal: bool,
    ic: &str,
    stepwise: bool,
    nmodels: usize,
    approximation: Option<bool>,
    truncate: Option<usize>,
    test: &str,
    seasonal_test: &str,
    allowdrift: bool,
    allowmean: bool,
    blambda: Option<f64>,
    biasadj: bool,
    season_length: usize,
    max_iter: usize,
    n_jobs: isize,
) -> PyResult<FittedAutoArima> {
    let slice = y
        .as_slice()
        .map_err(|_| PyValueError::new_err("y must be a contiguous 1-D float64 NumPy array"))?;
    let cfg = build_config(
        d,
        D,
        max_p,
        max_q,
        max_P,
        max_Q,
        max_order,
        max_d,
        max_D,
        start_p,
        start_q,
        start_P,
        start_Q,
        stationary,
        seasonal,
        ic,
        stepwise,
        nmodels,
        approximation,
        truncate,
        test,
        seasonal_test,
        allowdrift,
        allowmean,
        blambda,
        biasadj,
        season_length,
        max_iter,
    )?;
    let parallel_cands = n_jobs != 1;
    let model = py
        .detach(|| fit_auto_arima_single(slice, &cfg, parallel_cands))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(FittedAutoArima { model })
}

#[pyfunction]
#[pyo3(signature = (
    y_flat,
    indptr,
    d=None,
    D=None,
    max_p=5,
    max_q=5,
    max_P=2,
    max_Q=2,
    max_order=5,
    max_d=2,
    max_D=1,
    start_p=2,
    start_q=2,
    start_P=1,
    start_Q=1,
    stationary=false,
    seasonal=true,
    ic="aicc",
    stepwise=true,
    nmodels=94,
    approximation=None,
    truncate=None,
    test="kpss",
    seasonal_test="seas",
    allowdrift=true,
    allowmean=true,
    blambda=None,
    biasadj=false,
    season_length=1,
    max_iter=50,
    n_jobs=-1
))]
#[allow(clippy::too_many_arguments, non_snake_case)]
fn auto_arima_panel_fit<'py>(
    py: Python<'py>,
    y_flat: PyReadonlyArray1<'py, f64>,
    indptr: PyReadonlyArray1<'py, i64>,
    d: Option<usize>,
    D: Option<usize>,
    max_p: usize,
    max_q: usize,
    max_P: usize,
    max_Q: usize,
    max_order: usize,
    max_d: usize,
    max_D: usize,
    start_p: usize,
    start_q: usize,
    start_P: usize,
    start_Q: usize,
    stationary: bool,
    seasonal: bool,
    ic: &str,
    stepwise: bool,
    nmodels: usize,
    approximation: Option<bool>,
    truncate: Option<usize>,
    test: &str,
    seasonal_test: &str,
    allowdrift: bool,
    allowmean: bool,
    blambda: Option<f64>,
    biasadj: bool,
    season_length: usize,
    max_iter: usize,
    n_jobs: isize,
) -> PyResult<FittedPanel> {
    let y_slice = y_flat.as_slice().map_err(|_| {
        PyValueError::new_err("y_flat must be a contiguous 1-D float64 NumPy array")
    })?;
    let idx_slice = indptr
        .as_slice()
        .map_err(|_| PyValueError::new_err("indptr must be a contiguous 1-D int64 NumPy array"))?;
    let indptr_usize: Vec<usize> = idx_slice.iter().map(|&v| v as usize).collect();
    let cfg = build_config(
        d,
        D,
        max_p,
        max_q,
        max_P,
        max_Q,
        max_order,
        max_d,
        max_D,
        start_p,
        start_q,
        start_P,
        start_Q,
        stationary,
        seasonal,
        ic,
        stepwise,
        nmodels,
        approximation,
        truncate,
        test,
        seasonal_test,
        allowdrift,
        allowmean,
        blambda,
        biasadj,
        season_length,
        max_iter,
    )?;

    let models = py
        .detach(|| panel_fit(y_slice, &indptr_usize, &cfg, n_jobs))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(FittedPanel { models })
}

#[pyfunction]
#[pyo3(signature = (
    y_flat,
    indptr,
    h,
    levels=vec![],
    return_fitted=false,
    d=None,
    D=None,
    max_p=5,
    max_q=5,
    max_P=2,
    max_Q=2,
    max_order=5,
    max_d=2,
    max_D=1,
    start_p=2,
    start_q=2,
    start_P=1,
    start_Q=1,
    stationary=false,
    seasonal=true,
    ic="aicc",
    stepwise=true,
    nmodels=94,
    approximation=None,
    truncate=None,
    test="kpss",
    seasonal_test="seas",
    allowdrift=true,
    allowmean=true,
    blambda=None,
    biasadj=false,
    season_length=1,
    max_iter=50,
    n_jobs=-1
))]
#[allow(clippy::too_many_arguments, non_snake_case)]
fn auto_arima_panel_fit_predict<'py>(
    py: Python<'py>,
    y_flat: PyReadonlyArray1<'py, f64>,
    indptr: PyReadonlyArray1<'py, i64>,
    h: usize,
    levels: Vec<f64>,
    return_fitted: bool,
    d: Option<usize>,
    D: Option<usize>,
    max_p: usize,
    max_q: usize,
    max_P: usize,
    max_Q: usize,
    max_order: usize,
    max_d: usize,
    max_D: usize,
    start_p: usize,
    start_q: usize,
    start_P: usize,
    start_Q: usize,
    stationary: bool,
    seasonal: bool,
    ic: &str,
    stepwise: bool,
    nmodels: usize,
    approximation: Option<bool>,
    truncate: Option<usize>,
    test: &str,
    seasonal_test: &str,
    allowdrift: bool,
    allowmean: bool,
    blambda: Option<f64>,
    biasadj: bool,
    season_length: usize,
    max_iter: usize,
    n_jobs: isize,
) -> PyResult<Bound<'py, PyDict>> {
    let y_slice = y_flat.as_slice().map_err(|_| {
        PyValueError::new_err("y_flat must be a contiguous 1-D float64 NumPy array")
    })?;
    let idx_slice = indptr
        .as_slice()
        .map_err(|_| PyValueError::new_err("indptr must be a contiguous 1-D int64 NumPy array"))?;
    let indptr_usize: Vec<usize> = idx_slice.iter().map(|&v| v as usize).collect();
    let n_series = indptr_usize.len().saturating_sub(1);
    let n_lvl = levels.len();

    let cfg = build_config(
        d,
        D,
        max_p,
        max_q,
        max_P,
        max_Q,
        max_order,
        max_d,
        max_D,
        start_p,
        start_q,
        start_P,
        start_Q,
        stationary,
        seasonal,
        ic,
        stepwise,
        nmodels,
        approximation,
        truncate,
        test,
        seasonal_test,
        allowdrift,
        allowmean,
        blambda,
        biasadj,
        season_length,
        max_iter,
    )?;

    let out = py
        .detach(|| {
            panel_fit_predict(
                y_slice,
                &indptr_usize,
                h,
                &levels,
                &cfg,
                n_jobs,
                return_fitted,
            )
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;

    let dict = PyDict::new(py);
    dict.set_item("means", PyArray1::from_vec(py, out.means))?;
    dict.set_item(
        "intervals",
        flat_to_pyarray2(py, out.intervals, n_series * h, 2 * n_lvl)?,
    )?;
    if return_fitted {
        dict.set_item("fitted", PyArray1::from_vec(py, out.fitted))?;
    }
    let orders_list = PyList::empty(py);
    for (o, so) in out.orders.into_iter().zip(out.seasonal_orders.into_iter()) {
        orders_list.append((o, so))?;
    }
    dict.set_item("orders", orders_list)?;
    let _ = y_flat.shape(); // keep PyUntypedArrayMethods used cleanly
    Ok(dict)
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
#[pyo3(signature = (x, m, max_D=1, test="seas"))]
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

#[pyfunction]
#[pyo3(signature = (
    y,
    order=(0, 0, 0),
    seasonal_order=(0, 0, 0, 0),
    include_mean=true,
    include_drift=false,
    method="CSS-ML",
    blambda=None,
    biasadj=false,
    max_iter=50
))]
#[allow(clippy::too_many_arguments)]
fn arima_fit_fixed<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    order: (usize, usize, usize),
    seasonal_order: (usize, usize, usize, usize),
    include_mean: bool,
    include_drift: bool,
    method: &str,
    blambda: Option<f64>,
    biasadj: bool,
    max_iter: usize,
) -> PyResult<FittedAutoArima> {
    let slice = y
        .as_slice()
        .map_err(|_| PyValueError::new_err("y must be a contiguous 1-D float64 NumPy array"))?;
    let method_enum =
        EstimationMethod::parse(method).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let model = py
        .detach(|| {
            fit_arima_fixed(
                slice,
                order,
                seasonal_order,
                include_mean,
                include_drift,
                method_enum,
                blambda,
                biasadj,
                max_iter,
            )
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(FittedAutoArima { model })
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<FittedAutoArima>()?;
    m.add_class::<FittedPanel>()?;
    m.add_function(wrap_pyfunction!(auto_arima_fit_single, m)?)?;
    m.add_function(wrap_pyfunction!(arima_fit_fixed, m)?)?;
    m.add_function(wrap_pyfunction!(auto_arima_panel_fit, m)?)?;
    m.add_function(wrap_pyfunction!(auto_arima_panel_fit_predict, m)?)?;
    m.add_function(wrap_pyfunction!(ndiffs, m)?)?;
    m.add_function(wrap_pyfunction!(nsdiffs, m)?)?;
    Ok(())
}
