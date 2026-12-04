//! Adapt arbitrary Python estimator factories through explicit fit/predict collaborators, reusing the native transactional callback model.

use super::bayesian_learning::require_callable;
use super::callback_surrogate::PyCallbackSurrogate;
use super::learning_workflow::require_none;
use super::scalars::checked_extract;
use super::surrogate::PyPrediction;
use super::{RealArray1, RealArray2};
use numpy::IntoPyArray;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use std::{
    cell::RefCell,
    rc::{Rc, Weak},
};

/// Reserve one actual estimator during fitting and retain it after success; weak factory references do not retain released models.
struct EstimatorState {
    estimator: Py<PyAny>,
}

/// Own an actual estimator and explicit adapters without requiring its numerical methods to have a particular Python signature.
#[pyclass(unsendable, module = "designoptrs._native")]
struct EstimatorCallback {
    state: Rc<EstimatorState>,
    fitter: Py<PyAny>,
    predictor: Py<PyAny>,
}

#[pymethods]
impl EstimatorCallback {
    /// Forward copied accepted finite designs, responses, and optional nonnegative row weights to the explicit fit adapter.
    /// Successful fitting must return None. The outer native adapter commits this estimator only after success.
    #[pyo3(signature=(samples, measures, *, weights=None))]
    fn fit(
        &self,
        py: Python<'_>,
        samples: RealArray2,
        measures: RealArray2,
        weights: Option<RealArray1>,
    ) -> PyResult<()> {
        let result = self.fitter.call1(
            py,
            (
                self.state.estimator.clone_ref(py),
                samples.0.into_pyarray(py),
                measures.0.into_pyarray(py),
                weights.map(|value| value.0.into_pyarray(py)),
            ),
        )?;
        require_none(result.bind(py), "estimator fit adapter")?;
        Ok(())
    }

    /// Forward copied finite query rows and the explicit latent-request flag; require an owned native Prediction from the adapter.
    #[pyo3(signature=(samples, *, latent=false))]
    fn predict(
        &self,
        py: Python<'_>,
        samples: RealArray2,
        #[pyo3(from_py_with=checked_extract)] latent: bool,
    ) -> PyResult<PyPrediction> {
        let value = self.predictor.call1(
            py,
            (
                self.state.estimator.clone_ref(py),
                samples.0.into_pyarray(py),
                latent,
            ),
        )?;
        Ok(PyPrediction {
            inner: value.extract::<PyRef<'_, PyPrediction>>(py)?.inner.clone(),
        })
    }
}

/// Create independent estimator wrappers and reject reuse of an accepted or in-flight estimator.
#[pyclass(unsendable, module = "designoptrs._native")]
struct EstimatorFactory {
    factory: Py<PyAny>,
    fitter: Py<PyAny>,
    predictor: Py<PyAny>,
    models: RefCell<Vec<Weak<EstimatorState>>>,
    generalized_fitter: Option<Py<PyAny>>,
}

#[pymethods]
impl EstimatorFactory {
    /// Forward native-prepared copied fold-local X/Y/W to the explicit estimator provider.
    /// The provider owns PSD/nonzero validation and the direct r^T W r objective; success returns None and accepts only this fresh estimator.
    fn fit_generalized(
        &self,
        py: Python<'_>,
        wrapped: &EstimatorCallback,
        samples: RealArray2,
        measures: RealArray2,
        weight_matrix: RealArray2,
    ) -> PyResult<()> {
        let provider = self.generalized_fitter.as_ref().ok_or_else(|| {
            PyTypeError::new_err("estimator requires an explicit generalized_fit provider")
        })?;
        let returned = provider.call1(
            py,
            (
                wrapped.state.estimator.clone_ref(py),
                samples.0.into_pyarray(py),
                measures.0.into_pyarray(py),
                weight_matrix.0.into_pyarray(py),
            ),
        )?;
        require_none(returned.bind(py), "estimator generalized_fit adapter")?;
        Ok(())
    }

    /// Claim the factory result by identity before provider calls; accepted and in-flight wrappers share the weak ledger.
    fn __call__(&self, py: Python<'_>) -> PyResult<EstimatorCallback> {
        let state = Rc::new(EstimatorState {
            estimator: self.factory.call0(py)?,
        });
        let duplicate = {
            let mut models = self.models.borrow_mut();
            models.retain(|model| model.strong_count() != 0);
            let duplicate = models
                .iter()
                .filter_map(Weak::upgrade)
                .any(|model| state.estimator.bind(py).is(model.estimator.bind(py)));
            if !duplicate {
                models.push(Rc::downgrade(&state));
            }
            duplicate
        };
        if duplicate {
            return Err(PyTypeError::new_err(
                "estimator factory must return a fresh estimator; this instance belongs to an accepted or in-flight fit",
            ));
        }
        Ok(EstimatorCallback {
            state,
            fitter: self.fitter.clone_ref(py),
            predictor: self.predictor.clone_ref(py),
        })
    }
}

/// Return an explicit CallbackSurrogate for arbitrary Python estimators using typed, caller-owned fit and prediction adapters.
/// Native filtering, weights, validation, model selection, updates, learning loops, and actual work counts remain unchanged.
/// Every fit requires a fresh estimator. Predict adapters return native Prediction; missing uncertainty and predictor counts remain unavailable.
/// Without training weights, the fit adapter receives None for the weights. It must apply supplied weights or raise; the binding cannot verify this.
#[pyfunction]
#[pyo3(signature=(factory, *, fit, predict, n_predictors=None, generalized_fit=None))]
fn estimator_surrogate(
    py: Python<'_>,
    factory: Py<PyAny>,
    fit: Py<PyAny>,
    predict: Py<PyAny>,
    #[pyo3(from_py_with=checked_extract)] n_predictors: Option<usize>,
    generalized_fit: Option<Py<PyAny>>,
) -> PyResult<PyCallbackSurrogate> {
    for (name, callback) in [("factory", &factory), ("fit", &fit), ("predict", &predict)] {
        require_callable(callback.bind(py), name)?;
    }
    if let Some(provider) = &generalized_fit {
        require_callable(provider.bind(py), "generalized_fit")?;
    }
    let use_generalized = generalized_fit.is_some();
    let factory = Py::new(
        py,
        EstimatorFactory {
            factory,
            fitter: fit,
            predictor: predict,
            models: RefCell::new(Vec::new()),
            generalized_fitter: generalized_fit,
        },
    )?;
    let provider = if use_generalized {
        Some(factory.getattr(py, "fit_generalized")?)
    } else {
        None
    };
    PyCallbackSurrogate::new(py, factory.into_any(), n_predictors, provider)
}

/// Register the complete explicit arbitrary-estimator bridge; numerical consumer signatures already accept its CallbackSurrogate result.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(estimator_surrogate, module)?)?;
    Ok(())
}
