//! Adapter that turns a Python estimator factory and fit/predict functions into a `CallbackSurrogate`.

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

/// One estimator of the factory. The factory holds only weak references, so a released model is freed.
struct EstimatorState {
    estimator: Py<PyAny>,
}

/// One estimator with the fit and predict adapters of the caller.
///
/// The adapters call the estimator, so the estimator needs no particular method signature.
#[pyclass(unsendable, module = "designoptrs._native")]
struct EstimatorCallback {
    state: Rc<EstimatorState>,
    fitter: Py<PyAny>,
    predictor: Py<PyAny>,
}

#[pymethods]
impl EstimatorCallback {
    /// Call `fit(estimator, samples, measures, weights)` with copies of the training rows and row weights.
    ///
    /// `weights` is None without row weights. The adapter must return None; any other value raises
    /// `TypeError`. The surrogate keeps this estimator only after a successful fit.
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

    /// Call `predict(estimator, samples, latent)` and copy the `Prediction` that it returns.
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

/// Create one fresh estimator per fit, and reject an estimator that an accepted or running fit already uses.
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
    /// Call `generalized_fit(estimator, samples, measures, weight_matrix)` with copies of the fold-local data.
    ///
    /// The provider checks that the weight matrix W is positive semidefinite and nonzero, and minimizes the
    /// generalized least-squares objective r^T W r of the residuals r. It must return None. Without a provider,
    /// this call raises `TypeError`.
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

    /// Call the factory and wrap its estimator; an estimator object already in use raises `TypeError`.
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

/// Return a `CallbackSurrogate` that fits and predicts with any Python estimator through two adapters.
///
/// Parameters: `factory()` returns a fresh estimator for each fit; a reused estimator object raises
/// `TypeError`. `fit(estimator, samples, measures, weights)` trains it and returns None; `weights` is None
/// without training weights. The adapter must apply supplied weights or raise; the binding cannot verify
/// this. `predict(estimator, samples, latent)` returns a `Prediction`. `n_predictors` is the optional
/// predictor count for adjusted R-squared; None leaves it unavailable. `generalized_fit(estimator, samples,
/// measures, weight_matrix)` is an optional provider for generalized least-squares fits.
///
/// The result works with every function that accepts a `CallbackSurrogate`: filtering, weights, validation,
/// model selection, updates, and learning loops. Raises `TypeError` when a callback is not callable.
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

/// Register the estimator adapter binding.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(estimator_surrogate, module)?)?;
    Ok(())
}
