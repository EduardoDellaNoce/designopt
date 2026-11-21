//! Adapt explicit Python fit/predict factories at the binding boundary without Python dependencies in numerical crates.

use super::scalars::checked_extract;
use super::surrogate::{NativeSurrogate, PyPrediction, PySurrogate};
use super::{RealArray1, RealArray2, callback_failure, native_error};
use designopt_core::{DesignOptError, Result};
use designopt_surrogate::{
    Prediction, PredictionModel, SurrogateModel, TrainableModel, TrainingData,
};
use ndarray::{Array2, ArrayView1, ArrayView2};
use numpy::IntoPyArray;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::{
    cell::RefCell,
    rc::{Rc, Weak},
};

/// Own a Python factory and accepted model state without requiring callback transfer between threads.
#[derive(Clone)]
pub(super) struct CallbackSurrogateModel {
    factory: Rc<Py<PyAny>>,
    generalized_fitter: Option<Rc<Py<PyAny>>>,
    claimed_models: Rc<RefCell<Vec<Weak<Py<PyAny>>>>>,
    fitted: Option<Rc<Py<PyAny>>>,
    data: Option<TrainingData>,
    n_predictors: Option<usize>,
    errors: Rc<RefCell<Option<PyErr>>>,
}

impl CallbackSurrogateModel {
    /// Reserve one factory result across template clones before Python attribute lookup or fitting.
    /// Weak identity claims cover accepted and in-flight models without retaining released models.
    /// Factory re-entry runs before its result is known; the later claim checks any nested accepted model.
    fn claim_model(&self, py: Python<'_>) -> PyResult<Rc<Py<PyAny>>> {
        let candidate = Rc::new(self.factory.call0(py)?);
        let duplicate = {
            let mut claimed = self.claimed_models.borrow_mut();
            claimed.retain(|model| model.strong_count() != 0);
            let duplicate = claimed
                .iter()
                .filter_map(Weak::upgrade)
                .any(|model| candidate.bind(py).is(model.bind(py)));
            if !duplicate {
                claimed.push(Rc::downgrade(&candidate));
            }
            duplicate
        };
        if duplicate {
            return Err(PyTypeError::new_err(
                "callback factory must return a fresh model; this instance belongs to an accepted or in-flight fit",
            ));
        }
        Ok(candidate)
    }

    /// Predict through a copied-input callback and require an aligned native Prediction value.
    fn prediction(&self, samples: ArrayView2<'_, f64>, latent: bool) -> Result<Prediction> {
        let data = self.data.as_ref().ok_or_else(|| {
            DesignOptError::InvalidInput("callback surrogate requires a successful fit".into())
        })?;
        if samples.ncols() != data.samples.ncols() || !samples.iter().all(|value| value.is_finite())
        {
            return Err(DesignOptError::InvalidInput(
                "callback query must have finite rows and the fitted coordinate width".into(),
            ));
        }
        let fitted = self.fitted.as_ref().ok_or_else(|| {
            DesignOptError::InvalidInput("callback surrogate requires a successful fit".into())
        })?;
        let prediction = Python::attach(|py| {
            let result = (|| {
                // Interned names avoid one string allocation per call; the method lookup still runs each call.
                let kwargs = PyDict::new(py);
                kwargs.set_item(pyo3::intern!(py, "latent"), latent)?;
                let value = fitted.call_method(
                    py,
                    pyo3::intern!(py, "predict"),
                    (samples.to_owned().into_pyarray(py),),
                    Some(&kwargs),
                )?;
                Ok(value.extract::<PyRef<'_, PyPrediction>>(py)?.inner.clone())
            })();
            match result {
                Ok(value) => Ok(value),
                Err(error) => callback_failure(&self.errors, error),
            }
        })?;
        if prediction.mean.dim() != (samples.nrows(), data.measures.ncols()) {
            return Err(DesignOptError::Evaluation(
                "callback Prediction must align with query rows and fitted response columns".into(),
            ));
        }
        Ok(prediction)
    }
}

impl PredictionModel for CallbackSurrogateModel {
    /// Return copied finite mean and uncertainty arrays from the callback's ordinary prediction convention.
    fn predict(&self, samples: ArrayView2<'_, f64>) -> Result<Prediction> {
        self.prediction(samples, false)
    }

    /// Ask the callback for latent uncertainty without renaming its returned uncertainty convention.
    fn predict_latent(&self, samples: ArrayView2<'_, f64>) -> Result<Prediction> {
        self.prediction(samples, true)
    }
}

impl TrainableModel for CallbackSurrogateModel {
    /// Fit an independent factory result to accepted finite paired rows and commit only after successful Python fitting.
    fn fit(&mut self, samples: ArrayView2<'_, f64>, measures: ArrayView2<'_, f64>) -> Result<()> {
        self.fit_weighted(samples, measures, None)
    }

    /// Report true: the Python `fit` receives the filtered row weights as `weights` and must apply them.
    ///
    /// A Python model that ignores `weights` fits an unweighted model; the binding cannot detect that.
    fn supports_sample_weights(&self) -> bool {
        true
    }

    /// Filter paired rows natively, then supply copied designs, responses, and optional row weights to a fresh Python model.
    fn fit_weighted(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        weights: Option<ArrayView1<'_, f64>>,
    ) -> Result<()> {
        let data = TrainingData::from_arrays(samples, measures, weights)?;
        let fitted = Python::attach(|py| {
            let result = (|| {
                let fitted = self.claim_model(py)?;
                if !fitted.getattr(py, "predict")?.bind(py).is_callable() {
                    return Err(PyTypeError::new_err(
                        "callback factory result must provide callable predict",
                    ));
                }
                let kwargs = PyDict::new(py);
                kwargs.set_item(
                    "weights",
                    data.sample_weights
                        .as_ref()
                        .map(|value| value.to_owned().into_pyarray(py)),
                )?;
                fitted.call_method(
                    py,
                    "fit",
                    (
                        data.samples.to_owned().into_pyarray(py),
                        data.measures.to_owned().into_pyarray(py),
                    ),
                    Some(&kwargs),
                )?;
                Ok(fitted)
            })();
            match result {
                Ok(value) => Ok(value),
                Err(error) => callback_failure(&self.errors, error),
            }
        })?;
        self.fitted = Some(fitted);
        self.data = Some(data);
        Ok(())
    }

    /// Fit native-prepared finite fold-local observations through an explicit quadratic-weight provider.
    /// The provider validates positive semidefiniteness/nonzero W and applies r^T W r directly. No matrix inversion or reduction is inferred.
    /// Only additive native validation dispatches here. No direct raw-row Python generalized-fit method is exposed.
    fn fit_generalized(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        weight_matrix: ArrayView2<'_, f64>,
    ) -> Result<()> {
        let callback = self.generalized_fitter.as_ref().ok_or_else(|| {
            DesignOptError::InvalidInput("callback surrogate requires an explicit generalized_fit provider for quadratic training weights".into())
        })?;
        let data = TrainingData::from_arrays(samples, measures, None)?;
        if data.discarded_rows != 0 || weight_matrix.dim() != (samples.nrows(), samples.nrows()) {
            return Err(DesignOptError::InvalidInput("generalized callback dispatch requires native-prepared finite paired rows and an aligned square matrix".into()));
        }
        let fitted = Python::attach(|py| {
            let result = (|| {
                let fitted = self.claim_model(py)?;
                if !fitted.getattr(py, "predict")?.bind(py).is_callable() {
                    return Err(PyTypeError::new_err(
                        "callback factory result must provide callable predict",
                    ));
                }
                let returned = callback.call1(
                    py,
                    (
                        fitted.clone_ref(py),
                        data.samples.to_owned().into_pyarray(py),
                        data.measures.to_owned().into_pyarray(py),
                        weight_matrix.to_owned().into_pyarray(py),
                    ),
                )?;
                super::learning_workflow::require_none(returned.bind(py), "generalized_fit")?;
                Ok(fitted)
            })();
            match result {
                Ok(value) => Ok(value),
                Err(error) => callback_failure(&self.errors, error),
            }
        })?;
        self.fitted = Some(fitted);
        self.data = Some(data);
        Ok(())
    }

    /// Return the explicitly supplied predictor count, or None when its degrees of freedom are unavailable.
    fn n_predictors(&self) -> Option<usize> {
        self.n_predictors
    }
}

impl SurrogateModel for CallbackSurrogateModel {
    /// Borrow native accepted paired data independently of Python callback storage.
    fn training_data(&self) -> Option<&TrainingData> {
        self.data.as_ref()
    }
}

/// A transactional factory-backed Python fit/predict adapter for native consumers.
/// Each fit calls factory(), then model.fit(samples, measures, weights=...). Prediction calls model.predict(samples, latent=...).
/// Inputs are owned copies. Predict must return native Prediction. Callback side effects outside the model cannot roll back.
#[pyclass(name = "CallbackSurrogate", unsendable, module = "designoptrs")]
pub(super) struct PyCallbackSurrogate {
    inner: CallbackSurrogateModel,
}

#[pymethods]
impl PyCallbackSurrogate {
    /// Construct an unfitted callback adapter with an optional strictly checked predictor count for adjusted R-squared.
    #[new]
    #[pyo3(signature=(factory, *, n_predictors=None, generalized_fit=None))]
    pub(super) fn new(
        py: Python<'_>,
        factory: Py<PyAny>,
        #[pyo3(from_py_with=checked_extract)] n_predictors: Option<usize>,
        generalized_fit: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        if !factory.bind(py).is_callable() {
            return Err(PyTypeError::new_err(
                "factory must be callable and return a fresh fit/predict model",
            ));
        }
        if generalized_fit
            .as_ref()
            .is_some_and(|callback| !callback.bind(py).is_callable())
        {
            return Err(PyTypeError::new_err(
                "generalized_fit must be callable or None",
            ));
        }
        Ok(Self {
            inner: CallbackSurrogateModel {
                factory: Rc::new(factory),
                generalized_fitter: generalized_fit.map(Rc::new),
                claimed_models: Rc::new(RefCell::new(Vec::new())),
                fitted: None,
                data: None,
                n_predictors,
                errors: Rc::new(RefCell::new(None)),
            },
        })
    }

    /// Replace a fit with finite paired observations and optional nonnegative row weights; preserve the previous accepted state on failure.
    #[pyo3(signature=(samples, measures, *, weights=None))]
    fn fit(
        &mut self,
        samples: RealArray2,
        measures: RealArray2,
        weights: Option<RealArray1>,
    ) -> PyResult<()> {
        self.inner.errors.borrow_mut().take();
        let result = self.inner.fit_weighted(
            samples.as_array(),
            measures.as_array(),
            weights.as_ref().map(|value| value.as_array()),
        );
        finish(&self.inner.errors, result)
    }

    /// Append compatible finite observations and refit a fresh Python factory result with optional combined-row weights.
    #[pyo3(signature=(samples, measures, *, combined_weights=None))]
    fn update(
        &mut self,
        samples: RealArray2,
        measures: RealArray2,
        combined_weights: Option<RealArray1>,
    ) -> PyResult<()> {
        self.inner.errors.borrow_mut().take();
        let result = match combined_weights {
            Some(weights) => self.inner.update_weighted(
                samples.as_array(),
                measures.as_array(),
                weights.as_array(),
            ),
            None => self.inner.update(samples.as_array(), measures.as_array()),
        };
        finish(&self.inner.errors, result)
    }

    /// Predict finite query rows with owned callback arrays; optionally request latent uncertainty and select response columns.
    /// The Python model always returns its full Prediction. `uncertainty=False` then keeps only the means.
    #[pyo3(signature=(samples, *, latent=false, outputs=None, uncertainty=true))]
    fn predict(
        &self,
        samples: RealArray2,
        #[pyo3(from_py_with=checked_extract)] latent: bool,
        #[pyo3(from_py_with=checked_extract)] outputs: Option<Vec<usize>>,
        #[pyo3(from_py_with=checked_extract)] uncertainty: bool,
    ) -> PyResult<PyPrediction> {
        self.inner.errors.borrow_mut().take();
        let prediction = finish(
            &self.inner.errors,
            super::surrogate::requested_prediction(
                &self.inner,
                samples.as_array(),
                latent,
                outputs.as_deref(),
                uncertainty,
            ),
        )?;
        Ok(PyPrediction { inner: prediction })
    }

    /// Return copied accepted native observations, row weights, and filtering evidence, or None before a successful fit.
    #[getter]
    fn training_data<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.inner
            .data
            .as_ref()
            .map(|data| {
                let result = PyDict::new(py);
                result.set_item("samples", data.samples.to_owned().into_pyarray(py))?;
                result.set_item("measures", data.measures.to_owned().into_pyarray(py))?;
                result.set_item(
                    "sample_weights",
                    data.sample_weights
                        .as_ref()
                        .map(|value| value.to_owned().into_pyarray(py)),
                )?;
                result.set_item("accepted_rows", &data.accepted_rows)?;
                result.set_item("discarded_rows", data.discarded_rows)?;
                Ok(result)
            })
            .transpose()
    }

    /// Return the optional explicit predictor count used by native adjusted R-squared diagnostics.
    #[getter]
    fn n_predictors(&self) -> Option<usize> {
        self.inner.n_predictors
    }
}

/// Keep native numerical families and Python callback adapters distinct while sharing native consumer traits.
/// Heap storage keeps variants compact; clones preserve each model's shared callback handles.
#[derive(Clone)]
pub(super) enum BindingModel {
    Native(Box<NativeSurrogate>),
    Callback(Box<CallbackSurrogateModel>),
}

impl BindingModel {
    /// Copy accepted fitted state for a retained workflow checkpoint.
    /// Native arrays clone independently. Python models use `copy.deepcopy`, never a shared fitted handle.
    /// A Python copy failure retains its original exception for the enclosing synchronous workflow.
    pub(super) fn independent_snapshot(&self) -> Result<Self> {
        match self {
            Self::Native(model) => Ok(Self::Native(model.clone())),
            Self::Callback(model) => {
                let fitted = Python::attach(|py| {
                    let result = (|| {
                        let Some(original) = model.fitted.as_ref() else {
                            return Ok(None);
                        };
                        let copied = PyModule::import(py, "copy")?
                            .getattr("deepcopy")?
                            .call1((original.bind(py),))?;
                        if copied.is(original.bind(py)) {
                            return Err(PyTypeError::new_err(
                                "a retained model snapshot requires deepcopy to return an independent model",
                            ));
                        }
                        let copied = Rc::new(copied.unbind());
                        {
                            let mut claims = model.claimed_models.borrow_mut();
                            claims.retain(|claim| claim.strong_count() != 0);
                            if claims
                                .iter()
                                .filter_map(Weak::upgrade)
                                .any(|claim| copied.bind(py).is(claim.bind(py)))
                            {
                                return Err(PyTypeError::new_err(
                                    "deepcopy returned a model already retained by another fit or snapshot",
                                ));
                            }
                            claims.push(Rc::downgrade(&copied));
                        }
                        Ok(Some(copied))
                    })();
                    match result {
                        Ok(value) => Ok(value),
                        Err(error) => callback_failure(&model.errors, error),
                    }
                })?;
                let mut snapshot = model.clone();
                snapshot.fitted = fitted;
                snapshot.data = model.data.clone();
                Ok(Self::Callback(snapshot))
            }
        }
    }

    /// Borrow a retained-data model without requiring transfer between threads.
    fn model(&self) -> &dyn SurrogateModel {
        match self {
            Self::Native(model) => model.model(),
            Self::Callback(model) => model.as_ref(),
        }
    }

    /// Borrow a model for native transactional fit or append/refit operations.
    fn model_mut(&mut self) -> &mut dyn SurrogateModel {
        match self {
            Self::Native(model) => model.model_mut(),
            Self::Callback(model) => model.as_mut(),
        }
    }
}

/// Every method forwards to the selected model, so a native family keeps its specialized work saving.
/// A Python callback model uses the protocol defaults, which predict every output with uncertainty.
impl PredictionModel for BindingModel {
    /// Preserve the selected model's ordinary finite prediction convention.
    fn predict(&self, samples: ArrayView2<'_, f64>) -> Result<Prediction> {
        self.model().predict(samples)
    }
    /// Preserve explicit latent requests without fabricating unavailable uncertainty.
    fn predict_latent(&self, samples: ArrayView2<'_, f64>) -> Result<Prediction> {
        self.model().predict_latent(samples)
    }
    /// Preserve specialized mean-only prediction.
    fn predict_mean(&self, samples: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        self.model().predict_mean(samples)
    }
    /// Preserve specialized selected-output prediction.
    fn predict_selected(
        &self,
        samples: ArrayView2<'_, f64>,
        indices: &[usize],
    ) -> Result<Prediction> {
        self.model().predict_selected(samples, indices)
    }
    /// Preserve specialized selected-output latent prediction.
    fn predict_latent_selected(
        &self,
        samples: ArrayView2<'_, f64>,
        indices: &[usize],
    ) -> Result<Prediction> {
        self.model().predict_latent_selected(samples, indices)
    }
    /// Preserve specialized selected-output mean prediction.
    fn predict_mean_selected(
        &self,
        samples: ArrayView2<'_, f64>,
        indices: &[usize],
    ) -> Result<Array2<f64>> {
        self.model().predict_mean_selected(samples, indices)
    }
    /// Preserve specialized selected-output latent mean prediction.
    fn predict_latent_mean_selected(
        &self,
        samples: ArrayView2<'_, f64>,
        indices: &[usize],
    ) -> Result<Array2<f64>> {
        self.model().predict_latent_mean_selected(samples, indices)
    }
    /// Report the mean-equality capability of the selected model.
    fn latent_mean_equals_mean(&self) -> bool {
        self.model().latent_mean_equals_mean()
    }
}

impl TrainableModel for BindingModel {
    /// Forward generalized fitting without reducing, inverting, or silently dropping the supplied quadratic matrix.
    fn fit_generalized(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        weight_matrix: ArrayView2<'_, f64>,
    ) -> Result<()> {
        self.model_mut()
            .fit_generalized(samples, measures, weight_matrix)
    }

    /// Replace the selected native or callback fit from paired observation rows.
    fn fit(&mut self, samples: ArrayView2<'_, f64>, measures: ArrayView2<'_, f64>) -> Result<()> {
        self.model_mut().fit(samples, measures)
    }
    /// Forward supplied observation weights to the selected model without silently dropping them.
    fn fit_weighted(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        weights: Option<ArrayView1<'_, f64>>,
    ) -> Result<()> {
        self.model_mut().fit_weighted(samples, measures, weights)
    }
    /// Forward the weight capability of the selected native or callback model.
    fn supports_sample_weights(&self) -> bool {
        self.model().supports_sample_weights()
    }
    /// Preserve native or explicitly supplied predictor-count evidence.
    fn n_predictors(&self) -> Option<usize> {
        self.model().n_predictors()
    }
}

impl SurrogateModel for BindingModel {
    /// Borrow accepted paired observations retained by the selected model.
    fn training_data(&self) -> Option<&TrainingData> {
        self.model().training_data()
    }
    /// Forward an append update to the selected model, so a native family keeps its own update behavior.
    /// A Python callback model keeps the protocol default, which appends the rows and fits again.
    fn update(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
    ) -> Result<()> {
        self.model_mut().update(samples, measures)
    }
    /// Forward a weighted append update to the selected model, as `update` does.
    fn update_weighted(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        combined_weights: ArrayView1<'_, f64>,
    ) -> Result<()> {
        self.model_mut()
            .update_weighted(samples, measures, combined_weights)
    }
    /// Carry a native family's refit schedule into a fresh template copy. Python callback models carry nothing.
    fn carry_selection_from(&mut self, previous: &Self) {
        if let (Self::Native(model), Self::Native(previous)) = (self, previous) {
            // Call the concrete family: a box keeps the no-op default of the protocol.
            model.as_mut().carry_selection_from(previous.as_ref());
        }
    }
}

/// Own a cloned consumer template and the shared first-Python-error slot for one synchronous native workflow.
pub(super) struct ModelTemplate {
    pub(super) inner: BindingModel,
    pub(super) errors: Rc<RefCell<Option<PyErr>>>,
}

impl<'a, 'py> FromPyObject<'a, 'py> for ModelTemplate {
    type Error = PyErr;

    /// Accept explicit native Surrogate or CallbackSurrogate objects and clone their independent native model state.
    fn extract(value: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(model) = value.extract::<PyRef<'_, PySurrogate>>() {
            return Ok(Self {
                inner: BindingModel::Native(Box::new(model.inner.clone())),
                errors: model.errors.clone(),
            });
        }
        if let Ok(model) = value.extract::<PyRef<'_, PyCallbackSurrogate>>() {
            return Ok(Self {
                inner: BindingModel::Callback(Box::new(model.inner.clone())),
                errors: model.inner.errors.clone(),
            });
        }
        Err(PyTypeError::new_err(
            "model must be a native Surrogate or explicit CallbackSurrogate",
        ))
    }
}

impl ModelTemplate {
    /// Restore the original Python factory, fit, predict, or collaborator error before mapping a native failure.
    pub(super) fn finish<T>(&self, result: Result<T>) -> PyResult<T> {
        finish(&self.errors, result)
    }
}

/// Restore the first original Python error and keep native configuration/numerical failures typed.
fn finish<T>(errors: &RefCell<Option<PyErr>>, result: Result<T>) -> PyResult<T> {
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    result.map_err(native_error)
}

/// Return the matching explicit Python class for a fitted native family or Python callback adapter.
pub(super) fn model_to_python(
    py: Python<'_>,
    model: BindingModel,
    errors: Rc<RefCell<Option<PyErr>>>,
) -> PyResult<Py<PyAny>> {
    match model {
        BindingModel::Native(inner) => {
            Ok(Py::new(py, PySurrogate::from_native(*inner, errors))?.into_any())
        }
        BindingModel::Callback(inner) => {
            Ok(Py::new(py, PyCallbackSurrogate { inner: *inner })?.into_any())
        }
    }
}

/// Register the complete explicit Python callback surrogate adapter.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyCallbackSurrogate>()?;
    Ok(())
}
