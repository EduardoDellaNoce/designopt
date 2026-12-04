//! `CallbackSurrogate`: a surrogate that fits and predicts with Python models from a factory.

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

/// The native model of a `CallbackSurrogate`: the factory, the accepted Python model, and its training data.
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
    /// Call the factory and claim its result, so that no two fits share one Python model.
    ///
    /// The claims are weak references by identity, shared across template clones; they cover accepted and
    /// running fits and do not keep a released model alive.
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

    /// Call `model.predict(samples, latent=...)` with a copy of the rows and require an aligned `Prediction`.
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
    /// Predict with the response uncertainty of the Python model.
    fn predict(&self, samples: ArrayView2<'_, f64>) -> Result<Prediction> {
        self.prediction(samples, false)
    }

    /// Predict with `latent=True`; the Python model decides what uncertainty it returns.
    fn predict_latent(&self, samples: ArrayView2<'_, f64>) -> Result<Prediction> {
        self.prediction(samples, true)
    }
}

impl TrainableModel for CallbackSurrogateModel {
    /// Fit a fresh factory result without weights; the model changes only after a successful fit.
    fn fit(&mut self, samples: ArrayView2<'_, f64>, measures: ArrayView2<'_, f64>) -> Result<()> {
        self.fit_weighted(samples, measures, None)
    }

    /// Report true: the Python `fit` receives the filtered row weights as `weights` and must apply them.
    ///
    /// A Python model that ignores `weights` fits an unweighted model; the binding cannot detect that.
    fn supports_sample_weights(&self) -> bool {
        true
    }

    /// Filter the paired rows natively, then fit a fresh Python model with copies of the rows and optional
    /// weights.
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

    /// Fit fold-local observations through the `generalized_fit` provider with a quadratic weight matrix W.
    ///
    /// The provider checks that W is positive semidefinite and nonzero and minimizes r^T W r directly; the
    /// binding neither inverts nor reduces W.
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

    /// Return the supplied predictor count, or None when the degrees of freedom are unavailable.
    fn n_predictors(&self) -> Option<usize> {
        self.n_predictors
    }
}

impl SurrogateModel for CallbackSurrogateModel {
    /// Borrow the accepted training data.
    fn training_data(&self) -> Option<&TrainingData> {
        self.data.as_ref()
    }
}

/// A surrogate that fits and predicts with Python models, for every function that accepts a surrogate.
///
/// Each fit calls `factory()` for a fresh model, then `model.fit(samples, measures, weights=...)`. Each
/// prediction calls `model.predict(samples, latent=...)`, which returns a `Prediction`. The callbacks
/// receive copies. A failed fit keeps the previous accepted state, but side effects of a callback outside
/// the model cannot roll back. The object stays on its creating Python thread.
#[pyclass(name = "CallbackSurrogate", unsendable, module = "designoptrs")]
pub(super) struct PyCallbackSurrogate {
    inner: CallbackSurrogateModel,
}

#[pymethods]
impl PyCallbackSurrogate {
    /// Create an unfitted surrogate.
    ///
    /// `factory()` returns a fresh Python model with `fit` and `predict`. `n_predictors` is the optional
    /// predictor count for adjusted R-squared. `generalized_fit(model, samples, measures, weight_matrix)` is
    /// an optional provider for generalized least-squares fits. Raises `TypeError` when a callback is not
    /// callable.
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

    /// Fit a fresh model to finite paired rows with optional nonnegative row weights.
    ///
    /// A failure keeps the previous accepted state and raises the original exception of the Python model.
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

    /// Append finite paired rows to the training data and fit a fresh model to all rows.
    ///
    /// `combined_weights` is None or one weight per combined row.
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

    /// Predict finite query rows and return a `Prediction`.
    ///
    /// `latent` is passed to `model.predict`, which decides what uncertainty it returns. `outputs` selects
    /// response columns, and `uncertainty=False` keeps only the means. The Python model always predicts every
    /// output with uncertainty, so these two options do not save work.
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

    /// Return a copy of the training data, or None before a successful fit.
    ///
    /// Keys: `samples`, `measures`, `sample_weights` (or None), `accepted_rows`, and `discarded_rows`.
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

    /// Return the predictor count for adjusted R-squared, or None.
    #[getter]
    fn n_predictors(&self) -> Option<usize> {
        self.inner.n_predictors
    }
}

/// A native surrogate family or a Python callback model, behind one native model interface.
///
/// The boxed variants keep the enum small; a clone shares the callback handles of its model.
#[derive(Clone)]
pub(super) enum BindingModel {
    Native(Box<NativeSurrogate>),
    Callback(Box<CallbackSurrogateModel>),
}

impl BindingModel {
    /// Copy the fitted state for a workflow checkpoint.
    ///
    /// Native models clone their arrays; Python models use `copy.deepcopy`. A failure of the Python copy keeps
    /// its original exception for the workflow.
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

    /// Borrow the selected model.
    fn model(&self) -> &dyn SurrogateModel {
        match self {
            Self::Native(model) => model.model(),
            Self::Callback(model) => model.as_ref(),
        }
    }

    /// Borrow the selected model mutably, for fits and updates.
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
    fn predict(&self, samples: ArrayView2<'_, f64>) -> Result<Prediction> {
        self.model().predict(samples)
    }
    fn predict_latent(&self, samples: ArrayView2<'_, f64>) -> Result<Prediction> {
        self.model().predict_latent(samples)
    }
    fn predict_mean(&self, samples: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        self.model().predict_mean(samples)
    }
    fn predict_selected(
        &self,
        samples: ArrayView2<'_, f64>,
        indices: &[usize],
    ) -> Result<Prediction> {
        self.model().predict_selected(samples, indices)
    }
    fn predict_latent_selected(
        &self,
        samples: ArrayView2<'_, f64>,
        indices: &[usize],
    ) -> Result<Prediction> {
        self.model().predict_latent_selected(samples, indices)
    }
    fn predict_mean_selected(
        &self,
        samples: ArrayView2<'_, f64>,
        indices: &[usize],
    ) -> Result<Array2<f64>> {
        self.model().predict_mean_selected(samples, indices)
    }
    fn predict_latent_mean_selected(
        &self,
        samples: ArrayView2<'_, f64>,
        indices: &[usize],
    ) -> Result<Array2<f64>> {
        self.model().predict_latent_mean_selected(samples, indices)
    }
    fn latent_mean_equals_mean(&self) -> bool {
        self.model().latent_mean_equals_mean()
    }
}

impl TrainableModel for BindingModel {
    /// Forward to the selected model, with the full quadratic weight matrix.
    fn fit_generalized(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        weight_matrix: ArrayView2<'_, f64>,
    ) -> Result<()> {
        self.model_mut()
            .fit_generalized(samples, measures, weight_matrix)
    }

    fn fit(&mut self, samples: ArrayView2<'_, f64>, measures: ArrayView2<'_, f64>) -> Result<()> {
        self.model_mut().fit(samples, measures)
    }
    /// Forward to the selected model, with the weights.
    fn fit_weighted(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        weights: Option<ArrayView1<'_, f64>>,
    ) -> Result<()> {
        self.model_mut().fit_weighted(samples, measures, weights)
    }
    fn supports_sample_weights(&self) -> bool {
        self.model().supports_sample_weights()
    }
    fn n_predictors(&self) -> Option<usize> {
        self.model().n_predictors()
    }
}

impl SurrogateModel for BindingModel {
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

/// A cloned model template and the slot for the first Python error of one workflow call.
pub(super) struct ModelTemplate {
    pub(super) inner: BindingModel,
    pub(super) errors: Rc<RefCell<Option<PyErr>>>,
}

impl<'a, 'py> FromPyObject<'a, 'py> for ModelTemplate {
    type Error = PyErr;

    /// Clone the model of a `Surrogate` or `CallbackSurrogate`; another type raises `TypeError`.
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
    /// Return the first Python callback error, if any, before a mapped native error.
    pub(super) fn finish<T>(&self, result: Result<T>) -> PyResult<T> {
        finish(&self.errors, result)
    }
}

/// Return the first Python callback error, if any; else map the native error.
fn finish<T>(errors: &RefCell<Option<PyErr>>, result: Result<T>) -> PyResult<T> {
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    result.map_err(native_error)
}

/// Return the Python object of a model: a `Surrogate` for a native family, or a `CallbackSurrogate`.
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

/// Register the `CallbackSurrogate` class.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyCallbackSurrogate>()?;
    Ok(())
}
