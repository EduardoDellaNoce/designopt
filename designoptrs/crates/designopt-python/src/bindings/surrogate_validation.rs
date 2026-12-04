//! Bind the finite-sample validation of model uncertainty: the error threshold and the
//! uncertainty-score search.

use super::callback_surrogate::ModelTemplate;
use super::conversion::policy_from_python;
use super::mapping_learning::PyLearningEvaluation;
use super::scalars::checked_extract;
use super::{PyDesignBox, RealArray1, RealArray2, callback_failure};
use designopt_core::{DeficitConversionPolicy, DeficitScore, DeficitScoringPolicy, DesignBox};
use designopt_surrogate::{
    LearningEvaluation, LearningResponseChoice, UncertaintyScoreSearchCallbacks,
    UncertaintyScoreSearchOptions, UncertaintyValidationStatus,
};
use ndarray::{Array1, ArrayView1, ArrayView2};
use numpy::IntoPyArray;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::cell::RefCell;

/// Copy the frozen conversion policy, with the normalization factors and None for absent optional
/// vectors.
fn conversion_result<'py>(
    py: Python<'py>,
    policy: &DeficitConversionPolicy,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item(
        "lower_limit",
        policy
            .lower_limit
            .as_ref()
            .map(|value| value.to_owned().into_pyarray(py)),
    )?;
    result.set_item(
        "upper_limit",
        policy
            .upper_limit
            .as_ref()
            .map(|value| value.to_owned().into_pyarray(py)),
    )?;
    result.set_item(
        "normalization_factor",
        policy
            .normalization_factor
            .as_ref()
            .map(|value| value.to_owned().into_pyarray(py)),
    )?;
    result.set_item(
        "weight",
        policy
            .weight
            .as_ref()
            .map(|value| value.to_owned().into_pyarray(py)),
    )?;
    result.set_item(
        "weight_lower_limit",
        policy
            .weight_lower_limit
            .as_ref()
            .map(|value| value.to_owned().into_pyarray(py)),
    )?;
    result.set_item(
        "weight_upper_limit",
        policy
            .weight_upper_limit
            .as_ref()
            .map(|value| value.to_owned().into_pyarray(py)),
    )?;
    result.set_item("normalize_with_measure", policy.normalize_with_measure)?;
    Ok(result)
}

/// Read a scoring policy mapping; None keeps the default policy.
fn scoring_policy(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<DeficitScoringPolicy> {
    dictionary.map_or_else(
        || Ok(DeficitScoringPolicy::default()),
        super::sso::scoring_from_python,
    )
}

/// Copy both ranking policies of a scoring policy.
fn scoring_result<'py>(
    py: Python<'py>,
    policy: &DeficitScoringPolicy,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("good", policy.good.as_str())?;
    result.set_item("bad", policy.bad.as_str())?;
    Ok(result)
}

/// Name a validation status: "observed-errors" (the threshold is the largest absolute predicted
/// score of an error) or "no-errors-observed" (the threshold is None).
fn validation_status(value: UncertaintyValidationStatus) -> &'static str {
    match value {
        UncertaintyValidationStatus::ObservedErrors => "observed-errors",
        UncertaintyValidationStatus::NoErrorsObserved => "no-errors-observed",
    }
}

/// Compare the requirement labels of model predictions with those of observed measures at the same
/// designs.
///
/// The deficit normalization is frozen once from `observed`, and both arrays are scored with it.
///
/// Parameters:
/// - `model` (`Surrogate` or `CallbackSurrogate`): a fitted model.
/// - `samples` (2D array of float): the validation designs, one per row.
/// - `observed` (2D array of float): the observed measures, aligned with `samples`, without NaN. A
///   `+inf` measure rejects its row.
/// - `conversion` (dict or None): the deficit conversion options of `measure_to_deficit`.
/// - `scoring` (dict or None): `{"good": "geometric-mean" | "worst-case", "bad": "euclidean-norm" |
///   "worst-case"}`.
///
/// Returns: a dictionary with `threshold` (the largest absolute predicted score of a misclassified
/// row, or None when this sample shows no error; None is not a guarantee of zero error), `status` ("observed-errors" or "no-errors-observed"),
/// `predicted_measures`, the evaluated and predicted scores and labels, `is_misclassified`,
/// `tested_rows`, `error_count`, `tested_absolute_score_range`, `frozen_conversion_policy`, and
/// `scoring_policy`.
///
/// Raises:
/// - `ValueError`: empty or misaligned rows, or a NaN observed measure.
/// - `RuntimeError`: a prediction of another shape or a nonfinite predicted score.
#[pyfunction]
#[pyo3(signature=(model, samples, observed, *, conversion=None, scoring=None))]
fn validate_uncertainty_threshold<'py>(
    py: Python<'py>,
    model: ModelTemplate,
    samples: RealArray2,
    observed: RealArray2,
    conversion: Option<&Bound<'py, PyDict>>,
    scoring: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let conversion = policy_from_python(conversion)?;
    let scoring = scoring_policy(scoring)?;
    model.errors.borrow_mut().take();
    let record = model.finish(designopt_surrogate::validate_uncertainty_threshold(
        &model.inner,
        samples.as_array(),
        observed.as_array(),
        &conversion,
        &scoring,
    ))?;
    let result = PyDict::new(py);
    result.set_item("threshold", record.threshold)?;
    result.set_item(
        "predicted_measures",
        record.predicted_measures.into_pyarray(py),
    )?;
    result.set_item("evaluated_score", record.evaluated_score.into_pyarray(py))?;
    result.set_item("predicted_score", record.predicted_score.into_pyarray(py))?;
    result.set_item("evaluated_label", record.evaluated_label.into_pyarray(py))?;
    result.set_item("predicted_label", record.predicted_label.into_pyarray(py))?;
    result.set_item("is_misclassified", record.is_misclassified.into_pyarray(py))?;
    result.set_item("status", validation_status(record.status))?;
    result.set_item("tested_rows", record.tested_rows)?;
    result.set_item("error_count", record.error_count)?;
    result.set_item(
        "tested_absolute_score_range",
        record.tested_absolute_score_range,
    )?;
    result.set_item(
        "frozen_conversion_policy",
        conversion_result(py, &record.frozen_conversion_policy)?,
    )?;
    result.set_item(
        "scoring_policy",
        scoring_result(py, &record.scoring_policy)?,
    )?;
    Ok(result)
}

/// Python score of the uncertainty search: `(deficits, weights)` returns one finite score per row.
///
/// The callable receives copies of the selected deficit rows and the expanded requirement weights.
/// The first Python exception is kept in `errors`. The labels do not depend on the score.
struct PythonSearchScore<'a, 'py> {
    callback: Bound<'py, PyAny>,
    errors: &'a RefCell<Option<PyErr>>,
}

impl DeficitScore for PythonSearchScore<'_, '_> {
    /// Copy the deficits and the weights into Python and copy one returned real score per row.
    fn score(
        &mut self,
        deficits: ArrayView2<'_, f64>,
        weights: ArrayView1<'_, f64>,
    ) -> designopt_core::Result<Array1<f64>> {
        let py = self.callback.py();
        match self
            .callback
            .call1((
                deficits.to_owned().into_pyarray(py),
                weights.to_owned().into_pyarray(py),
            ))
            .and_then(|value| Ok(value.extract::<RealArray1>()?.0))
        {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(self.errors, error),
        }
    }
}

/// Return the measure groups of one evaluation reply: a `LearningEvaluation`, or a matrix for the
/// group that `choice` selects.
///
/// The metadata of a `LearningEvaluation` stays in Python.
fn search_evaluation(
    value: &Bound<'_, PyAny>,
    choice: LearningResponseChoice,
) -> PyResult<LearningEvaluation> {
    if let Ok(evaluation) = value.cast::<PyLearningEvaluation>() {
        let inner = &evaluation.get().inner;
        return Ok(LearningEvaluation {
            performance: inner.performance.clone(),
            physical_feasibility: inner.physical_feasibility.clone(),
            metadata: None,
        });
    }
    let measures = Some(value.extract::<RealArray2>()?.0);
    Ok(match choice {
        LearningResponseChoice::Performance => LearningEvaluation {
            performance: measures,
            physical_feasibility: None,
            metadata: None,
        },
        LearningResponseChoice::PhysicalFeasibility => LearningEvaluation {
            performance: None,
            physical_feasibility: measures,
            metadata: None,
        },
    })
}

/// Read the `options` mapping of `find_uncertainty_score`; omitted keys keep the native defaults.
fn search_options(options: Option<&Bound<'_, PyDict>>) -> PyResult<UncertaintyScoreSearchOptions> {
    let mut settings = UncertaintyScoreSearchOptions::default();
    if let Some(options) = options {
        for (key, value) in options {
            let name: String = key.extract()?;
            match name.as_str() {
                "candidate_count" => settings.candidate_count = checked_extract(&value)?,
                "evaluation_budget" => settings.evaluation_budget = checked_extract(&value)?,
                "evaluation_batch_size" => {
                    settings.evaluation_batch_size = checked_extract(&value)?
                }
                "retain_history" => settings.retain_history = checked_extract(&value)?,
                "measure_choice" => {
                    settings.measure_choice = match designopt_core::choice!(
                        value.extract::<String>()?.as_str(),
                        ["performance", "physical-feasibility"]
                    ) {
                        Some("performance") => LearningResponseChoice::Performance,
                        Some("physical-feasibility") => LearningResponseChoice::PhysicalFeasibility,
                        _ => {
                            return Err(PyValueError::new_err(
                                "measure_choice must be performance or physical-feasibility",
                            ));
                        }
                    }
                }
                "deficit_weight" => {
                    settings.deficit_weight = if value.is_none() {
                        None
                    } else {
                        Some(
                            value
                                .extract::<super::RealArrayDyn>()
                                .and_then(|value| {
                                    super::scalar_or_vector(Some(value), "deficit_weight")
                                })?
                                .expect("a supplied weight gives a vector"),
                        )
                    }
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown uncertainty-score search option: {name}"
                    )));
                }
            }
        }
    }
    Ok(settings)
}

/// Evaluate a bounded sample of designs spread across the ranks of the absolute predicted score.
///
/// The normalization is fixed from the training data. Unchecked scores stay NaN, and unchecked
/// labels stay None. A finite sample does not certify the unchecked designs.
///
/// Parameters:
/// - `model` (`Surrogate` or `CallbackSurrogate`): a fitted model that keeps its training rows.
/// - `evaluate` (callable): `evaluate(samples)` returns the measure matrix of the selected group,
///   or a `LearningEvaluation` with both groups; one row per design, without NaN.
/// - `bounds` (`DesignBox` or None): the sampling region. None uses the relaxed box of the training
///   designs labeled good.
/// - `conversion`, `scoring`: as for `validate_uncertainty_threshold`.
/// - `options` (dict or None): the fields of the native `UncertaintyScoreSearchOptions`
///   (designopt-surrogate), which documents their meanings and defaults: `candidate_count`,
///   `evaluation_budget` (None: no budget), `evaluation_batch_size`, `retain_history`,
///   `measure_choice` ("performance" or "physical-feasibility"), and `deficit_weight` (None, one
///   positive value, or one per requirement).
/// - `seed` (int): the seed of an independent ChaCha8 stream. Default 0.
/// - `sampler` (callable or None): `sampler(bounds, count, seed)` returns `count` rows; None draws
///   uniform rows.
/// - `score_good`, `score_bad` (callable or None): `(deficits, weights) -> scores`; they rank rows
///   and never change labels.
///
/// Returns: a dictionary with `threshold`, `nearest_error_score`, `status`, the predicted and
/// evaluated scores and labels, `checked_indices`, `score_strata`, `tested_rows`, `error_count`,
/// the optional `history`, the requested settings, and the copied generator state, which allows a
/// replay.
///
/// Raises:
/// - `ValueError`: an unknown option key or measure choice, or invalid input.
/// - `TypeError`: a callback that is not callable.
///
/// The first exception of a Python callable is raised unchanged.
#[pyfunction]
#[pyo3(signature=(model, evaluate, bounds, *, conversion=None, scoring=None, options=None, seed=0, sampler=None, score_good=None, score_bad=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Keep evaluator, native conversion/scoring policies, physical budget, and hooks explicit."
)]
fn find_uncertainty_score<'py>(
    py: Python<'py>,
    model: ModelTemplate,
    evaluate: Py<PyAny>,
    bounds: Option<&PyDesignBox>,
    conversion: Option<&Bound<'py, PyDict>>,
    scoring: Option<&Bound<'py, PyDict>>,
    options: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with=checked_extract)] seed: u64,
    sampler: Option<Bound<'py, PyAny>>,
    score_good: Option<Bound<'py, PyAny>>,
    score_bad: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let conversion = policy_from_python(conversion)?;
    let scoring = scoring_policy(scoring)?;
    let settings = search_options(options)?;
    for (name, callback) in [
        ("sampler", &sampler),
        ("score_good", &score_good),
        ("score_bad", &score_bad),
    ] {
        if callback.as_ref().is_some_and(|value| !value.is_callable()) {
            return Err(PyTypeError::new_err(format!(
                "{name} must be callable or None"
            )));
        }
    }
    model.errors.borrow_mut().take();
    let errors = RefCell::new(None);
    let choice = settings.measure_choice;
    let mut draw = |region: &DesignBox, count: usize, rng: &mut dyn RngCore| {
        let callback = sampler
            .as_ref()
            .expect("the sampler is installed only when supplied");
        match callback
            .call1((
                PyDesignBox {
                    inner: region.clone(),
                },
                count,
                rng.next_u64(),
            ))
            .and_then(|value| Ok(value.extract::<RealArray2>()?.0))
        {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let mut good = score_good.map(|callback| PythonSearchScore {
        callback,
        errors: &errors,
    });
    let mut bad = score_bad.map(|callback| PythonSearchScore {
        callback,
        errors: &errors,
    });
    let callbacks = UncertaintyScoreSearchCallbacks {
        sampler: if sampler.is_some() {
            Some(&mut draw)
        } else {
            None
        },
        score_good: good.as_mut().map(|score| score as &mut dyn DeficitScore),
        score_bad: bad.as_mut().map(|score| score as &mut dyn DeficitScore),
    };
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let record = designopt_surrogate::find_uncertainty_score_with(
        &model.inner,
        |samples: ArrayView2<'_, f64>| match evaluate
            .call1(py, (samples.to_owned().into_pyarray(py),))
            .and_then(|value| search_evaluation(value.bind(py), choice))
        {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(&model.errors, error),
        },
        bounds.map(|value| &value.inner),
        &conversion,
        &scoring,
        &settings,
        callbacks,
        &mut rng,
    );
    drop(good);
    drop(bad);
    if let Some(error) = errors.into_inner() {
        return Err(error);
    }
    let record = model.finish(record)?;
    let result = PyDict::new(py);
    result.set_item(
        "sampling_box",
        PyDesignBox {
            inner: record.sampling_box.clone(),
        },
    )?;
    result.set_item("threshold", record.threshold)?;
    result.set_item("nearest_error_score", record.nearest_error_score)?;
    result.set_item("status", validation_status(record.status))?;
    result.set_item(
        "candidate_designs",
        record.candidate_designs.into_pyarray(py),
    )?;
    result.set_item(
        "predicted_measures",
        record.predicted_measures.into_pyarray(py),
    )?;
    result.set_item("predicted_score", record.predicted_score.into_pyarray(py))?;
    result.set_item("predicted_label", record.predicted_label.into_pyarray(py))?;
    result.set_item("evaluated_score", record.evaluated_score.into_pyarray(py))?;
    result.set_item("evaluated_label", record.evaluated_label)?;
    result.set_item("checked_indices", record.checked_indices)?;
    result.set_item("score_strata", record.score_strata.into_pyarray(py))?;
    result.set_item("tested_rows", record.tested_rows)?;
    result.set_item("error_count", record.error_count)?;
    result.set_item(
        "tested_absolute_score_range",
        record.tested_absolute_score_range,
    )?;
    result.set_item(
        "frozen_conversion_policy",
        conversion_result(py, &record.frozen_conversion_policy)?,
    )?;
    let history = record
        .history
        .map(|records| {
            let history = PyList::empty(py);
            for record in records {
                let item = PyDict::new(py);
                item.set_item("iteration", record.iteration)?;
                item.set_item("checked_indices", record.checked_indices)?;
                item.set_item(
                    "evaluated_samples",
                    record.evaluated_samples.into_pyarray(py),
                )?;
                item.set_item(
                    "evaluated_measures",
                    record.evaluated_measures.into_pyarray(py),
                )?;
                item.set_item(
                    "performance",
                    record.performance.map(|values| values.into_pyarray(py)),
                )?;
                item.set_item(
                    "physical_feasibility",
                    record
                        .physical_feasibility
                        .map(|values| values.into_pyarray(py)),
                )?;
                item.set_item(
                    "predicted_deficit",
                    record.predicted_deficit.into_pyarray(py),
                )?;
                item.set_item("predicted_score", record.predicted_score.into_pyarray(py))?;
                item.set_item("evaluated_score", record.evaluated_score.into_pyarray(py))?;
                item.set_item("predicted_label", record.predicted_label.into_pyarray(py))?;
                item.set_item("evaluated_label", record.evaluated_label.into_pyarray(py))?;
                history.append(item)?;
            }
            PyResult::Ok(history)
        })
        .transpose()?;
    result.set_item("history", history)?;
    result.set_item(
        "scoring_policy",
        scoring_result(py, &record.scoring_policy)?,
    )?;
    result.set_item(
        "deficit_weight",
        record.deficit_weight.map(|values| values.into_pyarray(py)),
    )?;
    result.set_item("custom_score_good", record.custom_score_good)?;
    result.set_item("custom_score_bad", record.custom_score_bad)?;
    result.set_item("candidate_count", record.candidate_count)?;
    result.set_item("evaluation_budget", record.evaluation_budget)?;
    result.set_item("evaluation_batch_size", record.evaluation_batch_size)?;
    result.set_item(
        "initial_rng_state",
        super::regions::to_python(py, &record.initial_rng_state)?,
    )?;
    Ok(result)
}

/// Register `validate_uncertainty_threshold` and `find_uncertainty_score`.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(validate_uncertainty_threshold, module)?)?;
    module.add_function(wrap_pyfunction!(find_uncertainty_score, module)?)?;
    Ok(())
}
