//! Native finite-sample uncertainty validation without fabricated error thresholds or unchecked labels.

use super::callback_surrogate::ModelTemplate;
use super::conversion::policy_from_python;
use super::scalars::checked_extract;
use super::{PyDesignBox, RealArray2, callback_failure};
use designopt_core::{
    BadScorePolicy, DeficitConversionPolicy, DeficitScoringPolicy, GoodScorePolicy,
};
use designopt_surrogate::{UncertaintyScoreSearchOptions, UncertaintyValidationStatus};
use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Copy the frozen conversion policy, including native normalization factors and absent optional vectors.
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

/// Parse shared scoring policies and preserve their default when no dictionary is supplied.
fn scoring_policy(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<DeficitScoringPolicy> {
    dictionary.map_or_else(
        || Ok(DeficitScoringPolicy::default()),
        super::sso::scoring_from_python,
    )
}

/// Copy the independently selected feasible-margin and violation-ranking policies.
fn scoring_result<'py>(
    py: Python<'py>,
    policy: &DeficitScoringPolicy,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item(
        "good",
        match policy.good {
            GoodScorePolicy::GeometricMean => "geometric_mean",
            GoodScorePolicy::WorstCase => "worst_case",
        },
    )?;
    result.set_item(
        "bad",
        match policy.bad {
            BadScorePolicy::EuclideanNorm => "euclidean_norm",
            BadScorePolicy::WorstCase => "worst_case",
        },
    )?;
    Ok(result)
}

/// Name observed-error evidence without interpreting an error-free sample as a global guarantee.
fn validation_status(value: UncertaintyValidationStatus) -> &'static str {
    match value {
        UncertaintyValidationStatus::ObservedErrors => "observed_errors",
        UncertaintyValidationStatus::NoErrorsObserved => "no_errors_observed",
    }
}

/// Compare native model requirement labels with aligned non-NaN observations on a finite validation sample.
/// Freeze response normalization from observations. Return threshold=None when no checked disagreement occurs.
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

/// Evaluate a bounded native sample spread across predicted-score ranks using a fixed training-derived normalization.
/// Unchecked scores remain NaN and unchecked labels remain None. A finite sample does not certify unchecked designs.
#[pyfunction]
#[pyo3(signature=(model, evaluate, bounds, *, conversion=None, scoring=None, options=None, seed=0))]
#[allow(
    clippy::too_many_arguments,
    reason = "Keep evaluator, native conversion/scoring policies, and physical budget explicit."
)]
fn find_uncertainty_score<'py>(
    py: Python<'py>,
    model: ModelTemplate,
    evaluate: Py<PyAny>,
    bounds: &PyDesignBox,
    conversion: Option<&Bound<'py, PyDict>>,
    scoring: Option<&Bound<'py, PyDict>>,
    options: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with=checked_extract)] seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let conversion = policy_from_python(conversion)?;
    let scoring = scoring_policy(scoring)?;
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
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown uncertainty-score search option: {name}"
                    )));
                }
            }
        }
    }
    model.errors.borrow_mut().take();
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let record = designopt_surrogate::find_uncertainty_score(
        &model.inner,
        |samples| match evaluate
            .call1(py, (samples.to_owned().into_pyarray(py),))
            .and_then(|value| value.extract::<RealArray2>(py))
        {
            Ok(value) => Ok(value.0),
            Err(error) => callback_failure(&model.errors, error),
        },
        &bounds.inner,
        &conversion,
        &scoring,
        &settings,
        &mut rng,
    );
    let record = model.finish(record)?;
    let result = PyDict::new(py);
    result.set_item(
        "sampling_box",
        PyDesignBox {
            inner: record.sampling_box.clone(),
        },
    )?;
    result.set_item("threshold", record.threshold)?;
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
                item.set_item("checked_indices", record.checked_indices)?;
                item.set_item(
                    "evaluated_samples",
                    record.evaluated_samples.into_pyarray(py),
                )?;
                item.set_item(
                    "evaluated_measures",
                    record.evaluated_measures.into_pyarray(py),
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
    Ok(result)
}

/// Register complete finite-sample native uncertainty-validation interfaces.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(validate_uncertainty_threshold, module)?)?;
    module.add_function(wrap_pyfunction!(find_uncertainty_score, module)?)?;
    Ok(())
}
