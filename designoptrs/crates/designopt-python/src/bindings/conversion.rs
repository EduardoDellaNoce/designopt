//! Conversion of measured responses to signed deficits.

use super::{RealArray2, RealArrayDyn, native_error, scalar_or_vector};
use designopt_core::{DeficitConversionPolicy, measure_to_deficit};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Read the controls of `measure_to_deficit` from an optional dictionary; an unknown key raises `ValueError`.
pub(super) fn policy_from_python(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<DeficitConversionPolicy> {
    let mut policy = DeficitConversionPolicy::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            if name == "normalize_with_measure" {
                policy.normalize_with_measure = super::scalars::checked_extract(&value)?;
                continue;
            }
            if name == "reject_positive_infinity" {
                policy.reject_positive_infinity = super::scalars::checked_extract(&value)?;
                continue;
            }
            let vector = if value.is_none() {
                None
            } else {
                scalar_or_vector(Some(value.extract::<RealArrayDyn>()?), &name)?
            };
            match name.as_str() {
                "lower_limit" => policy.lower_limit = vector,
                "upper_limit" => policy.upper_limit = vector,
                "normalization_factor" => policy.normalization_factor = vector,
                "weight" => policy.weight = vector,
                "weight_lower_limit" => policy.weight_lower_limit = vector,
                "weight_upper_limit" => policy.weight_upper_limit = vector,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown deficit conversion option: {name}"
                    )));
                }
            }
        }
    }
    Ok(policy)
}

/// Convert sample-by-response measurements into normalized signed deficits.
///
/// Return (deficits, normalization_factors): an (n_samples, n_responses) array and one positive finite
/// factor per response. Each option is None, a real scalar, or one value per response; a scalar applies
/// to every response. `lower_limit` None means no lower limit; `upper_limit` None means an upper limit of
/// zero. NaN limit entries disable that side. `normalization_factor` entries are positive and finite, or
/// NaN (or None) for an automatic scale. Weights are positive and finite; `weight_lower_limit` and
/// `weight_upper_limit` override `weight` (default: unit weights). `normalize_with_measure` permits the
/// observed range and absolute mean as automatic scales, so the scales then depend on the whole batch.
/// `reject_positive_infinity` gives every measure of +inf a deficit of +inf, whatever the limits.
/// Positive deficits violate a limit; inactive requirements return -inf. Raises `ValueError` for invalid
/// limits, factors, or weights.
#[pyfunction(name = "measure_to_deficit", signature = (measure, *, lower_limit=None, upper_limit=None, normalization_factor=None, weight=None, weight_lower_limit=None, weight_upper_limit=None, normalize_with_measure=false, reject_positive_infinity=false))]
#[allow(
    clippy::too_many_arguments,
    reason = "Separate Python keyword controls keep the conversion policy visible."
)]
#[allow(
    clippy::type_complexity,
    reason = "The explicit tuple documents the deficit matrix and factor vector."
)]
fn py_measure_to_deficit<'py>(
    py: Python<'py>,
    measure: RealArray2,
    lower_limit: Option<RealArrayDyn>,
    upper_limit: Option<RealArrayDyn>,
    normalization_factor: Option<RealArrayDyn>,
    weight: Option<RealArrayDyn>,
    weight_lower_limit: Option<RealArrayDyn>,
    weight_upper_limit: Option<RealArrayDyn>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] normalize_with_measure: bool,
    #[pyo3(from_py_with = super::scalars::checked_extract)] reject_positive_infinity: bool,
) -> PyResult<(Bound<'py, PyArray2<f64>>, Bound<'py, PyArray1<f64>>)> {
    let policy = DeficitConversionPolicy {
        lower_limit: scalar_or_vector(lower_limit, "lower_limit")?,
        upper_limit: scalar_or_vector(upper_limit, "upper_limit")?,
        normalization_factor: scalar_or_vector(normalization_factor, "normalization_factor")?,
        weight: scalar_or_vector(weight, "weight")?,
        weight_lower_limit: scalar_or_vector(weight_lower_limit, "weight_lower_limit")?,
        weight_upper_limit: scalar_or_vector(weight_upper_limit, "weight_upper_limit")?,
        normalize_with_measure,
        reject_positive_infinity,
    };
    // The conversion uses only owned data, so it runs without the GIL.
    let (deficits, factors) = py
        .detach(|| measure_to_deficit(measure.as_array(), &policy))
        .map_err(native_error)?;
    Ok((deficits.into_pyarray(py), factors.into_pyarray(py)))
}

/// Register the deficit conversion binding.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_measure_to_deficit, module)?)?;
    Ok(())
}
