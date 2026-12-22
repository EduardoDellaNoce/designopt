//! Standalone line searches and the adapter for custom Python line searches.

use super::point_records;
use super::{RealArray1, callback_failure, native_error};
use designopt_core::{DesignOptError, Result};
use designopt_point::PointBounds;
use designopt_point::line_search::{self, LineSearchOptions, LineSearchPhase};
use designopt_point::{LineSearchIteration, LineSearchResult, Objective};
use ndarray::ArrayView1;
use numpy::IntoPyArray;
use pyo3::exceptions::{PyStopIteration, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::cell::RefCell;

/// Read the options of a standalone search into a copy; a `kind` key raises `ValueError`.
pub(super) fn standalone_options(
    py: Python<'_>,
    dictionary: Option<&Bound<'_, PyDict>>,
    kind: &str,
) -> PyResult<LineSearchOptions> {
    let settings = match dictionary {
        Some(dictionary) => dictionary.copy()?,
        None => PyDict::new(py),
    };
    if settings.contains("kind")? {
        return Err(PyValueError::new_err(
            "standalone line-search options do not accept kind",
        ));
    }
    settings.set_item("kind", kind)?;
    super::gradient::line_options(&settings)
}

/// Optional merit inputs of a standalone line search: constraints, tolerances, nonfinite policy, and
/// evaluation record.
///
/// Without `constraints` and `evaluation` the search uses the plain objective. With either one it searches
/// the merit of the native `ObjectiveEvaluator`: the objective plus the terms of `evaluation` (an
/// `EvaluationOptions` record; the default has no term) at the residuals of `constraints`, and the result
/// keeps the accepted record.
struct MeritInputs<'py> {
    /// Residual callable returning `ConstraintResiduals`, or None.
    constraints: Option<Bound<'py, PyAny>>,
    /// Nonfinite residual policy name, `error` or `reject`.
    nonfinite_policy: String,
    /// Optional inequality tolerances.
    inequality_tolerances: Option<RealArray1>,
    /// Optional equality tolerances.
    equality_tolerances: Option<RealArray1>,
    /// Optional `EvaluationOptions` record.
    evaluation: Option<Bound<'py, PyAny>>,
}

/// Run one standalone search on the plain objective or on the merit of the native objective evaluator.
///
/// `plain` searches a scalar objective; `merit` searches an evaluator. Tolerances without constraints raise
/// ValueError. Python exceptions of the objective, the residuals, and the policy callables propagate unchanged.
fn search_objective<'py, T>(
    py: Python<'py>,
    objective: &Bound<'py, PyAny>,
    merit_inputs: MeritInputs<'py>,
    plain: impl FnOnce(&mut dyn Objective) -> Result<T>,
    merit: impl FnOnce(&mut designopt_point::merit::ObjectiveEvaluator<'_, '_>) -> Result<T>,
    convert: fn(Python<'py>, &T) -> PyResult<Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let errors = std::rc::Rc::new(RefCell::new(None));
    let mut scalar = |point: ArrayView1<'_, f64>| match objective
        .call1((point.to_owned().into_pyarray(py),))
        .and_then(|value| super::scalars::checked_extract::<f64>(&value))
    {
        Ok(value) => Ok(value),
        Err(error) => callback_failure(&errors, error),
    };
    let result = if merit_inputs.constraints.is_none() && merit_inputs.evaluation.is_none() {
        if merit_inputs.inequality_tolerances.is_some()
            || merit_inputs.equality_tolerances.is_some()
        {
            return Err(PyValueError::new_err(
                "nonlinear tolerances require a constraints callback",
            ));
        }
        plain(&mut scalar)
    } else {
        let evaluation = merit_inputs
            .evaluation
            .as_ref()
            .map(|value| super::constrained::evaluation_options(value, errors.clone()))
            .transpose()?
            .unwrap_or_default();
        let mut residuals =
            merit_inputs
                .constraints
                .as_ref()
                .map(|callable| super::point::PythonConstraints {
                    py,
                    callable,
                    errors: &errors,
                    vectorized: false,
                });
        let (mut native_constraints, _) = super::constrained::gradient_constraints(
            residuals.as_mut().map(|residuals| {
                residuals as &mut dyn designopt_point::constrained::ConstraintCallback
            }),
            merit_inputs.inequality_tolerances,
            merit_inputs.equality_tolerances,
            &merit_inputs.nonfinite_policy,
            None,
            errors.clone(),
        )?;
        let mut evaluator = designopt_point::merit::ObjectiveEvaluator::new(
            &mut scalar,
            native_constraints.as_mut(),
            evaluation,
        )
        .map_err(native_error)?;
        merit(&mut evaluator)
    };
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    convert(py, &result.map_err(native_error)?)
}

pub(super) fn brent_options(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<line_search::BrentOptions> {
    let mut options = line_search::BrentOptions::default();
    if let Some(fields) = dictionary {
        for (key, value) in fields {
            let name: String = key.extract()?;
            match name.as_str() {
                "max_iterations" => {
                    options.max_iterations = super::scalars::checked_extract(&value)?
                }
                "step_tolerance" => {
                    options.step_tolerance = super::scalars::checked_extract(&value)?
                }
                "retain_history" => {
                    options.retain_history = super::scalars::checked_extract(&value)?
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown BrentOptions option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Preserve interval tuples, trial vectors and constraint objects inside a Brent result.
pub(super) fn brent_result<'py>(
    py: Python<'py>,
    result: &line_search::BrentSearchResult,
) -> PyResult<Bound<'py, PyDict>> {
    let item = point_records::record(
        py,
        result,
        &[
            "final_interval",
            "iterations",
            "accepted_trial",
            "last_rejected_trial",
            "accepted_evaluation",
        ],
    )?;
    item.set_item("final_interval", result.final_interval)?;
    let iterations = PyList::empty(py);
    for trial in &result.iterations {
        iterations.append(point_records::line_trial(py, trial)?)?;
    }
    item.set_item("iterations", iterations)?;
    for (name, trial) in [
        ("accepted_trial", &result.accepted_trial),
        ("last_rejected_trial", &result.last_rejected_trial),
    ] {
        item.set_item(
            name,
            trial
                .as_ref()
                .map(|t| point_records::line_trial(py, t))
                .transpose()?,
        )?;
    }
    item.set_item(
        "accepted_evaluation",
        point_records::optional_evaluation(py, result.accepted_evaluation.as_ref())?,
    )?;
    Ok(item)
}

/// Minimize a scalar along a bounded line with Brent's method.
///
/// The objective receives a design vector. The finite start and direction have equal lengths.
/// The step interval must contain zero and have finite width after clipping to bounds.
/// The search assumes a unimodal line. A known starting_value saves one call.
/// Options are max_iterations (100), step_tolerance (1e-10) and retain_history (True).
/// A larger tolerance can save calls but miss a small decrease.
/// With constraints or evaluation, each trial uses the merit policy and an accepted step
/// retains its observation. The converged flag records strict decrease. The separate
/// interval_converged flag reports whether final_interval meets the step tolerance.
#[pyfunction(signature = (objective, starting_point, direction, maximum_step, *, minimum_step=0.0, options=None, starting_value=None, bounds=None, constraints=None, nonfinite_policy="error", inequality_tolerances=None, equality_tolerances=None, evaluation=None))]
#[allow(clippy::too_many_arguments)]
fn brent_search<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    starting_point: RealArray1,
    direction: RealArray1,
    #[pyo3(from_py_with = super::scalars::checked_extract)] maximum_step: f64,
    #[pyo3(from_py_with = super::scalars::checked_extract)] minimum_step: f64,
    options: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] starting_value: Option<f64>,
    bounds: Option<&Bound<'py, PyAny>>,
    constraints: Option<Bound<'py, PyAny>>,
    nonfinite_policy: &str,
    inequality_tolerances: Option<RealArray1>,
    equality_tolerances: Option<RealArray1>,
    evaluation: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let settings = brent_options(options)?;
    let bounds = bounds.map(super::extract_point_bounds).transpose()?;
    let inputs = MeritInputs {
        constraints,
        nonfinite_policy: nonfinite_policy.to_owned(),
        inequality_tolerances,
        equality_tolerances,
        evaluation,
    };
    search_objective(
        py,
        &objective,
        inputs,
        |scalar| {
            line_search::brent_search(
                scalar,
                starting_point.as_array(),
                direction.as_array(),
                maximum_step,
                minimum_step,
                bounds.as_ref(),
                &settings,
                starting_value,
            )
        },
        |evaluator| {
            line_search::brent_search_with_evaluator(
                evaluator,
                starting_point.as_array(),
                direction.as_array(),
                maximum_step,
                minimum_step,
                bounds.as_ref(),
                &settings,
                starting_value,
            )
        },
        brent_result,
    )
}

/// Minimize `objective` along a line by golden-section search.
///
/// The line is `starting_point + t * direction` for `0 <= t <= maximum_step`. The search brackets a minimum,
/// reduces the interval, and tries a final quadratic interpolation. The interval reduction assumes a unimodal
/// objective; on a multimodal objective it can lose a better region. The final proposal is accepted only when
/// its value improves the start.
///
/// Parameters:
/// - `objective(point)`: receives a copy of a float64 vector and returns a finite real value.
/// - `starting_point`, `direction`: finite vectors of equal nonzero length. `maximum_step` is nonnegative and
///   can be +inf.
/// - `options`: `max_iterations` 20, `sectioning_relative_tolerance` 0.1, `initial_step` 1.0,
///   `initial_step_relative_factor` 0.01, `bracketing_update_factor` 2.0, and `retain_history` True.
/// - `starting_value`: the known finite objective value at the start, so that it is not evaluated again.
/// - `bounds`: an optional PointBounds or DesignBox that keeps the trials inside the domain of `objective`.
/// - `constraints`, `nonfinite_policy`, `inequality_tolerances`, `equality_tolerances`, `evaluation`: with
///   `constraints` (returning ConstraintResiduals) or an `evaluation` record, the search minimizes the merit
///   instead. The result then has `accepted_evaluation`, and a trial with a merit of +inf is rejected.
///   Tolerances without `constraints` raise `ValueError`.
///
/// Returns a dict with the selected and best points, the selected objective value when known, the evaluation
/// count, and the optional history of phases and intervals.
#[pyfunction(signature = (objective, starting_point, direction, maximum_step, *, options=None, starting_value=None, bounds=None, constraints=None, nonfinite_policy="error", inequality_tolerances=None, equality_tolerances=None, evaluation=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Keep independent Python keyword controls explicit."
)]
fn golden_section_search<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    starting_point: RealArray1,
    direction: RealArray1,
    #[pyo3(from_py_with = super::scalars::checked_extract)] maximum_step: f64,
    options: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] starting_value: Option<f64>,
    bounds: Option<&Bound<'py, PyAny>>,
    constraints: Option<Bound<'py, PyAny>>,
    nonfinite_policy: &str,
    inequality_tolerances: Option<RealArray1>,
    equality_tolerances: Option<RealArray1>,
    evaluation: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let LineSearchOptions::GoldenSection(settings) =
        standalone_options(py, options, "golden-section")?
    else {
        unreachable!("selected golden-section policy")
    };
    let bounds = bounds.map(super::extract_point_bounds).transpose()?;
    let merit_inputs = MeritInputs {
        constraints,
        nonfinite_policy: nonfinite_policy.to_owned(),
        inequality_tolerances,
        equality_tolerances,
        evaluation,
    };
    search_objective(
        py,
        &objective,
        merit_inputs,
        |scalar| {
            line_search::golden_section_search(
                scalar,
                starting_point.as_array(),
                direction.as_array(),
                maximum_step,
                bounds.as_ref(),
                &settings,
                starting_value,
            )
        },
        |evaluator| {
            line_search::golden_section_search_with_evaluator(
                evaluator,
                starting_point.as_array(),
                direction.as_array(),
                maximum_step,
                bounds.as_ref(),
                &settings,
                starting_value,
            )
        },
        super::gradient::line_to_python,
    )
}

/// Shorten a step along a line until it meets the Armijo sufficient-decrease condition.
///
/// The inputs are as for `golden_section_search`. `options` holds `sufficient_decrease_fraction` 0.3,
/// `step_contraction_factor` 0.707, `initial_step` 1.0, `max_iterations` 30, and `retain_history` True.
/// The test `f(t) <= f(0) + fraction * t * slope` accepts equality. A finite `directional_derivative`
/// gives the slope; without it, a finite difference inside the bounds estimates the slope. A selected step
/// of zero means that no tested step met the condition. With merit inputs, a merit of +inf at a slope
/// probe raises `RuntimeError`.
#[pyfunction(signature = (objective, starting_point, direction, maximum_step, *, directional_derivative=None, options=None, starting_value=None, bounds=None, constraints=None, nonfinite_policy="error", inequality_tolerances=None, equality_tolerances=None, evaluation=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Standalone line search exposes independent domain, derivative, and reuse controls."
)]
fn backtracking_search<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    starting_point: RealArray1,
    direction: RealArray1,
    #[pyo3(from_py_with = super::scalars::checked_extract)] maximum_step: f64,
    #[pyo3(from_py_with = super::scalars::checked_extract)] directional_derivative: Option<f64>,
    options: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] starting_value: Option<f64>,
    bounds: Option<&Bound<'py, PyAny>>,
    constraints: Option<Bound<'py, PyAny>>,
    nonfinite_policy: &str,
    inequality_tolerances: Option<RealArray1>,
    equality_tolerances: Option<RealArray1>,
    evaluation: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let LineSearchOptions::Armijo(settings) =
        standalone_options(py, options, "backtracking-search")?
    else {
        unreachable!("selected Armijo policy")
    };
    let bounds = bounds.map(super::extract_point_bounds).transpose()?;
    let merit_inputs = MeritInputs {
        constraints,
        nonfinite_policy: nonfinite_policy.to_owned(),
        inequality_tolerances,
        equality_tolerances,
        evaluation,
    };
    search_objective(
        py,
        &objective,
        merit_inputs,
        |scalar| {
            line_search::backtracking_search(
                scalar,
                starting_point.as_array(),
                direction.as_array(),
                maximum_step,
                bounds.as_ref(),
                directional_derivative,
                &settings,
                starting_value,
            )
        },
        |evaluator| {
            line_search::backtracking_search_with_evaluator(
                evaluator,
                starting_point.as_array(),
                direction.as_array(),
                maximum_step,
                bounds.as_ref(),
                directional_derivative,
                &settings,
                starting_value,
            )
        },
        super::gradient::line_to_python,
    )
}

/// Search a smooth line by the strong Wolfe conditions.
///
/// Supply trial_gradient(point) for the scalar being searched, including any merit terms.
/// Inputs otherwise follow backtracking_search. Wolfe options are sufficient_decrease_fraction
/// (1e-4), curvature_fraction (0.9), initial_step (1.0), max_iterations (40) and retain_history
/// (True). The result identifies the accepting condition and counts both values and gradients.
/// At the first box boundary sufficient decrease alone permits acceptance.
#[pyfunction(signature = (objective, starting_point, direction, maximum_step, *, trial_gradient, directional_derivative=None, options=None, starting_value=None, bounds=None, constraints=None, nonfinite_policy="error", inequality_tolerances=None, equality_tolerances=None, evaluation=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Standalone line search exposes independent domain, derivative, and reuse controls."
)]
fn strong_wolfe_search<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    starting_point: RealArray1,
    direction: RealArray1,
    #[pyo3(from_py_with = super::scalars::checked_extract)] maximum_step: f64,
    trial_gradient: Bound<'py, PyAny>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] directional_derivative: Option<f64>,
    options: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] starting_value: Option<f64>,
    bounds: Option<&Bound<'py, PyAny>>,
    constraints: Option<Bound<'py, PyAny>>,
    nonfinite_policy: &str,
    inequality_tolerances: Option<RealArray1>,
    equality_tolerances: Option<RealArray1>,
    evaluation: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let LineSearchOptions::StrongWolfe(settings) =
        standalone_options(py, options, "strong-wolfe-search")?
    else {
        unreachable!("selected StrongWolfe policy")
    };
    let bounds = bounds.map(super::extract_point_bounds).transpose()?;
    let merit_inputs = MeritInputs {
        constraints,
        nonfinite_policy: nonfinite_policy.to_owned(),
        inequality_tolerances,
        equality_tolerances,
        evaluation,
    };
    if !trial_gradient.is_callable() {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "trial_gradient must be callable",
        ));
    }
    let errors = RefCell::new(None);
    let gradient = |point: ArrayView1<'_, f64>| match trial_gradient
        .call1((point.to_owned().into_pyarray(py),))
        .and_then(|value| value.extract::<RealArray1>())
    {
        Ok(array) => Ok(array.0),
        Err(error) => callback_failure(&errors, error),
    };
    let result = search_objective(
        py,
        &objective,
        merit_inputs,
        |scalar| {
            line_search::strong_wolfe_search(
                scalar,
                starting_point.as_array(),
                direction.as_array(),
                maximum_step,
                bounds.as_ref(),
                &mut { gradient },
                directional_derivative,
                &settings,
                starting_value,
            )
        },
        |evaluator| {
            line_search::strong_wolfe_search_with_evaluator(
                evaluator,
                starting_point.as_array(),
                direction.as_array(),
                maximum_step,
                bounds.as_ref(),
                &mut { gradient },
                directional_derivative,
                &settings,
                starting_value,
            )
        },
        super::gradient::line_to_python,
    );
    if let Some(error) = errors.into_inner() {
        return Err(error);
    }
    result
}

/// Search a smooth line with the Hager-Zhang double secant method.
///
/// Inputs and results follow strong_wolfe_search. The additional relative_value_tolerance
/// (1e-6) limits permitted increases to this fraction of the absolute starting value.
/// The ordinary Wolfe test takes precedence over approximate acceptance.
#[pyfunction(signature = (objective, starting_point, direction, maximum_step, *, trial_gradient, directional_derivative=None, options=None, starting_value=None, bounds=None, constraints=None, nonfinite_policy="error", inequality_tolerances=None, equality_tolerances=None, evaluation=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Standalone line search exposes independent domain, derivative, and reuse controls."
)]
fn approximate_wolfe_search<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    starting_point: RealArray1,
    direction: RealArray1,
    #[pyo3(from_py_with = super::scalars::checked_extract)] maximum_step: f64,
    trial_gradient: Bound<'py, PyAny>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] directional_derivative: Option<f64>,
    options: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] starting_value: Option<f64>,
    bounds: Option<&Bound<'py, PyAny>>,
    constraints: Option<Bound<'py, PyAny>>,
    nonfinite_policy: &str,
    inequality_tolerances: Option<RealArray1>,
    equality_tolerances: Option<RealArray1>,
    evaluation: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let LineSearchOptions::ApproximateWolfe(settings) =
        standalone_options(py, options, "approximate-wolfe-search")?
    else {
        unreachable!("selected ApproximateWolfe policy")
    };
    let bounds = bounds.map(super::extract_point_bounds).transpose()?;
    let merit_inputs = MeritInputs {
        constraints,
        nonfinite_policy: nonfinite_policy.to_owned(),
        inequality_tolerances,
        equality_tolerances,
        evaluation,
    };
    if !trial_gradient.is_callable() {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "trial_gradient must be callable",
        ));
    }
    let errors = RefCell::new(None);
    let gradient = |point: ArrayView1<'_, f64>| match trial_gradient
        .call1((point.to_owned().into_pyarray(py),))
        .and_then(|value| value.extract::<RealArray1>())
    {
        Ok(array) => Ok(array.0),
        Err(error) => callback_failure(&errors, error),
    };
    let result = search_objective(
        py,
        &objective,
        merit_inputs,
        |scalar| {
            line_search::approximate_wolfe_search(
                scalar,
                starting_point.as_array(),
                direction.as_array(),
                maximum_step,
                bounds.as_ref(),
                &mut { gradient },
                directional_derivative,
                &settings,
                starting_value,
            )
        },
        |evaluator| {
            line_search::approximate_wolfe_search_with_evaluator(
                evaluator,
                starting_point.as_array(),
                direction.as_array(),
                maximum_step,
                bounds.as_ref(),
                &mut { gradient },
                directional_derivative,
                &settings,
                starting_value,
            )
        },
        super::gradient::line_to_python,
    );
    if let Some(error) = errors.into_inner() {
        return Err(error);
    }
    result
}

/// Return a required field of a custom line-search result; a missing field raises `ValueError`.
fn required<'py>(dictionary: &Bound<'py, PyDict>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    dictionary
        .get_item(name)?
        .ok_or_else(|| PyValueError::new_err(format!("custom line-search result requires {name}")))
}

/// Parse a custom line-search result: `step_size`, `converged`, and the optional `iterations` and `n_trials`.
///
/// The native probe count gives `n_trials`; a different reported `n_trials` raises `ValueError`.
fn selection_from_python(value: &Bound<'_, PyAny>, probes: usize) -> PyResult<LineSearchResult> {
    let dictionary = value.cast::<PyDict>()?;
    for (key, _) in dictionary {
        let name: String = key.extract()?;
        if !matches!(
            name.as_str(),
            "step_size" | "converged" | "n_trials" | "iterations"
        ) {
            return Err(PyValueError::new_err(format!(
                "unknown custom line-search result field: {name}"
            )));
        }
    }
    if let Some(count) = dictionary.get_item("n_trials")?
        && super::scalars::checked_extract::<usize>(&count)? != probes
    {
        return Err(PyValueError::new_err(
            "custom n_trials must equal the actual number of successful native probes",
        ));
    }
    let mut iterations = Vec::new();
    if let Some(records) = dictionary.get_item("iterations")? {
        for record in records.try_iter()? {
            let record = record?;
            let record = record.cast::<PyDict>()?;
            for (key, _) in record {
                let name: String = key.extract()?;
                if !matches!(
                    name.as_str(),
                    "iteration"
                        | "phase"
                        | "step_size"
                        | "point"
                        | "objective_value"
                        | "directional_derivative"
                        | "working_interval"
                ) {
                    return Err(PyValueError::new_err(format!(
                        "unknown custom line-search trace field: {name}"
                    )));
                }
            }
            let label: String = required(record, "phase")?.extract()?;
            if label.trim().is_empty() {
                return Err(PyValueError::new_err(
                    "custom line-search phase must be a nonempty label",
                ));
            }
            iterations.push(LineSearchIteration {
                iteration: super::scalars::checked_extract(&required(record, "iteration")?)?,
                phase: LineSearchPhase::Custom(label),
                step_size: super::scalars::checked_extract(&required(record, "step_size")?)?,
                point: required(record, "point")?.extract::<RealArray1>()?.0,
                objective_value: dictionary_optional_scalar(record, "objective_value")?,
                directional_derivative: dictionary_optional_scalar(
                    record,
                    "directional_derivative",
                )?,
                working_interval: super::scalars::checked_extract(&required(
                    record,
                    "working_interval",
                )?)?,
            });
        }
    }
    Ok(LineSearchResult {
        step_size: super::scalars::checked_extract(&required(dictionary, "step_size")?)?,
        converged: super::scalars::checked_extract(&required(dictionary, "converged")?)?,
        n_trials: probes,
        iterations,
        ..Default::default()
    })
}

/// Return an optional real field; a missing field and None both give None.
fn dictionary_optional_scalar(dictionary: &Bound<'_, PyDict>, name: &str) -> PyResult<Option<f64>> {
    dictionary
        .get_item(name)?
        .map(|value| super::scalars::checked_extract(&value))
        .transpose()
        .map(Option::flatten)
}

/// Only smooth methods supply trial gradients.
pub(super) enum Probes<'a> {
    Smooth(&'a mut dyn line_search::LineTrials),
    Merit(&'a mut dyn Objective),
}

/// Run a custom Python line search `callback(point, direction, maximum_step)`.
///
/// The callback returns a result dict directly, or is a generator. Each yield requests one finite point
/// inside the bounds; the native side evaluates it with the counted objective and sends back the value.
/// The generator returns the result dict. The native side checks the selected step and evaluates its
/// endpoint. The objective is a native borrow, so it never reaches Python.
#[allow(
    clippy::too_many_arguments,
    reason = "The adapter needs native domain evidence and the shared Python exception slot."
)]
pub(super) fn custom_search(
    py: Python<'_>,
    callback: &Bound<'_, PyAny>,
    mut objective: Probes<'_>,
    point: ArrayView1<'_, f64>,
    direction: ArrayView1<'_, f64>,
    maximum_step: f64,
    bounds: &PointBounds,
    errors: &RefCell<Option<PyErr>>,
) -> Result<LineSearchResult> {
    let request = match callback.call1((
        point.to_owned().into_pyarray(py),
        direction.to_owned().into_pyarray(py),
        maximum_step,
    )) {
        Ok(value) => value,
        Err(error) => return callback_failure(errors, error),
    };
    if request.is_instance_of::<PyDict>() {
        return selection_from_python(&request, 0).map_err(|error| {
            let _: Result<()> = callback_failure(errors, error);
            DesignOptError::Evaluation("invalid custom line-search result".into())
        });
    }
    let mut next = request.call_method1("send", (py.None(),));
    let mut probes = 0;
    loop {
        let yielded = match next {
            Ok(value) => value,
            Err(error) if error.is_instance_of::<PyStopIteration>(py) => {
                let selection = error
                    .value(py)
                    .getattr("value")
                    .and_then(|value| selection_from_python(&value, probes));
                return match selection {
                    Ok(value) => Ok(value),
                    Err(error) => callback_failure(errors, error),
                };
            }
            Err(error) => return callback_failure(errors, error),
        };
        let gradient = yielded
            .extract::<(String, Bound<'_, PyAny>)>()
            .ok()
            .filter(|(name, _)| name == "trial_gradient");
        let requested = gradient.as_ref().map_or(&yielded, |(_, point)| point);
        let probe = requested.extract::<RealArray1>().and_then(|array| {
            if !bounds.contains(array.0.view()) {
                Err(PyValueError::new_err(
                    "custom line-search probes must be finite box-feasible vectors of the design dimension",
                ))
            } else {
                Ok(array.0)
            }
        });
        let probe = match probe {
            Ok(value) => value,
            Err(error) => {
                let _: Result<()> = callback_failure(errors, error);
                let _ = request.call_method0("close");
                return Err(DesignOptError::Evaluation(
                    "invalid custom line-search probe".into(),
                ));
            }
        };
        if gradient.is_some() {
            let Probes::Smooth(trials) = &mut objective else {
                let _ = request.call_method0("close");
                return callback_failure(
                    errors,
                    PyValueError::new_err("the SQP merit has no smooth trial_gradient"),
                );
            };
            let derivative = match trials.trial_gradient(probe.view()) {
                Ok(value) => value,
                Err(error) => {
                    if let Err(cleanup) = request.call_method0("close") {
                        let _: Result<()> = callback_failure(errors, cleanup);
                    }
                    return Err(error);
                }
            };
            next = request.call_method1("send", (derivative.into_pyarray(py),));
            continue;
        }
        let scalar: &mut dyn Objective = match &mut objective {
            Probes::Smooth(trials) => *trials,
            Probes::Merit(merit) => *merit,
        };
        let value = match scalar.evaluate(probe.view()) {
            Ok(value) => value,
            Err(error) => {
                if let Err(cleanup) = request.call_method0("close") {
                    let _: Result<()> = callback_failure(errors, cleanup);
                }
                return Err(error);
            }
        };
        probes += 1;
        next = request.call_method1("send", (value,));
    }
}

/// Register the standalone line search bindings; a custom line search goes through `optimize_gradient`.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(brent_search, module)?)?;
    module.add_function(wrap_pyfunction!(golden_section_search, module)?)?;
    module.add_function(wrap_pyfunction!(backtracking_search, module)?)?;
    module.add_function(wrap_pyfunction!(strong_wolfe_search, module)?)?;
    module.add_function(wrap_pyfunction!(approximate_wolfe_search, module)?)?;
    Ok(())
}
