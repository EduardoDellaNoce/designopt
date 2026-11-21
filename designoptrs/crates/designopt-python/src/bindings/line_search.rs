//! Expose native scalar searches and drive custom Python generators through counted native probes.

use super::{RealArray1, callback_failure, native_error};
use designopt_core::{DesignOptError, Result};
use designopt_point::PointBounds;
use designopt_point::line_search::{self, LineSearchOptions, LineSearchPhase};
use designopt_point::{LineSearchIteration, LineSearchResult, Objective};
use ndarray::ArrayView1;
use numpy::IntoPyArray;
use pyo3::exceptions::{PyStopIteration, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::cell::RefCell;

/// Select standalone native controls without mutating the caller's dictionary.
fn standalone_options(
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

/// Optional merit inputs of a standalone line search: constraints, tolerances, nonfinite policy, and policy.
///
/// Without `constraints` and `evaluation` the search uses the plain objective. With either one it searches the
/// merit of the native `ObjectiveEvaluator`: the objective plus the terms of `evaluation` (an `EvaluationOptions`
/// record; the default has no term) at the residuals of `constraints`, and the result keeps the accepted record.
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
fn search_objective<'py>(
    py: Python<'py>,
    objective: &Bound<'py, PyAny>,
    merit_inputs: MeritInputs<'py>,
    plain: impl FnOnce(
        &mut dyn Objective,
    ) -> Result<designopt_point::line_search::ScalarLineSearchResult>,
    merit: impl FnOnce(
        &mut designopt_point::merit::ObjectiveEvaluator<'_, '_>,
    ) -> Result<designopt_point::line_search::ScalarLineSearchResult>,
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
    super::gradient::line_to_python(py, &result.map_err(native_error)?)
}

/// Minimize a finite scalar along a finite nonnegative line using native golden-section search.
///
/// Objective receives an owned float64 vector and returns a finite real scalar.
/// Starting point and direction have matching nonempty finite dimensions.
/// Maximum step is nonnegative and can be infinite. Optional bounds keep trials inside the callback domain. Optional starting_value reuses the
/// supplied finite starting scalar. Options configure bracketing, sectioning,
/// final interpolation, and history. Return selected and best verified points,
/// optional selected objective, exact evaluation count, and phase/interval history.
/// Unimodality permits interval reduction. Multimodal objectives can lose better
/// regions. The final proposal is evaluated and accepted only when its scalar improves the start.
/// Optional constraints (ConstraintResiduals with the optional tolerances and nonfinite_policy) or an
/// evaluation record switch the search to the merit of the native objective evaluator; the result then
/// keeps accepted_evaluation, and a +inf trial merit is a rejected trial.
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
    )
}

/// Shorten a finite nonnegative line step until native Armijo sufficient decrease passes.
///
/// Inputs follow golden_section_search. An optional finite directional derivative
/// avoids native bound-aware finite-difference probes. The Armijo test accepts equality.
/// Return selected and best verified endpoints, actual counts, and optional phase
/// history. Zero step means no tested step passed the scalar sufficient-decrease inequality.
/// The decrease test uses the supplied scalar directional derivative and trial multiplier.
/// Merit inputs follow golden_section_search; a +inf merit at a slope probe raises RuntimeError.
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
        standalone_options(py, options, "backtracking_search")?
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
    )
}

/// Extract a required diagnostic field without replacing missing evidence with a numeric value.
fn required<'py>(dictionary: &Bound<'py, PyDict>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    dictionary
        .get_item(name)?
        .ok_or_else(|| PyValueError::new_err(format!("custom line-search result requires {name}")))
}

/// Parse a custom selection and trace; actual native probe work supplies n_trials.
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
    })
}

/// Preserve an optional real diagnostic scalar; missing and None remain unavailable.
fn dictionary_optional_scalar(dictionary: &Bound<'_, PyDict>, name: &str) -> PyResult<Option<f64>> {
    dictionary
        .get_item(name)?
        .map(|value| super::scalars::checked_extract(&value))
        .transpose()
        .map(Option::flatten)
}

/// Drive an owned-point request generator without storing a borrowed native objective in Python.
///
/// The callback receives copied point/direction vectors and a maximum multiplier.
/// It returns a selection dictionary directly or a generator. Each generator
/// yield requests one finite box-feasible point. Rust evaluates the request
/// through the counted native objective and sends back its scalar. The generator
/// returns the selection dictionary. Native code checks the selected multiplier
/// and independently verifies its endpoint. No history values are synthesized.
#[allow(
    clippy::too_many_arguments,
    reason = "The adapter needs native domain evidence and the shared Python exception slot."
)]
pub(super) fn custom_search(
    py: Python<'_>,
    callback: &Bound<'_, PyAny>,
    objective: &mut dyn Objective,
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
        let probe = yielded.extract::<RealArray1>().and_then(|array| {
            if array.0.len() != bounds.dimension() || array.0.iter().enumerate().any(|(i, &x)| !x.is_finite() || x < bounds.lower()[i] || x > bounds.upper()[i]) {
                Err(PyValueError::new_err("custom line-search probes must be finite box-feasible vectors of the design dimension"))
            } else { Ok(array.0) }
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
        let value = match objective.evaluate(probe.view()) {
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

/// Register standalone searches; custom searches integrate through optimize_gradient.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(golden_section_search, module)?)?;
    module.add_function(wrap_pyfunction!(backtracking_search, module)?)?;
    Ok(())
}
