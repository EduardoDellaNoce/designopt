//! Copy point evidence into Python dictionaries. Typed objects and tuples need explicit conversions.

use super::constrained::PyConstraintResiduals;
use designopt_core::StencilDerivativeResult;
use designopt_point::ObjectiveEvaluation;
use designopt_point::constrained::{
    AugmentedLagrangianDiagnostics, ConstraintLinearization, StationarityEvidence,
};
use designopt_point::programming::{InfeasibilityCandidate, ProgramBounds};
use numpy::IntoPyArray;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

/// Keep placeholders for fields with a Python-specific representation.
pub(super) fn record<'py>(
    py: Python<'py>,
    value: &impl serde::Serialize,
    replaced: &'static [&'static str],
) -> PyResult<Bound<'py, PyDict>> {
    Ok(super::regions::to_python_except(py, value, replaced)?
        .into_bound(py)
        .cast_into::<PyDict>()?)
}

/// The Python interface groups some fields in a different order from the native records.
pub(super) fn move_before<'py>(
    fields: Bound<'py, PyDict>,
    keys: &[&str],
    before: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let ordered = PyDict::new(fields.py());
    for (name, value) in fields.iter() {
        let field = name.extract::<&str>()?;
        if field == before {
            for &key in keys {
                ordered.set_item(key, fields.as_any().get_item(key)?)?;
            }
        }
        if !keys.contains(&field) {
            ordered.set_item(name, value)?;
        }
    }
    Ok(ordered)
}

/// Convert the history once, including any Python-specific fields on each iteration.
pub(super) fn with_history<'py, T>(
    py: Python<'py>,
    result: &impl serde::Serialize,
    history: &[T],
    convert: fn(Python<'py>, &T) -> PyResult<Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let item = record(py, result, &["history"])?;
    let records = PyList::empty(py);
    for step in history {
        records.append(convert(py, step)?)?;
    }
    item.set_item("history", records)?;
    Ok(item)
}

/// Keep the working interval as a Python tuple. The evidence serializer copies tuples as lists.
pub(super) fn line_trial<'py>(
    py: Python<'py>,
    trial: &designopt_point::LineSearchIteration,
) -> PyResult<Bound<'py, PyDict>> {
    let item = record(py, trial, &["working_interval"])?;
    item.set_item("working_interval", trial.working_interval)?;
    Ok(item)
}

/// Copy a list of optional merit records; a None entry marks a row without a record.
pub(super) fn optional_evaluations<'py>(
    py: Python<'py>,
    records: &[Option<ObjectiveEvaluation>],
) -> PyResult<Bound<'py, pyo3::types::PyList>> {
    let items = pyo3::types::PyList::empty(py);
    for record in records {
        items.append(optional_evaluation(py, record.as_ref())?)?;
    }
    Ok(items)
}

/// Copy the state of one completed iteration that a custom convergence rule receives.
///
/// The record holds `iteration` (one-based), `point` and `starting_point` (copies of the accepted
/// design after and before the iteration), `objective_value` and `starting_objective_value` (the
/// values at those designs), `tolerance` (the absolute objective-change tolerance of the method),
/// and `constraints` (the `ConstraintResiduals` at `point`, or None for the unconstrained gradient
/// methods).
pub(super) fn convergence_state<'py>(
    py: Python<'py>,
    state: &designopt_point::ConvergenceState<'_>,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("iteration", state.iteration)?;
    item.set_item("point", state.point.to_owned().into_pyarray(py))?;
    item.set_item(
        "starting_point",
        state.starting_point.to_owned().into_pyarray(py),
    )?;
    item.set_item("objective_value", state.objective_value)?;
    item.set_item("starting_objective_value", state.starting_objective_value)?;
    item.set_item("tolerance", state.tolerance)?;
    item.set_item(
        "constraints",
        state
            .constraints
            .map(|residuals| {
                Py::new(
                    py,
                    PyConstraintResiduals {
                        inner: residuals.clone(),
                    },
                )
            })
            .transpose()?,
    )?;
    Ok(item)
}

/// Copy one finite-difference record of a solver derivative, or None when the record was not kept.
///
/// The record holds the probe rows, the raw responses, the steps, and the conditioning record. A
/// constrained Jacobian record keeps `-inf` in the column of an inactive inequality.
pub(super) fn derivative_record<'py>(
    py: Python<'py>,
    record: Option<&StencilDerivativeResult>,
) -> PyResult<Option<Py<PyAny>>> {
    record
        .map(|record| super::regions::to_python(py, record))
        .transpose()
}

/// Copy the merit decomposition of one evaluated design.
///
/// The record keeps the raw objective columns, the scalarized objective `u`, the merit, the
/// observed residuals, the three penalty and barrier totals, and one term per residual. Terms are
/// finite or `+inf`.
pub(super) fn objective_evaluation<'py>(
    py: Python<'py>,
    value: &ObjectiveEvaluation,
) -> PyResult<Bound<'py, PyDict>> {
    let item = record(py, value, &["constraints"])?;
    item.set_item(
        "constraints",
        value
            .constraints
            .as_ref()
            .map(|inner| PyConstraintResiduals {
                inner: inner.clone(),
            }),
    )?;
    Ok(item)
}

/// Copy an optional merit decomposition; None when the solver did not keep it.
pub(super) fn optional_evaluation<'py>(
    py: Python<'py>,
    value: Option<&ObjectiveEvaluation>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    value
        .map(|value| objective_evaluation(py, value))
        .transpose()
}

/// Copy the objective gradient and the residual Jacobians at one design.
pub(super) fn linearization<'py>(
    py: Python<'py>,
    value: &ConstraintLinearization,
) -> PyResult<Bound<'py, PyDict>> {
    record(py, value, &[])
}

/// Copy the start and the progress measure of one augmented-Lagrangian subproblem.
pub(super) fn augmented_lagrangian<'py>(
    py: Python<'py>,
    value: &AugmentedLagrangianDiagnostics,
) -> PyResult<Bound<'py, PyDict>> {
    record(py, value, &[])
}

/// Copy the inclusive variable bounds of a program; an infinite endpoint means no bound.
pub(super) fn program_bounds<'py>(
    py: Python<'py>,
    value: &ProgramBounds,
) -> PyResult<Bound<'py, PyDict>> {
    record(py, value, &[])
}

/// Copy one tested Phase-I dual candidate of an infeasibility proof.
///
/// `contradiction` and `stationarity_residual` are None when the proof failed or did not compute
/// them.
pub(super) fn infeasibility_candidate<'py>(
    py: Python<'py>,
    value: &InfeasibilityCandidate,
) -> PyResult<Bound<'py, PyDict>> {
    record(py, value, &[])
}

/// Copy the verdict and the record of one constrained first-order stationarity check.
///
/// `measure` and `directional_derivative` are None when the verification program value is not
/// finite. `linearization` and `linear_program` are None when the check needed no derivative or no
/// program.
pub(super) fn stationarity_evidence<'py>(
    py: Python<'py>,
    value: &StationarityEvidence,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("stationary", value.stationary)?;
    item.set_item("measure", value.measure)?;
    item.set_item("threshold", value.threshold)?;
    item.set_item("direction", value.direction.to_owned().into_pyarray(py))?;
    item.set_item("directional_derivative", value.directional_derivative)?;
    item.set_item(
        "linearization",
        value
            .linearization
            .as_ref()
            .map(|value| linearization(py, value))
            .transpose()?,
    )?;
    item.set_item(
        "active_inequalities",
        value.active_inequalities.to_owned().into_pyarray(py),
    )?;
    item.set_item(
        "active_lower_bounds",
        value.active_lower_bounds.to_owned().into_pyarray(py),
    )?;
    item.set_item(
        "active_upper_bounds",
        value.active_upper_bounds.to_owned().into_pyarray(py),
    )?;
    item.set_item(
        "linear_program",
        value
            .linear_program
            .as_ref()
            .map(|result| super::programming::result_to_python(py, result.clone()))
            .transpose()?,
    )?;
    item.set_item("gradient_evaluations", value.gradient_evaluations)?;
    item.set_item("jacobian_evaluations", value.jacobian_evaluations)?;
    Ok(item)
}
