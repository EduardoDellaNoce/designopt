//! Convert the point-solver evidence records that have no `serde` form into Python dictionaries.
//!
//! Each converter copies every native field under its native name. Unavailable values stay None,
//! and signed infinities keep their sign, because NumPy arrays and Python floats hold them unchanged.

use super::constrained::PyConstraintResiduals;
use designopt_core::StencilDerivativeResult;
use designopt_point::ObjectiveEvaluation;
use designopt_point::constrained::{
    AugmentedLagrangianDiagnostics, ConstraintLinearization, StationarityEvidence,
};
use designopt_point::programming::{InfeasibilityCandidate, ProgramBounds};
use numpy::IntoPyArray;
use pyo3::prelude::*;
use pyo3::types::PyDict;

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
/// The record holds `iteration` (one-based), `point` and `starting_point` (owned copies of the accepted design
/// after and before the iteration), `objective_value` and `starting_objective_value` (the scalars at those
/// designs), `tolerance` (the absolute objective-change tolerance of the method), and `constraints` (the
/// `ConstraintResiduals` at `point`, or None for the unconstrained gradient methods). DesignOptPy passes the
/// same fields in its `ConvergenceState`.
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
/// The record holds the probe rows, the raw responses, the steps, and the conditioning evidence. A
/// constrained Jacobian record keeps negative infinity in the column of an inactive inequality.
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
/// The record keeps the raw objective columns, the scalarized objective `u`, the merit, the observed
/// residuals, the three penalty and barrier totals, and one term per residual. Terms are finite or `+inf`.
pub(super) fn objective_evaluation<'py>(
    py: Python<'py>,
    value: &ObjectiveEvaluation,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("point", value.point.to_owned().into_pyarray(py))?;
    item.set_item(
        "base_objectives",
        value.base_objectives.to_owned().into_pyarray(py),
    )?;
    item.set_item("unconstrained_objective", value.unconstrained_objective)?;
    item.set_item("objective", value.objective)?;
    item.set_item(
        "constraints",
        value
            .constraints
            .as_ref()
            .map(|inner| PyConstraintResiduals {
                inner: inner.clone(),
            }),
    )?;
    item.set_item("inequality_penalty", value.inequality_penalty)?;
    item.set_item("equality_penalty", value.equality_penalty)?;
    item.set_item("barrier", value.barrier)?;
    item.set_item(
        "inequality_penalty_terms",
        value.inequality_penalty_terms.to_owned().into_pyarray(py),
    )?;
    item.set_item(
        "equality_penalty_terms",
        value.equality_penalty_terms.to_owned().into_pyarray(py),
    )?;
    item.set_item(
        "barrier_terms",
        value.barrier_terms.to_owned().into_pyarray(py),
    )?;
    Ok(item)
}

/// Copy an optional merit decomposition, keeping None when the solver did not retain it.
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
    let item = PyDict::new(py);
    item.set_item("point", value.point.to_owned().into_pyarray(py))?;
    item.set_item(
        "objective_gradient",
        value.objective_gradient.to_owned().into_pyarray(py),
    )?;
    item.set_item(
        "inequality_jacobian",
        value.inequality_jacobian.to_owned().into_pyarray(py),
    )?;
    item.set_item(
        "equality_jacobian",
        value.equality_jacobian.to_owned().into_pyarray(py),
    )?;
    Ok(item)
}

/// Copy the start and the progress measure of one augmented-Lagrangian subproblem.
pub(super) fn augmented_lagrangian<'py>(
    py: Python<'py>,
    value: &AugmentedLagrangianDiagnostics,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item(
        "starting_point",
        value.starting_point.to_owned().into_pyarray(py),
    )?;
    item.set_item(
        "starting_inequality_multipliers",
        value
            .starting_inequality_multipliers
            .to_owned()
            .into_pyarray(py),
    )?;
    item.set_item(
        "starting_equality_multipliers",
        value
            .starting_equality_multipliers
            .to_owned()
            .into_pyarray(py),
    )?;
    item.set_item("progress_measure", value.progress_measure)?;
    Ok(item)
}

/// Copy the inclusive variable bounds of a program; infinite endpoints mean no bound.
pub(super) fn program_bounds<'py>(
    py: Python<'py>,
    value: &ProgramBounds,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("lower", value.lower.to_owned().into_pyarray(py))?;
    item.set_item("upper", value.upper.to_owned().into_pyarray(py))?;
    Ok(item)
}

/// Copy one tested Phase-I dual candidate of an infeasibility proof.
///
/// `contradiction` and `stationarity_residual` are None when the proof failed or did not compute them.
pub(super) fn infeasibility_candidate<'py>(
    py: Python<'py>,
    value: &InfeasibilityCandidate,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("separation", value.separation)?;
    item.set_item(
        "inequality_multipliers",
        value.inequality_multipliers.to_owned().into_pyarray(py),
    )?;
    item.set_item(
        "equality_multipliers",
        value.equality_multipliers.to_owned().into_pyarray(py),
    )?;
    item.set_item("contradiction", value.contradiction)?;
    item.set_item("stationarity_residual", value.stationarity_residual)?;
    Ok(item)
}

/// Copy the verdict and the evidence of one constrained first-order stationarity check.
///
/// `measure` and `directional_derivative` are None when the verification program value is not finite.
/// `linearization` and `linear_program` are None when the check needed no derivative or no program.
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
