//! Expose nonlinear integer searches and spatial subdivision with their local solve evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::RefCell;
use std::rc::Rc;

use super::constrained::PyConstraintResiduals;
use super::point::{PythonConstraints, PythonObjective};
use super::scalars::checked_extract;
use super::{
    PyPointBounds, RealArray1, RealArrayDyn, callback_failure, counts_to_python, native_error,
    point_records,
};
use designopt_point::branch_and_bound::BranchAndBoundOptions;
use designopt_point::constrained::{ConstrainedCallbacks, ConstraintCallback};
use designopt_point::intervals::Interval;
use designopt_point::nonlinear_branch_and_bound::{
    NonlinearBranchAndBoundIteration, NonlinearBranchAndBoundOptions,
    NonlinearBranchAndBoundResult, nonlinear_branch_and_bound_with_callbacks,
};
use designopt_point::outer_approximation::{
    OuterApproximationIteration, OuterApproximationOptions, OuterApproximationResult,
    outer_approximation_with_callbacks,
};
use designopt_point::spatial_branch_and_bound::{
    IntervalHessians, SpatialBranchAndBoundIteration, SpatialBranchAndBoundOptions,
    SpatialBranchAndBoundResult, spatial_branch_and_bound_with_callbacks,
};
use designopt_point::workflow::{PointProblem, PointSolver};
use numpy::ToPyArray;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

type ErrorSlot = Rc<RefCell<Option<PyErr>>>;

/// Restrict the local solver before parsing its options to prevent recursive searches.
fn local_solver(
    py: Python<'_>,
    options: &Bound<'_, PyDict>,
    errors: &ErrorSlot,
) -> PyResult<PointSolver> {
    let name = options
        .get_item("local_solver")?
        .map(|name| name.extract::<String>())
        .transpose()?
        .unwrap_or_else(|| "sqp".into());
    if designopt_core::choice!(&name, ["sqp", "interior-point"]).is_none() {
        return Err(PyValueError::new_err(
            "local_solver must be sqp or interior-point",
        ));
    }
    let local_options = options
        .get_item("local_options")?
        .filter(|value| !value.is_none());
    let settings = local_options
        .as_ref()
        .map(|value| value.cast::<PyDict>())
        .transpose()?;
    super::workflow::point_solver(py, &name, settings, errors)
}

/// Use the same cut, branching and budget controls as the direct linear solver.
fn master_options(value: &Bound<'_, PyAny>) -> PyResult<Option<BranchAndBoundOptions>> {
    if value.is_none() {
        return Ok(None);
    }
    super::branch_and_bound::read_options(Some(value.cast::<PyDict>()?)).map(Some)
}

/// The direct solvers and workflow share one reader for each native option type.
macro_rules! options_reader {
    ($reader:ident, $settings:ident $(, $field:ident => $read:ident)*) => {
        pub(super) fn $reader(
            py: Python<'_>,
            options: Option<&Bound<'_, PyDict>>,
            errors: &ErrorSlot,
        ) -> PyResult<$settings> {
            let Some(options) = options else {
                return Ok($settings::default());
            };
            let mut controls = $settings {
                local_solver: Box::new(local_solver(py, options, errors)?),
                ..Default::default()
            };
            for (key, value) in options {
                match key.extract::<&str>()? {
                    "local_solver" | "local_options" => {}
                    "absolute_gap" => controls.absolute_gap = checked_extract(&value)?,
                    "relative_gap" => controls.relative_gap = checked_extract(&value)?,
                    "max_iterations" => controls.max_iterations = checked_extract(&value)?,
                    "max_evaluations" => controls.max_evaluations = checked_extract(&value)?,
                    "retain_history" => controls.retain_history = checked_extract(&value)?,
                    "history_stride" => controls.history_stride = checked_extract(&value)?,
                    "history_limit" => controls.history_limit = checked_extract(&value)?,
                    $(stringify!($field) => controls.$field = $read(&value)?,)*
                    name => return Err(PyValueError::new_err(format!(
                        "unknown {} option: {name}", stringify!($settings)
                    ))),
                }
            }
            Ok(controls)
        }
    };
}

options_reader!(nonlinear_options, NonlinearBranchAndBoundOptions, assume_convex => checked_extract);
options_reader!(outer_options, OuterApproximationOptions, assume_convex => checked_extract, master_options => master_options);
options_reader!(spatial_options, SpatialBranchAndBoundOptions);

type SettingsReader<'py, O> =
    fn(Python<'py>, Option<&Bound<'py, PyDict>>, &ErrorSlot) -> PyResult<O>;

/// Keep all observation, derivative and progress callbacks in one exception slot.
#[allow(
    clippy::too_many_arguments,
    reason = "The three search methods share problem controls and have distinct evidence types."
)]
fn solve<'py, O, I, R>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    initial_design: RealArrayDyn,
    bounds: &Bound<'py, PyAny>,
    integer_variables: Option<Vec<usize>>,
    constraints: Option<Bound<'py, PyAny>>,
    linear_constraints: Option<&Bound<'py, PyDict>>,
    linear_tolerance: Option<f64>,
    nonfinite_policy: &str,
    inequality_tolerances: Option<RealArray1>,
    equality_tolerances: Option<RealArray1>,
    options: Option<&Bound<'py, PyDict>>,
    gradient: Option<Bound<'py, PyAny>>,
    jacobian: Option<Bound<'py, PyAny>>,
    progress: Option<Bound<'py, PyAny>>,
    vectorized: bool,
    read: SettingsReader<'py, O>,
    iteration: fn(Python<'py>, &I) -> PyResult<Bound<'py, PyDict>>,
    run: impl FnOnce(
        &mut PointProblem<'_, '_>,
        &O,
        &mut ConstrainedCallbacks<'_>,
        Option<&mut (dyn FnMut(&I) -> bool + '_)>,
        &ErrorSlot,
    ) -> designopt_core::Result<R>,
    convert: fn(Python<'py>, &R, &O) -> PyResult<Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    for (name, callback) in [
        ("objective", Some(&objective)),
        ("constraints", constraints.as_ref()),
        ("gradient", gradient.as_ref()),
        ("jacobian", jacobian.as_ref()),
        ("progress", progress.as_ref()),
    ] {
        if callback.is_some_and(|function| !function.is_callable()) {
            return Err(PyTypeError::new_err(format!("{name} must be callable")));
        }
    }
    if constraints.is_none()
        && (jacobian.is_some() || inequality_tolerances.is_some() || equality_tolerances.is_some())
    {
        return Err(PyValueError::new_err(
            "jacobian and nonlinear tolerances require a constraints callback",
        ));
    }
    let domain = super::extract_point_bounds(bounds)?;
    let errors = Rc::new(RefCell::new(None));
    let settings = read(py, options, &errors)?;
    let mut scalar = PythonObjective {
        py,
        callable: &objective,
        errors: &errors,
        vectorized,
    };
    let mut residuals = constraints.as_ref().map(|callable| PythonConstraints {
        py,
        callable,
        errors: &errors,
        vectorized,
    });
    let mut linear = super::interpolation::linear_rows(
        domain.dimension(),
        linear_constraints,
        linear_tolerance,
        constraints.is_some(),
    )?;
    let mut source = if let Some(rows) = &mut linear {
        Some(super::interpolation::bind_linear(rows, linear_tolerance)?)
    } else {
        super::constrained::gradient_constraints(
            residuals
                .as_mut()
                .map(|provider| provider as &mut dyn ConstraintCallback),
            inequality_tolerances,
            equality_tolerances,
            nonfinite_policy,
            None,
            errors.clone(),
        )?
        .0
    };
    let mut problem = PointProblem {
        objective: &mut scalar,
        constraints: source.as_mut(),
        bounds: domain.clone(),
        initial_design: super::workflow::design_rows(initial_design)?,
        integer_variables: integer_variables.unwrap_or_default(),
        evaluation_budget: Default::default(),
    };
    let providers = PyDict::new(py);
    providers.set_item("gradient", gradient)?;
    providers.set_item("jacobian", jacobian)?;
    let mut observer = |step: &I| {
        let reply = iteration(py, step)
            .and_then(|item| progress.as_ref().expect("supplied progress").call1((item,)))
            .and_then(|value| checked_extract::<bool>(&value));
        match reply {
            Ok(stop) => stop,
            Err(error) => {
                let _: designopt_core::Result<()> = callback_failure(&errors, error);
                true
            }
        }
    };
    let result = super::constrained_callbacks::with_callbacks(
        py,
        Some(&providers),
        &domain,
        &errors,
        |callbacks| {
            run(
                &mut problem,
                &settings,
                callbacks,
                if progress.is_some() {
                    Some(&mut observer)
                } else {
                    None
                },
                &errors,
            )
        },
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    convert(py, &result.map_err(native_error)?, &settings)
}

/// Progress and retained history use the same constraint and bound objects.
fn nonlinear_step<'py>(
    py: Python<'py>,
    step: &NonlinearBranchAndBoundIteration,
) -> PyResult<Bound<'py, PyDict>> {
    let item = point_records::record(py, step, &["constraints"])?;
    item.set_item(
        "constraints",
        PyConstraintResiduals {
            inner: step.constraints.clone(),
        },
    )?;
    Ok(item)
}

fn outer_step<'py>(
    py: Python<'py>,
    step: &OuterApproximationIteration,
) -> PyResult<Bound<'py, PyDict>> {
    let item = point_records::record(py, step, &["constraints"])?;
    item.set_item(
        "constraints",
        PyConstraintResiduals {
            inner: step.constraints.clone(),
        },
    )?;
    Ok(item)
}

fn spatial_step<'py>(
    py: Python<'py>,
    step: &SpatialBranchAndBoundIteration,
) -> PyResult<Bound<'py, PyDict>> {
    let item = point_records::record(py, step, &["constraints", "bounds"])?;
    item.set_item(
        "constraints",
        PyConstraintResiduals {
            inner: step.constraints.clone(),
        },
    )?;
    item.set_item(
        "bounds",
        PyPointBounds {
            inner: step.bounds.clone(),
        },
    )?;
    Ok(item)
}

/// Retain the incumbent observation and every local solve with its own status and counts.
macro_rules! search_result {
    ($py:ident, $result:ident, $options:ident, $step:ident) => {{
        let item = PyDict::new($py);
        item.set_item("point", $result.point.to_pyarray($py))?;
        item.set_item("objective_value", $result.objective_value)?;
        item.set_item("initial_point", $result.initial_point.to_pyarray($py))?;
        item.set_item("initial_objective_value", $result.initial_objective_value)?;
        item.set_item(
            "final_constraints",
            $result
                .final_constraints
                .clone()
                .map(|inner| PyConstraintResiduals { inner }),
        )?;
        item.set_item("status", $result.status.as_str())?;
        item.set_item("solver_status", $result.solver_status.as_str())?;
        item.set_item("success", $result.success)?;
        item.set_item("feasible", $result.feasible)?;
        item.set_item("constraint_violation", $result.constraint_violation)?;
        item.set_item("message", &$result.message)?;
        item.set_item("n_iterations", $result.n_iterations)?;
        item.set_item("counts", counts_to_python($py, &$result.counts)?)?;
        item.set_item("elapsed_seconds", $result.elapsed_seconds)?;
        item.set_item("lower_bound", $result.lower_bound)?;
        item.set_item("absolute_gap", $result.absolute_gap)?;
        item.set_item("relative_gap", $result.relative_gap)?;
        item.set_item(
            "local_runs",
            super::local_run::runs_to_python(
                $py,
                &$result.local_runs,
                Some(&$options.local_solver),
            )?,
        )?;
        let history = PyList::empty($py);
        for step in &$result.history {
            history.append($step($py, step)?)?;
        }
        item.set_item("history", history)?;
        item
    }};
}

/// Preserve the distinction between a checked lower bound and a heuristic estimate.
pub(super) fn nonlinear_result<'py>(
    py: Python<'py>,
    result: &NonlinearBranchAndBoundResult,
    options: &NonlinearBranchAndBoundOptions,
) -> PyResult<Bound<'py, PyDict>> {
    let item = search_result!(py, result, options, nonlinear_step);
    item.set_item("heuristic_gap", result.heuristic_gap)?;
    item.set_item(
        "stationarity_evidence",
        result
            .stationarity_evidence
            .as_ref()
            .map(|value| point_records::stationarity_evidence(py, value))
            .transpose()?,
    )?;
    Ok(item)
}

/// Feasibility run indices refer to the unfiltered local run list.
pub(super) fn outer_result<'py>(
    py: Python<'py>,
    result: &OuterApproximationResult,
    options: &OuterApproximationOptions,
) -> PyResult<Bound<'py, PyDict>> {
    let item = search_result!(py, result, options, outer_step);
    item.set_item("heuristic_gap", result.heuristic_gap)?;
    item.set_item("feasibility_runs", &result.feasibility_runs)?;
    item.set_item(
        "stationarity_evidence",
        result
            .stationarity_evidence
            .as_ref()
            .map(|value| point_records::stationarity_evidence(py, value))
            .transpose()?,
    )?;
    Ok(item)
}

/// The convex relaxations and the original local solves have separate histories.
pub(super) fn spatial_result<'py>(
    py: Python<'py>,
    result: &SpatialBranchAndBoundResult,
    options: &SpatialBranchAndBoundOptions,
) -> PyResult<Bound<'py, PyDict>> {
    let item = search_result!(py, result, options, spatial_step);
    item.set_item("bound_rigorous", result.bound_rigorous)?;
    item.set_item(
        "relaxation_runs",
        super::local_run::runs_to_python(py, &result.relaxation_runs, Some(&options.local_solver))?,
    )?;
    Ok(item)
}

/// Minimize a nonlinear objective by branching on integer variables.
///
/// Supply one initial_design in PointBounds or DesignBox. List distinct zero-based
/// integer_variables with bounds in [-2**53, 2**53]. Callbacks must accept fractional inputs.
/// objective(point) returns a scalar and constraints(point) returns ConstraintResiduals.
/// With vectorized=True these callbacks receive a matrix and return one result per row.
/// Set inequality_tolerances and equality_tolerances for nonlinear rows. Alternatively,
/// supply linear_constraints and linear_tolerance. Explicit linear rows need no jacobian.
///
/// gradient(point) returns one entry per variable. jacobian(point) returns inequality
/// and equality matrices with one row per residual. Both accept counted request generators.
/// A checked bound requires exact derivatives and assume_convex=True in options. This
/// asserts a convex objective, convex inequalities and affine equalities. A false assertion
/// can discard better designs. With numerical derivatives the gap is heuristic.
///
/// Options select local_solver ('sqp' by default or 'interior-point') and local_options.
/// Set max_evaluations (100000 combined rows) and max_iterations (1000 nodes) on the search.
/// Larger absolute_gap (1e-5) or relative_gap (1e-6) can stop earlier with weaker bounds.
/// retain_history, history_stride and history_limit control node records. progress(node)
/// receives every completed node. True requests a stop.
///
/// Return the incumbent, bound, gap and local runs. Invalid inputs raise ValueError
/// or TypeError. Callback exceptions propagate.
#[pyfunction(signature = (objective, initial_design, bounds, *, integer_variables=None, constraints=None, linear_constraints=None, linear_tolerance=None, nonfinite_policy="error", inequality_tolerances=None, equality_tolerances=None, options=None, gradient=None, jacobian=None, progress=None, vectorized=false))]
#[allow(
    clippy::too_many_arguments,
    reason = "The binding exposes individual problem, derivative and progress controls."
)]
fn nonlinear_branch_and_bound<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    initial_design: RealArrayDyn,
    bounds: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = checked_extract)] integer_variables: Option<Vec<usize>>,
    constraints: Option<Bound<'py, PyAny>>,
    linear_constraints: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with = checked_extract)] linear_tolerance: Option<f64>,
    nonfinite_policy: &str,
    inequality_tolerances: Option<RealArray1>,
    equality_tolerances: Option<RealArray1>,
    options: Option<&Bound<'py, PyDict>>,
    gradient: Option<Bound<'py, PyAny>>,
    jacobian: Option<Bound<'py, PyAny>>,
    progress: Option<Bound<'py, PyAny>>,
    vectorized: bool,
) -> PyResult<Bound<'py, PyDict>> {
    solve(
        py,
        objective,
        initial_design,
        bounds,
        integer_variables,
        constraints,
        linear_constraints,
        linear_tolerance,
        nonfinite_policy,
        inequality_tolerances,
        equality_tolerances,
        options,
        gradient,
        jacobian,
        progress,
        vectorized,
        nonlinear_options,
        nonlinear_step,
        |problem, settings, callbacks, observer, _| {
            nonlinear_branch_and_bound_with_callbacks(problem, settings, callbacks, observer)
        },
        nonlinear_result,
    )
}

/// Alternate fixed-integer local solves with mixed-integer linear master problems.
///
/// Use the same objectives, starts, bounds, integer_variables and constraint callbacks
/// as nonlinear_branch_and_bound. Supply exact gradient(point) and jacobian(point) for
/// nonlinear rows. Explicit linear_constraints supply their own derivatives.
/// With assume_convex=True the objective and inequalities must be convex and equalities
/// affine. Numerical derivatives give a heuristic gap even under this assumption.
///
/// Options use the controls of nonlinear_branch_and_bound. master_options accepts
/// the options of branch_and_bound, including Gomory cuts. progress(step) receives
/// each completed master result inside the iteration record. True requests a stop.
///
/// Return the incumbent, gap, local runs and the indices of feasibility runs.
/// Invalid inputs raise ValueError or TypeError. Callback exceptions propagate.
#[pyfunction(signature = (objective, initial_design, bounds, *, integer_variables=None, constraints=None, linear_constraints=None, linear_tolerance=None, nonfinite_policy="error", inequality_tolerances=None, equality_tolerances=None, options=None, gradient=None, jacobian=None, progress=None, vectorized=false))]
#[allow(
    clippy::too_many_arguments,
    reason = "The binding exposes individual problem, derivative and progress controls."
)]
fn outer_approximation<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    initial_design: RealArrayDyn,
    bounds: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = checked_extract)] integer_variables: Option<Vec<usize>>,
    constraints: Option<Bound<'py, PyAny>>,
    linear_constraints: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with = checked_extract)] linear_tolerance: Option<f64>,
    nonfinite_policy: &str,
    inequality_tolerances: Option<RealArray1>,
    equality_tolerances: Option<RealArray1>,
    options: Option<&Bound<'py, PyDict>>,
    gradient: Option<Bound<'py, PyAny>>,
    jacobian: Option<Bound<'py, PyAny>>,
    progress: Option<Bound<'py, PyAny>>,
    vectorized: bool,
) -> PyResult<Bound<'py, PyDict>> {
    solve(
        py,
        objective,
        initial_design,
        bounds,
        integer_variables,
        constraints,
        linear_constraints,
        linear_tolerance,
        nonfinite_policy,
        inequality_tolerances,
        equality_tolerances,
        options,
        gradient,
        jacobian,
        progress,
        vectorized,
        outer_options,
        outer_step,
        |problem, settings, callbacks, observer, _| {
            outer_approximation_with_callbacks(problem, settings, callbacks, observer)
        },
        outer_result,
    )
}

/// Search a finite box with convex lower estimates and local solves.
///
/// Use the objective, initial_design, constraint and derivative callbacks of
/// nonlinear_branch_and_bound. All bounds must be finite. Integer variables are optional.
/// interval_hessians(box) receives one Interval per coordinate in a tuple. Return square
/// Interval matrices enclosing Hessians throughout the box, first for the objective,
/// then each nonlinear inequality and each nonlinear equality. Each matrix has one row
/// and column per variable. A rigorous bound needs exact first derivatives and rigorous
/// Hessian enclosures. Numerical estimates cannot certify optimality.
///
/// Options use the local solver, gap and history controls of nonlinear_branch_and_bound.
/// max_iterations defaults to 100 boxes. progress(step) sees each box and its curvature
/// correction. True requests a stop. The result separates relaxation_runs from local_runs
/// and reports bound_rigorous. Invalid inputs raise ValueError or TypeError.
/// Callback exceptions propagate.
#[pyfunction(signature = (objective, initial_design, bounds, *, integer_variables=None, constraints=None, linear_constraints=None, linear_tolerance=None, nonfinite_policy="error", inequality_tolerances=None, equality_tolerances=None, options=None, gradient=None, jacobian=None, interval_hessians=None, progress=None, vectorized=false))]
#[allow(
    clippy::too_many_arguments,
    reason = "The binding exposes individual problem, derivative and progress controls."
)]
fn spatial_branch_and_bound<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    initial_design: RealArrayDyn,
    bounds: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = checked_extract)] integer_variables: Option<Vec<usize>>,
    constraints: Option<Bound<'py, PyAny>>,
    linear_constraints: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with = checked_extract)] linear_tolerance: Option<f64>,
    nonfinite_policy: &str,
    inequality_tolerances: Option<RealArray1>,
    equality_tolerances: Option<RealArray1>,
    options: Option<&Bound<'py, PyDict>>,
    gradient: Option<Bound<'py, PyAny>>,
    jacobian: Option<Bound<'py, PyAny>>,
    interval_hessians: Option<Bound<'py, PyAny>>,
    progress: Option<Bound<'py, PyAny>>,
    vectorized: bool,
) -> PyResult<Bound<'py, PyDict>> {
    if interval_hessians
        .as_ref()
        .is_some_and(|provider| !provider.is_callable())
    {
        return Err(PyTypeError::new_err("interval_hessians must be callable"));
    }
    solve(
        py,
        objective,
        initial_design,
        bounds,
        integer_variables,
        constraints,
        linear_constraints,
        linear_tolerance,
        nonfinite_policy,
        inequality_tolerances,
        equality_tolerances,
        options,
        gradient,
        jacobian,
        progress,
        vectorized,
        spatial_options,
        spatial_step,
        |problem, settings, callbacks, observer, errors| {
            let mut enclose = |coordinates: &[Interval]| {
                super::intervals::call_interval_hessians(
                    interval_hessians
                        .as_ref()
                        .expect("supplied interval_hessians"),
                    coordinates,
                )
                .or_else(|error| callback_failure(errors, error))
            };
            let hessians = interval_hessians
                .as_ref()
                .map(|_| &mut enclose as &mut IntervalHessians<'_>);
            spatial_branch_and_bound_with_callbacks(
                problem, settings, callbacks, hessians, observer,
            )
        },
        spatial_result,
    )
}

/// Register the three searches with the native Python module.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(nonlinear_branch_and_bound, module)?)?;
    module.add_function(wrap_pyfunction!(outer_approximation, module)?)?;
    module.add_function(wrap_pyfunction!(spatial_branch_and_bound, module)?)
}
