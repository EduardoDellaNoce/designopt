//! Evaluate and solve reusable scalarizations of deterministic vector objectives.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::constrained::PyConstraintResiduals;
use super::point::{PythonConstraints, PythonMultiObjective};
use super::scalars::checked_extract;
use super::{
    RealArray1, RealArray2, callback_failure, counts_to_python, extract_point_bounds, native_error,
    point_records,
};
use designopt_core::DesignOptError;
use designopt_point::constrained::NonlinearConstraints;
use designopt_point::scalarized_pareto_front::{
    self as native, ScalarizationMethod, ScalarizedParetoFrontOptions, ScalarizedParetoFrontResult,
    ScalarizedParetoIteration, ScalarizedProblem, VectorProblem,
};
use designopt_point::workflow::{PointProblem, SolverSelection, WorkflowOptions, solve};
use ndarray::{Array1, Array2};
use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::cell::RefCell;
use std::rc::Rc;

type Errors = Rc<RefCell<Option<PyErr>>>;

/// Bind a model for one synchronous operation. Preserve the first callback exception.
#[allow(
    clippy::too_many_arguments,
    reason = "The same vector problem inputs serve evaluation, solving and front generation."
)]
fn with_vector_problem<'py, R>(
    objective: &Bound<'py, PyAny>,
    initial_point: RealArray1,
    bounds: &Bound<'py, PyAny>,
    constraints: Option<&Bound<'py, PyAny>>,
    inequality_tolerances: Option<RealArray1>,
    equality_tolerances: Option<RealArray1>,
    evaluation_budget: Option<usize>,
    vectorized: bool,
    errors: &Errors,
    run: impl FnOnce(&mut VectorProblem<'_, '_>) -> designopt_core::Result<R>,
) -> PyResult<R> {
    let py = objective.py();
    if constraints.is_none() && (inequality_tolerances.is_some() || equality_tolerances.is_some()) {
        return Err(PyValueError::new_err(
            "nonlinear tolerances require a constraints callback",
        ));
    }
    let mut vector = PythonMultiObjective {
        py,
        callable: objective,
        errors,
        vectorized,
    };
    let mut callback = constraints.map(|callable| PythonConstraints {
        py,
        callable,
        errors,
        vectorized,
    });
    let mut source = callback
        .as_mut()
        .map(|callback| {
            NonlinearConstraints::with_optional_tolerances(
                callback,
                inequality_tolerances.map(|a| a.0),
                equality_tolerances.map(|a| a.0),
            )
        })
        .transpose()
        .map_err(native_error)?;
    let mut problem = VectorProblem::new(
        &mut vector,
        extract_point_bounds(bounds)?,
        initial_point.as_array(),
    );
    problem.constraints = source.as_mut();
    problem.evaluation_budget.total = evaluation_budget;
    let result = run(&mut problem);
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    result.map_err(native_error)
}

fn read_options(
    py: Python<'_>,
    record: Option<&Bound<'_, PyDict>>,
    errors: &Errors,
) -> PyResult<ScalarizedParetoFrontOptions> {
    let mut options = ScalarizedParetoFrontOptions::default();
    let Some(record) = record else {
        return Ok(options);
    };
    for (key, value) in record {
        let name: String = key.extract()?;
        match name.as_str() {
            "method" => {
                options.method = ScalarizationMethod::from_name(value.extract::<&str>()?)
                    .ok_or_else(|| PyValueError::new_err("unknown scalarization method"))?
            }
            "partitions" => options.partitions = checked_extract(&value)?,
            "primary" => options.primary = checked_extract(&value)?,
            "reference" => options.reference = value.extract::<Option<RealArray1>>()?.map(|a| a.0),
            "weight_floor" => options.weight_floor = checked_extract(&value)?,
            "augmentation" => options.augmentation = checked_extract(&value)?,
            "max_iterations" => options.max_iterations = checked_extract(&value)?,
            "max_evaluations" => options.max_evaluations = checked_extract(&value)?,
            "history_stride" => options.history_stride = checked_extract(&value)?,
            "history_limit" => options.history_limit = checked_extract(&value)?,
            "local_solver" | "local_options" => {}
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown ScalarizedParetoFrontOptions option: {name}"
                )));
            }
        }
    }
    options.local_solver = super::local_run::solver_from_python(py, Some(record), "sqp", errors)?;
    Ok(options)
}

fn result_to_python<'py>(
    py: Python<'py>,
    result: &ScalarizedParetoFrontResult,
    options: &ScalarizedParetoFrontOptions,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item(
        "pareto_designs",
        result.pareto_designs.clone().into_pyarray(py),
    )?;
    out.set_item(
        "pareto_objectives",
        result.pareto_objectives.clone().into_pyarray(py),
    )?;
    let residuals = PyList::empty(py);
    for row in &result.final_population_constraints {
        residuals.append(PyConstraintResiduals { inner: row.clone() })?;
    }
    out.set_item("final_population_constraints", residuals)?;
    out.set_item("constraint_violation", result.constraint_violation)?;
    out.set_item("qualification_available", result.qualification_available)?;
    out.set_item("feasible", result.feasible)?;
    out.set_item("status", result.status.as_str())?;
    out.set_item("solver_status", result.solver_status.as_str())?;
    out.set_item("success", result.success)?;
    out.set_item("budget_exhausted", result.budget_exhausted())?;
    out.set_item("message", &result.message)?;
    out.set_item("n_iterations", result.n_iterations)?;
    out.set_item("local_counts_complete", result.local_counts_complete)?;
    out.set_item("counts", counts_to_python(py, &result.counts)?)?;
    out.set_item("elapsed_seconds", result.elapsed_seconds)?;
    let history = PyList::empty(py);
    for row in &result.history {
        history.append(point_records::record(py, row, &[])?)?;
    }
    out.set_item("history", history)?;
    out.set_item(
        "initial_feasible_design",
        result.initial_feasible_design.clone().into_pyarray(py),
    )?;
    out.set_item("payoff_table", result.payoff_table.clone().into_pyarray(py))?;
    out.set_item(
        "ideal",
        result.ideal.as_ref().map(|v| v.clone().into_pyarray(py)),
    )?;
    out.set_item(
        "nadir",
        result.nadir.as_ref().map(|v| v.clone().into_pyarray(py)),
    )?;
    let runs = PyList::empty(py);
    for run in &result.subproblems {
        let row = PyDict::new(py);
        row.set_item("method", run.method.map(ScalarizationMethod::as_str))?;
        row.set_item("parameters", run.parameters.clone().into_pyarray(py))?;
        row.set_item(
            "objectives",
            run.objectives.as_ref().map(|v| v.clone().into_pyarray(py)),
        )?;
        row.set_item(
            "constraints",
            run.constraints
                .as_ref()
                .map(|v| PyConstraintResiduals { inner: v.clone() }),
        )?;
        row.set_item(
            "result",
            super::workflow::solve_result_to_python(py, &run.result, &options.local_solver, None)?,
        )?;
        row.set_item("dominated_by_archive", run.dominated_by_archive)?;
        row.set_item("local_counts_complete", run.local_counts_complete)?;
        row.set_item("gap", run.gap)?;
        runs.append(row)?;
    }
    out.set_item("subproblems", runs)?;
    out.set_item("archive_indices", &result.archive_indices)?;
    Ok(out)
}

/// Estimate nondominated tradeoffs from a payoff table and scalar subproblems.
///
/// Supply a deterministic objective with at least two finite minimized values,
/// one initial design and PointBounds or DesignBox. Optional constraints return
/// ConstraintResiduals. With vectorized=True, both callbacks take a matrix and
/// return one objective vector or residual record per row.
///
/// options.method selects chebyshev (default), achievement, epsilon-constraint
/// or normal-boundary-intersection. Set local_solver (default sqp), local_options,
/// partitions, primary, reference, weight_floor and augmentation to configure the grid.
/// max_iterations caps local attempts. max_evaluations and evaluation_budget cap original
/// callback rows, including objective rows evaluated inside transformed constraints.
/// progress receives each iteration before history_stride and history_limit discard records.
/// True stops the driver.
///
/// Returns the archive, payoff table and every local result. archive_indices
/// links archive rows to subproblems. A completed schedule gives no global
/// certificate. Invalid settings raise ValueError or TypeError. Callback exceptions propagate.
#[pyfunction(signature=(objective,initial_point,bounds,*,options=None,constraints=None,inequality_tolerances=None,equality_tolerances=None,evaluation_budget=None,progress=None,vectorized=false))]
#[allow(
    clippy::too_many_arguments,
    reason = "Expose model callbacks and solver controls independently."
)]
fn scalarized_pareto_front<'py>(
    py: Python<'py>,
    objective: &Bound<'py, PyAny>,
    initial_point: RealArray1,
    bounds: &Bound<'py, PyAny>,
    options: Option<&Bound<'py, PyDict>>,
    constraints: Option<&Bound<'py, PyAny>>,
    inequality_tolerances: Option<RealArray1>,
    equality_tolerances: Option<RealArray1>,
    #[pyo3(from_py_with=checked_extract)] evaluation_budget: Option<usize>,
    progress: Option<&Bound<'py, PyAny>>,
    vectorized: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let errors = Errors::default();
    let controls = read_options(py, options, &errors)?;
    let mut observe = |record: &ScalarizedParetoIteration| {
        let observed = point_records::record(py, record, &[])
            .and_then(|item| progress.expect("supplied callback").call1((item,)))
            .and_then(|value| checked_extract::<bool>(&value));
        observed.unwrap_or_else(|error| {
            let _ = callback_failure::<()>(&errors, error);
            true
        })
    };
    let result = with_vector_problem(
        objective,
        initial_point,
        bounds,
        constraints,
        inequality_tolerances,
        equality_tolerances,
        evaluation_budget,
        vectorized,
        &errors,
        |model| {
            native::scalarized_pareto_front(model, &controls, progress.map(|_| &mut observe as _))
        },
    )?;
    result_to_python(py, &result, &controls)
}

/// Limit all objectives except the zero-based primary column, in objective order.
/// Empty or nonfinite limits or an invalid primary index raise ValueError.
#[pyfunction(signature=(epsilon,*,primary=0))]
fn epsilon_constraint_problem(
    epsilon: RealArray1,
    #[pyo3(from_py_with=checked_extract)] primary: usize,
) -> PyResult<PyScalarizedProblem> {
    Ok(PyScalarizedProblem {
        inner: native::epsilon_constraint_problem(epsilon.as_array(), primary)
            .map_err(native_error)?,
    })
}

/// Minimize t plus augmentation times the weighted sum of objectives.
/// Each weighted deviation from the ideal must be at most t. Use positive
/// finite weights and finite nonnegative augmentation. Invalid data raise ValueError.
#[pyfunction(signature=(ideal,weights,*,augmentation=1e-4))]
fn chebyshev_problem(
    ideal: RealArray1,
    weights: RealArray1,
    #[pyo3(from_py_with=checked_extract)] augmentation: f64,
) -> PyResult<PyScalarizedProblem> {
    Ok(PyScalarizedProblem {
        inner: native::chebyshev_problem(ideal.as_array(), weights.as_array(), augmentation)
            .map_err(native_error)?,
    })
}

/// Divide deviations from the reference by positive weights and minimize
/// their maximum plus augmentation times their sum. Nonfinite parameters,
/// negative augmentation or inconsistent dimensions raise ValueError.
#[pyfunction(signature=(reference,weights,*,augmentation=1e-4))]
fn achievement_problem(
    reference: RealArray1,
    weights: RealArray1,
    #[pyo3(from_py_with=checked_extract)] augmentation: f64,
) -> PyResult<PyScalarizedProblem> {
    Ok(PyScalarizedProblem {
        inner: native::achievement_problem(reference.as_array(), weights.as_array(), augmentation)
            .map_err(native_error)?,
    })
}

fn evaluate_rows(
    problem: &mut PointProblem<'_, '_>,
    points: &Array2<f64>,
) -> designopt_core::Result<(Array1<f64>, Array2<f64>, Array2<f64>)> {
    if points.nrows() == 0
        || points.ncols() != problem.bounds.dimension()
        || points.iter().any(|v| !v.is_finite())
    {
        return Err(DesignOptError::InvalidInput(
            "points must contain finite transformed design rows with the expected width".into(),
        ));
    }
    let scores = problem.objective.evaluate_rows(points.view())?;
    let rows = problem
        .constraints
        .as_mut()
        .expect("public transformations add residuals")
        .evaluate_rows(points.view())?;
    let inequality = Array2::from_shape_fn((rows.len(), rows[0].inequality.len()), |(i, j)| {
        rows[i].inequality[j]
    });
    let equality = Array2::from_shape_fn((rows.len(), rows[0].equality.len()), |(i, j)| {
        rows[i].equality[j]
    });
    Ok((scores, inequality, equality))
}

/// Reusable transformation. Supply the original vector model to evaluate or solve it.
#[pyclass(name = "ScalarizedProblem", frozen, module = "designoptrs")]
pub(super) struct PyScalarizedProblem {
    pub(super) inner: ScalarizedProblem,
}

#[pymethods]
impl PyScalarizedProblem {
    /// Evaluate nonempty transformed design rows and return both residual matrices,
    /// scalar objective values, bounds and the transformed initial point.
    ///
    /// The original initial_point and bounds omit the free auxiliary coordinate.
    /// Include that coordinate last in points when the transformation uses one.
    /// With vectorized=True, callbacks receive matrices of original designs.
    /// Wrong shapes raise ValueError. Callback exceptions propagate.
    #[pyo3(signature=(objective,initial_point,bounds,points,*,constraints=None,inequality_tolerances=None,equality_tolerances=None,vectorized=false))]
    #[allow(
        clippy::too_many_arguments,
        reason = "Expose the vector model and the transformed points separately."
    )]
    fn evaluate<'py>(
        &self,
        py: Python<'py>,
        objective: &Bound<'py, PyAny>,
        initial_point: RealArray1,
        bounds: &Bound<'py, PyAny>,
        points: RealArray2,
        constraints: Option<&Bound<'py, PyAny>>,
        inequality_tolerances: Option<RealArray1>,
        equality_tolerances: Option<RealArray1>,
        vectorized: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (start, domain, (scores, inequality, equality)) = with_vector_problem(
            objective,
            initial_point,
            bounds,
            constraints,
            inequality_tolerances,
            equality_tolerances,
            None,
            vectorized,
            &Errors::default(),
            |model| {
                self.inner.with_problem(model, |local| {
                    Ok((
                        local.initial_design.row(0).to_owned(),
                        local.bounds.clone(),
                        evaluate_rows(local, &points.0)?,
                    ))
                })
            },
        )?;
        let out = PyDict::new(py);
        out.set_item("initial_point", start.into_pyarray(py))?;
        out.set_item("lower", domain.lower().clone().into_pyarray(py))?;
        out.set_item("upper", domain.upper().clone().into_pyarray(py))?;
        out.set_item("objective", scores.into_pyarray(py))?;
        out.set_item("inequality", inequality.into_pyarray(py))?;
        out.set_item("equality", equality.into_pyarray(py))?;
        Ok(out)
    }

    /// Solve from one original start. A free auxiliary coordinate starts at zero.
    ///
    /// Use the scalar solver names and options of solve. Vectorized callbacks take
    /// a matrix of original designs. The evaluation budget and SolveResult count
    /// transformed rows. Invalid inputs raise ValueError or TypeError.
    #[pyo3(signature=(objective,initial_point,bounds,*,solver="sqp",options=None,constraints=None,inequality_tolerances=None,equality_tolerances=None,evaluation_budget=None,vectorized=false))]
    #[allow(
        clippy::too_many_arguments,
        reason = "Expose the original model and scalar solver options separately."
    )]
    fn solve<'py>(
        &self,
        py: Python<'py>,
        objective: &Bound<'py, PyAny>,
        initial_point: RealArray1,
        bounds: &Bound<'py, PyAny>,
        solver: &str,
        options: Option<&Bound<'py, PyDict>>,
        constraints: Option<&Bound<'py, PyAny>>,
        inequality_tolerances: Option<RealArray1>,
        equality_tolerances: Option<RealArray1>,
        #[pyo3(from_py_with=checked_extract)] evaluation_budget: Option<usize>,
        vectorized: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let errors = Errors::default();
        let selected = super::workflow::point_solver(py, solver, options, &errors)?;
        let result = with_vector_problem(
            objective,
            initial_point,
            bounds,
            constraints,
            inequality_tolerances,
            equality_tolerances,
            evaluation_budget,
            vectorized,
            &errors,
            |model| {
                self.inner.with_problem(model, |local| {
                    solve(
                        local,
                        SolverSelection::Native(&selected),
                        &WorkflowOptions::default(),
                    )
                })
            },
        )?;
        super::workflow::solve_result_to_python(py, &result, &selected, None)
    }
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyScalarizedProblem>()?;
    module.add_function(wrap_pyfunction!(scalarized_pareto_front, module)?)?;
    module.add_function(wrap_pyfunction!(epsilon_constraint_problem, module)?)?;
    module.add_function(wrap_pyfunction!(chebyshev_problem, module)?)?;
    module.add_function(wrap_pyfunction!(achievement_problem, module)?)?;
    Ok(())
}
