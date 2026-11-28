//! Bind the native `solve` workflow and the three mapped quantity workflows of the point family.
//!
//! Behavior: `solve` selects one native scalar solver by its exact name, reads its options record, adds the
//! workflow policies (evaluation logs, best-feasible selection, refinement, feasible-start recovery, the
//! returned-design tolerance, and the constraint back-off), and returns the native `SolveResult` envelope.
//! The mapped workflows optimize quantities of a Python bottom-up mapping, or the deficit score of a Python
//! evaluator, with the same solver selection.
//!
//! Options record of a solver (one rule for every name): the record mirrors the payload of the native
//! `PointSolver` variant. `sqp`, `slp`, `augmented-lagrangian`, and `mma` take the options layout of
//! `optimize_constrained` (an optional `common` dictionary plus the method keys); `pattern-search` takes the
//! options of `pattern_search_with_constraints`; `nelder-mead` takes those of `nelder_mead`. The seeded and
//! policy-carrying variants take a record of the wrapper fields: `{options, feasibility, seed}` for
//! `differential-evolution`, `particle-swarm`, `genetic-algorithm`, and `covariance-matrix-adaptation`;
//! `{options, direct, feasibility, points, seed}` for `sampling`; `{options, seed}` for `bayesian`; and
//! `{options, evaluation}` for the six gradient-method names. Each inner `options` record is the record of
//! the matching standalone function.
//!
//! Theory: the native workflow keeps the result record and the feasibility verdict of each solver and copies
//! their shared fields into one envelope. The binding copies that envelope and keeps the native record in
//! `details`, so no evidence is lost and no verdict is recomputed in Python.

use super::constrained::PyConstraintResiduals;
use super::mapping::PyMappingResponse;
use super::{
    BooleanArray1, RealArray1, RealArray2, RealArrayDyn, callback_failure, counts_to_python,
    native_error,
};
use designopt_core::{
    BadScorePolicy, BottomUpMapping, DeficitScore, DesignOptError, GoodScorePolicy,
    MappingResponse, Result,
};
use designopt_point::constrained::NonlinearConstraints;
use designopt_point::merit::{EvaluationOptions, Scalarizer};
use designopt_point::workflow::{
    BayesianSolver, CombinedQuantityMapper, ConstraintLog, GradientSolver,
    MappedOptimizationResult, MappedOptions, MappedParetoResult, ObjectiveLog,
    ParetoQuantityOptions, ParetoSolver, PerformanceScoreOptions, PerformanceScorers, PointProblem,
    PointSolver, PopulationSolver, QuantityMapper, QuantityMappers, QuantityOptions,
    ResponseRecord, ResponseRetention, SamplingSolver, SolveResult, SolverDetails, SolverSelection,
    WorkflowOptions,
};
use designopt_point::{EvaluationBudget, LimitedMemoryBfgsOptions};
use ndarray::{Array1, Array2, ArrayView2, Axis};
use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PySequence};
use std::cell::RefCell;
use std::rc::Rc;

/// The first Python exception of a call, shared with the callables that outlive one borrow.
type ErrorSlot = Rc<RefCell<Option<PyErr>>>;

/// Check the keys of a wrapper options record and return the record.
///
/// Input: None (every field omitted) or a dictionary whose keys are in `allowed`. Error:
/// `ValueError("unknown <solver> solver option: <key>")` for another key.
fn wrapper<'py>(
    record: Option<&Bound<'py, PyDict>>,
    solver: &str,
    allowed: &[&str],
) -> PyResult<Option<Bound<'py, PyDict>>> {
    if let Some(record) = record {
        for key in record.keys() {
            let name: String = key.extract()?;
            if !allowed.contains(&name.as_str()) {
                return Err(PyValueError::new_err(format!(
                    "unknown {solver} solver option: {name}"
                )));
            }
        }
    }
    Ok(record.cloned())
}

/// Return one wrapper field, or None when it is omitted or None.
fn field<'py>(
    record: Option<&Bound<'py, PyDict>>,
    name: &str,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    Ok(match record {
        Some(record) => record.get_item(name)?.filter(|value| !value.is_none()),
        None => None,
    })
}

/// Return one dictionary-valued wrapper field, or None when it is omitted.
fn dictionary_field<'py>(
    record: Option<&Bound<'py, PyDict>>,
    name: &str,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    field(record, name)?
        .map(|value| value.cast_into::<PyDict>().map_err(PyErr::from))
        .transpose()
}

/// Return the nonnegative integer seed of a seeded variant, 0 when omitted.
fn seed_field(record: Option<&Bound<'_, PyDict>>) -> PyResult<u64> {
    Ok(field(record, "seed")?
        .map(|value| super::scalars::checked_extract::<u64>(&value))
        .transpose()?
        .unwrap_or(0))
}

/// Return the merit policy of a gradient variant: the `evaluation` field, or the default without terms.
fn evaluation_field(
    record: Option<&Bound<'_, PyDict>>,
    errors: &ErrorSlot,
) -> PyResult<EvaluationOptions> {
    Ok(field(record, "evaluation")?
        .map(|value| super::constrained::evaluation_options(&value, errors.clone()))
        .transpose()?
        .unwrap_or_default())
}

/// Read the native solver of one exact `solve` name with its options record.
///
/// Inputs: the solver name (`sqp`, `slp`, `augmented-lagrangian`, `mma`, `pattern-search`, `nelder-mead`,
/// `differential-evolution`, `particle-swarm`, `genetic-algorithm`, `covariance-matrix-adaptation`,
/// `sampling`, `bayesian`, `steepest-descent`, `conjugate-gradient`, `quasi-newton`, `modified-newton`,
/// `limited-memory-bfgs`, or `trust-region`), the optional options record (layout in the module
/// documentation), and the error slot of the call (merit transforms hold Python callables). Output: the
/// `PointSolver` variant. Errors: `ValueError("unknown solver: <name>")`, an unknown key, and a wrong kind.
/// The native workflow validates the values before any model call.
pub(super) fn point_solver(
    py: Python<'_>,
    name: &str,
    options: Option<&Bound<'_, PyDict>>,
    errors: &ErrorSlot,
) -> PyResult<PointSolver> {
    let population = ["options", "feasibility", "seed"];
    let gradient = ["options", "evaluation"];
    Ok(
        match designopt_core::choice!(
            name,
            [
                "sqp",
                "slp",
                "augmented-lagrangian",
                "mma",
                "pattern-search",
                "nelder-mead",
                "differential-evolution",
                "particle-swarm",
                "genetic-algorithm",
                "covariance-matrix-adaptation",
                "sampling",
                "bayesian",
                "steepest-descent",
                "conjugate-gradient",
                "quasi-newton",
                "modified-newton",
                "limited-memory-bfgs",
                "trust-region"
            ]
        ) {
            Some("sqp") => PointSolver::Sqp(super::constrained::sequential_options(options)?),
            Some("slp") => PointSolver::Slp(super::constrained::sequential_options(options)?),
            Some("augmented-lagrangian") => {
                PointSolver::AugmentedLagrangian(super::constrained::augmented_options(options)?)
            }
            Some("mma") => {
                PointSolver::MovingAsymptotes(super::constrained::moving_options(options)?)
            }
            Some("pattern-search") => PointSolver::PatternSearch(
                super::pattern_constraints::options_from_python(options)?,
            ),
            Some("nelder-mead") => {
                PointSolver::NelderMead(super::local_methods::simplex_options(options)?)
            }
            Some("differential-evolution" | "particle-swarm" | "genetic-algorithm") => {
                let record = wrapper(options, name, &population)?;
                let (differential, swarm, genetic) = super::population::scalar_options(
                    name,
                    dictionary_field(record.as_ref(), "options")?.as_ref(),
                )?;
                let feasibility = super::population_domain::feasibility_options(
                    dictionary_field(record.as_ref(), "feasibility")?.as_ref(),
                    errors,
                )?;
                let seed = seed_field(record.as_ref())?;
                match designopt_core::choice!(name, ["differential-evolution", "particle-swarm"]) {
                    Some("differential-evolution") => {
                        PointSolver::DifferentialEvolution(PopulationSolver {
                            options: differential,
                            feasibility,
                            seed,
                        })
                    }
                    Some("particle-swarm") => PointSolver::ParticleSwarm(PopulationSolver {
                        options: swarm,
                        feasibility,
                        seed,
                    }),
                    _ => PointSolver::GeneticAlgorithm(PopulationSolver {
                        options: genetic,
                        feasibility,
                        seed,
                    }),
                }
            }
            Some("covariance-matrix-adaptation") => {
                let record = wrapper(options, name, &population)?;
                PointSolver::CovarianceMatrixAdaptation(PopulationSolver {
                    options: super::population_extra::covariance_options(
                        py,
                        dictionary_field(record.as_ref(), "options")?.as_ref(),
                    )?,
                    feasibility: super::population_domain::feasibility_options(
                        dictionary_field(record.as_ref(), "feasibility")?.as_ref(),
                        errors,
                    )?,
                    seed: seed_field(record.as_ref())?,
                })
            }
            Some("sampling") => {
                let record = wrapper(
                    options,
                    name,
                    &["options", "direct", "feasibility", "points", "seed"],
                )?;
                PointSolver::Sampling(SamplingSolver {
                    options: super::population_extra::brute_options(
                        py,
                        dictionary_field(record.as_ref(), "options")?.as_ref(),
                    )?,
                    direct: super::population_domain::direct_options(
                        dictionary_field(record.as_ref(), "direct")?.as_ref(),
                    )?,
                    feasibility: super::population_domain::feasibility_options(
                        dictionary_field(record.as_ref(), "feasibility")?.as_ref(),
                        errors,
                    )?,
                    points: field(record.as_ref(), "points")?
                        .map(|value| Ok::<_, PyErr>(value.extract::<RealArray2>()?.0))
                        .transpose()?,
                    seed: seed_field(record.as_ref())?,
                })
            }
            Some("bayesian") => {
                let record = wrapper(options, name, &["options", "seed"])?;
                PointSolver::Bayesian(BayesianSolver {
                    options: super::bayesian::bayesian_options(
                        dictionary_field(record.as_ref(), "options")?.as_ref(),
                    )?,
                    seed: seed_field(record.as_ref())?,
                })
            }
            Some(
                "steepest-descent" | "conjugate-gradient" | "quasi-newton" | "modified-newton",
            ) => {
                let record = wrapper(options, name, &gradient)?;
                let solver = GradientSolver {
                    options: super::gradient::local_options(
                        dictionary_field(record.as_ref(), "options")?.as_ref(),
                    )?,
                    evaluation: evaluation_field(record.as_ref(), errors)?,
                };
                match designopt_core::choice!(
                    name,
                    ["steepest-descent", "conjugate-gradient", "quasi-newton"]
                ) {
                    Some("steepest-descent") => PointSolver::SteepestDescent(solver),
                    Some("conjugate-gradient") => PointSolver::ConjugateGradient(solver),
                    Some("quasi-newton") => PointSolver::QuasiNewton(solver),
                    _ => PointSolver::ModifiedNewton(solver),
                }
            }
            Some("limited-memory-bfgs") => {
                let record = wrapper(options, name, &gradient)?;
                PointSolver::LimitedMemoryBfgs(GradientSolver {
                    options: super::point::options_from_python(
                        dictionary_field(record.as_ref(), "options")?.as_ref(),
                        LimitedMemoryBfgsOptions::default(),
                    )?,
                    evaluation: evaluation_field(record.as_ref(), errors)?,
                })
            }
            Some("trust-region") => {
                let record = wrapper(options, name, &gradient)?;
                PointSolver::TrustRegion(GradientSolver {
                    options: super::local_methods::trust_options(
                        dictionary_field(record.as_ref(), "options")?.as_ref(),
                    )?,
                    evaluation: evaluation_field(record.as_ref(), errors)?,
                })
            }
            _ => return Err(PyValueError::new_err(format!("unknown solver: {name}"))),
        },
    )
}

/// Return the seed of a seeded native variant, or 0 for a solver without a random stream.
fn solver_seed(solver: &PointSolver) -> u64 {
    match solver {
        PointSolver::DifferentialEvolution(solver) => solver.seed,
        PointSolver::ParticleSwarm(solver) => solver.seed,
        PointSolver::GeneticAlgorithm(solver) => solver.seed,
        PointSolver::CovarianceMatrixAdaptation(solver) => solver.seed,
        PointSolver::Sampling(solver) => solver.seed,
        PointSolver::Bayesian(solver) => solver.seed,
        _ => 0,
    }
}

/// Read start rows: one design vector (one row) or a matrix with one design per row.
fn design_rows(value: RealArrayDyn) -> PyResult<Array2<f64>> {
    match value.0.ndim() {
        1 => Ok(Array1::from_iter(value.0.iter().copied()).insert_axis(Axis(0))),
        2 => value
            .0
            .into_dimensionality()
            .map_err(|error| PyValueError::new_err(error.to_string())),
        _ => Err(PyValueError::new_err(
            "initial_design must be one design vector or a matrix with one design per row",
        )),
    }
}

/// Copy the objective calls of a solve log: one design matrix and one value vector per retained call.
fn objective_log_to_python<'py>(
    py: Python<'py>,
    log: &ObjectiveLog,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    let inputs = PyList::empty(py);
    for rows in &log.inputs {
        inputs.append(rows.to_owned().into_pyarray(py))?;
    }
    let values = PyList::empty(py);
    for row_values in &log.values {
        values.append(row_values.to_owned().into_pyarray(py))?;
    }
    item.set_item("inputs", inputs)?;
    item.set_item("values", values)?;
    item.set_item("number_of_calls", log.number_of_calls)?;
    item.set_item("number_of_evaluations", log.number_of_evaluations)?;
    item.set_item("truncated", log.truncated)?;
    Ok(item)
}

/// Copy the constraint calls of a solve log: one design matrix and one residual list per retained call.
fn constraint_log_to_python<'py>(
    py: Python<'py>,
    log: &ConstraintLog,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    let inputs = PyList::empty(py);
    for rows in &log.inputs {
        inputs.append(rows.to_owned().into_pyarray(py))?;
    }
    let values = PyList::empty(py);
    for records in &log.values {
        let call = PyList::empty(py);
        for record in records {
            call.append(PyConstraintResiduals {
                inner: record.clone(),
            })?;
        }
        values.append(call)?;
    }
    item.set_item("inputs", inputs)?;
    item.set_item("values", values)?;
    item.set_item("number_of_calls", log.number_of_calls)?;
    item.set_item("number_of_evaluations", log.number_of_evaluations)?;
    item.set_item("truncated", log.truncated)?;
    Ok(item)
}

/// Copy the native record of a solve phase as `{kind, result}`.
///
/// `kind` is `constrained`, `pattern-search`, `unconstrained-pattern-search`, `nelder-mead`, `population`,
/// `bayesian`, `gradient`, `limited-memory-bfgs`, `trust-region`, `sequential` (a two-phase solve; its phases
/// are `search_result` and `refinement_result`), or `custom`. `result` is the record of the matching
/// standalone function, or None for `sequential` and `custom`. `solver` names a population record and gives its seed.
fn details_to_python<'py>(
    py: Python<'py>,
    details: &SolverDetails,
    solver: &PointSolver,
) -> PyResult<Bound<'py, PyDict>> {
    let (kind, record) = match details {
        SolverDetails::Constrained(record) => (
            "constrained",
            Some(super::constrained::result_to_python(py, record)?),
        ),
        SolverDetails::PatternSearch(record) => (
            "pattern-search",
            Some(super::pattern_constraints::result_to_python(py, record)?),
        ),
        SolverDetails::UnconstrainedPatternSearch(record) => (
            "unconstrained-pattern-search",
            Some(super::pattern::result_to_python(py, record)?),
        ),
        SolverDetails::NelderMead(record) => (
            "nelder-mead",
            Some(super::local_methods::simplex_result(py, record)?),
        ),
        SolverDetails::Population(record) => (
            "population",
            Some(super::population_domain::result_to_python(
                py,
                record,
                solver.as_str(),
                solver_seed(solver),
            )?),
        ),
        SolverDetails::Bayesian(record) => (
            "bayesian",
            Some(super::bayesian::result_to_python(
                py,
                record,
                &super::bayesian::ModelRegistry::default(),
            )?),
        ),
        SolverDetails::Gradient(record) => (
            "gradient",
            Some(super::gradient::result_to_python(py, (**record).clone())?),
        ),
        SolverDetails::LimitedMemoryBfgs(record) => (
            "limited-memory-bfgs",
            Some(super::point::result_to_python(py, record)?),
        ),
        SolverDetails::TrustRegion(record) => (
            "trust-region",
            Some(super::local_methods::trust_result(py, record)?),
        ),
        SolverDetails::Sequential => ("sequential", None),
        SolverDetails::Custom => ("custom", None),
    };
    let item = PyDict::new(py);
    item.set_item("kind", kind)?;
    item.set_item("result", record)?;
    Ok(item)
}

/// Copy one `SolveResult` envelope with its logs, phase results, recovery record, and native details.
///
/// Inputs: the native envelope, the solver of its phase (or of the search phase of a two-phase solve),
/// and the refinement solver of a two-phase solve. Output: the `SolveResult` dictionary.
fn solve_result_to_python<'py>(
    py: Python<'py>,
    result: &SolveResult,
    solver: &PointSolver,
    refinement: Option<&PointSolver>,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("point", result.point.to_owned().into_pyarray(py))?;
    item.set_item("objective_value", result.objective_value)?;
    item.set_item("status", result.status.as_str())?;
    item.set_item("solver_status", result.solver_status.as_str())?;
    item.set_item("success", result.success)?;
    item.set_item("feasible", result.feasible)?;
    item.set_item("constraint_violation", result.constraint_violation)?;
    item.set_item("message", &result.message)?;
    item.set_item("n_iterations", result.n_iterations)?;
    item.set_item("counts", counts_to_python(py, &result.counts)?)?;
    item.set_item(
        "initial_point",
        result.initial_point.to_owned().into_pyarray(py),
    )?;
    item.set_item("initial_objective_value", result.initial_objective_value)?;
    item.set_item(
        "final_constraints",
        result
            .final_constraints
            .as_ref()
            .map(|inner| PyConstraintResiduals {
                inner: inner.clone(),
            }),
    )?;
    item.set_item("objective_threshold", result.objective_threshold)?;
    item.set_item("elapsed_seconds", result.elapsed_seconds)?;
    item.set_item(
        "objective_log",
        result
            .objective_log
            .as_ref()
            .map(|log| objective_log_to_python(py, log))
            .transpose()?,
    )?;
    item.set_item(
        "constraint_log",
        result
            .constraint_log
            .as_ref()
            .map(|log| constraint_log_to_python(py, log))
            .transpose()?,
    )?;
    item.set_item(
        "search_result",
        result
            .search_result
            .as_ref()
            .map(|phase| solve_result_to_python(py, phase, solver, None))
            .transpose()?,
    )?;
    item.set_item(
        "refinement_result",
        result
            .refinement_result
            .as_ref()
            .map(|phase| solve_result_to_python(py, phase, refinement.unwrap_or(solver), None))
            .transpose()?,
    )?;
    item.set_item(
        "returned_phase",
        result.returned_phase.map(|phase| phase.as_str()),
    )?;
    item.set_item(
        "feasibility_result",
        result
            .feasibility_result
            .as_ref()
            .map(|record| {
                super::constrained::feasible_start_result_to_python(py, (**record).clone())
            })
            .transpose()?,
    )?;
    item.set_item("details", details_to_python(py, &result.details, solver)?)?;
    Ok(item)
}

/// Minimize a Python objective on bounds with one native solver and the workflow policies.
///
/// Behavior: `solve` checks the problem and every phase's options before any callback, runs the solver
/// named by `solver` (default "sqp", the native analog of SciPy SLSQP), applies the policies, and returns
/// one `SolveResult`. `initial_design` is one design vector or one design per row; the local solvers and
/// "covariance-matrix-adaptation" need exactly one row. `bounds` is PointBounds or DesignBox. `constraints`
/// returns ConstraintResiduals (a sequence of them per row with `vectorized=True`) with the tolerances and
/// `nonfinite_policy` of `optimize_constrained`. `integer_variables` (zero-based) are only for DE, PSO, GA,
/// and sampling. `evaluation_budget` caps the objective plus constraint rows of the whole solve.
///
/// Workflow keywords (DesignOptPy defaults): `log_evaluations` keeps every objective and constraint call in
/// `objective_log` and `constraint_log`, up to `log_history_limit` calls each. `return_best_feasible` returns
/// the best feasible design among the start, the retained history, and the final design ("best_feasible_selected");
/// `reuse_history_residuals` reuses retained residuals (a deterministic model). `refinement` names a second
/// solver that starts from the returned design, with `refinement_options`. `feasible_start` (a
/// FeasibleStartOptions record; `{}` uses the defaults) recovers a feasible start before each constrained
/// phase and keeps the record in `feasibility_result`. `return_constraint_tolerance` judges every
/// returned-design decision with one finite nonnegative tolerance (at most the smallest source tolerance).
/// `constraint_backoff` tightens the inequalities and bounds of the solver phase by a finite nonnegative
/// margin, with `backoff_tolerance` (default: the smallest back-off / 10).
///
/// Result: `success` is true only for a converged or threshold stop at a verified feasible design;
/// `constraint_violation` is None exactly when `feasible` is None; `details` is `{kind, result}` with the
/// native record. Errors: ValueError for an unknown solver ("unknown solver: <name>"), an unknown options
/// key, `refinement_options` without `refinement`, and every native input error. The first Python exception
/// propagates unchanged. A completed call does not certify a global optimum.
#[pyfunction(signature = (objective, initial_design, bounds, *, solver="sqp", options=None, constraints=None, nonfinite_policy="error", inequality_tolerances=None, equality_tolerances=None, integer_variables=None, evaluation_budget=None, vectorized=false, log_evaluations=false, log_history_limit=None, return_best_feasible=false, reuse_history_residuals=true, refinement=None, refinement_options=None, feasible_start=None, return_constraint_tolerance=None, constraint_backoff=0.0, backoff_tolerance=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Python exposes the problem, the solver selection, and every workflow policy as keywords."
)]
fn solve<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    initial_design: RealArrayDyn,
    bounds: &Bound<'py, PyAny>,
    solver: &str,
    options: Option<&Bound<'py, PyDict>>,
    constraints: Option<Bound<'py, PyAny>>,
    nonfinite_policy: &str,
    inequality_tolerances: Option<RealArray1>,
    equality_tolerances: Option<RealArray1>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] integer_variables: Option<Vec<usize>>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] evaluation_budget: Option<usize>,
    vectorized: bool,
    log_evaluations: bool,
    #[pyo3(from_py_with = super::scalars::checked_extract)] log_history_limit: Option<usize>,
    return_best_feasible: bool,
    reuse_history_residuals: bool,
    refinement: Option<&str>,
    refinement_options: Option<&Bound<'py, PyDict>>,
    feasible_start: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] return_constraint_tolerance: Option<
        f64,
    >,
    #[pyo3(from_py_with = super::scalars::checked_extract)] constraint_backoff: f64,
    #[pyo3(from_py_with = super::scalars::checked_extract)] backoff_tolerance: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let bounds = super::extract_point_bounds(bounds)?;
    let errors: ErrorSlot = Rc::new(RefCell::new(None));
    let selected = point_solver(py, solver, options, &errors)?;
    if refinement.is_none() && refinement_options.is_some() {
        return Err(PyValueError::new_err(
            "refinement_options needs a refinement solver",
        ));
    }
    let workflow = WorkflowOptions {
        log_evaluations,
        log_history_limit,
        return_best_feasible,
        reuse_history_residuals,
        refinement: refinement
            .map(|name| point_solver(py, name, refinement_options, &errors))
            .transpose()?,
        feasible_start: feasible_start
            .map(|record| super::constrained::feasible_start_options(py, Some(record)))
            .transpose()?,
        return_constraint_tolerance,
        constraint_backoff,
        backoff_tolerance,
    };
    if constraints.is_none() && (inequality_tolerances.is_some() || equality_tolerances.is_some()) {
        return Err(PyValueError::new_err(
            "nonlinear tolerances require a constraints callback",
        ));
    }
    let initial = design_rows(initial_design)?;
    let mut scalar = super::point::PythonObjective {
        py,
        callable: &objective,
        errors: &errors,
        vectorized,
    };
    let mut residuals = constraints
        .as_ref()
        .map(|callable| super::point::PythonConstraints {
            py,
            callable,
            errors: &errors,
            vectorized,
        });
    let mut nonlinear = residuals
        .as_mut()
        .map(|residuals| {
            super::constrained::apply_nonfinite_policy(
                NonlinearConstraints::with_optional_tolerances(
                    residuals,
                    inequality_tolerances.map(|array| array.0),
                    equality_tolerances.map(|array| array.0),
                )
                .map_err(native_error)?,
                nonfinite_policy,
            )
        })
        .transpose()?;
    let mut problem = PointProblem {
        objective: &mut scalar,
        constraints: nonlinear.as_mut(),
        bounds,
        initial_design: initial,
        integer_variables: integer_variables.unwrap_or_default(),
        evaluation_budget: EvaluationBudget {
            total: evaluation_budget,
        },
    };
    let result = designopt_point::workflow::solve(
        &mut problem,
        SolverSelection::Native(&selected),
        &workflow,
    );
    drop(problem);
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    let result = result.map_err(native_error)?;
    solve_result_to_python(py, &result, &selected, workflow.refinement.as_ref())
}

/// Read a mapper reply: a matrix, a vector (one column), a scalar for one row, or None for an absent group.
///
/// Inputs: the Python reply, the number of usable rows of the call, and whether None (an absent constraint
/// group) is allowed. Output: one row per usable row; the native workflow checks the row count and values.
fn mapper_rows(value: &Bound<'_, PyAny>, rows: usize, absent: bool) -> PyResult<Array2<f64>> {
    if value.is_none() && absent {
        return Ok(Array2::zeros((rows, 0)));
    }
    let array = value.extract::<RealArrayDyn>()?.0;
    match array.ndim() {
        0 if rows == 1 => Ok(Array2::from_elem(
            (1, 1),
            array.iter().copied().next().unwrap_or(f64::NAN),
        )),
        1 => Ok(Array1::from_iter(array.iter().copied()).insert_axis(Axis(1))),
        2 => array
            .into_dimensionality()
            .map_err(|error| PyValueError::new_err(error.to_string())),
        _ => Err(PyValueError::new_err(
            "a mapper must return a real matrix with one row per design",
        )),
    }
}

/// Python bottom-up mapping: full design rows -> `MappingResponse`.
struct PythonMapping<'a, 'py> {
    py: Python<'py>,
    callable: &'a Bound<'py, PyAny>,
    errors: &'a RefCell<Option<PyErr>>,
}

impl BottomUpMapping for PythonMapping<'_, '_> {
    /// Send copied design rows in one call and copy the returned response.
    fn map(&mut self, samples: ArrayView2<'_, f64>) -> Result<MappingResponse> {
        if self.errors.borrow().is_some() {
            return Err(DesignOptError::Evaluation(
                "Python callback already failed".into(),
            ));
        }
        match self
            .callable
            .call1((samples.to_owned().into_pyarray(self.py),))
            .and_then(|value| {
                Ok(value
                    .extract::<PyRef<'_, PyMappingResponse>>()?
                    .inner
                    .clone())
            }) {
            Ok(response) => Ok(response),
            Err(error) => callback_failure(self.errors, error),
        }
    }
}

/// Read the shared options of the mapped workflows.
fn mapped_options(
    fixed_variables: Option<BooleanArray1>,
    response_retention: &str,
    maximum_response_records: Option<usize>,
    evaluation_budget: Option<usize>,
    noisy_repeat_evaluations: bool,
    response_cache_size: usize,
) -> PyResult<MappedOptions> {
    let retention = ResponseRetention::from_name(response_retention).ok_or_else(|| {
        PyValueError::new_err(format!(
            "response_retention must be none, metrics, or all, not {response_retention}"
        ))
    })?;
    Ok(MappedOptions {
        fixed_variables: fixed_variables.map(|flags| flags.0.to_vec()),
        response_retention: retention,
        maximum_response_records,
        evaluation_budget: EvaluationBudget {
            total: evaluation_budget,
        },
        noisy_repeat_evaluations,
        response_cache_size,
    })
}

/// Read the merit record of `optimize_quantities_of_interest`, with the optional `scalarizer` callable.
///
/// Input: None or an `EvaluationOptions` dictionary. `scalarizer(objective_rows) -> one value per row`
/// reduces two or more objective columns (default: the finite row sum); one column passes unchanged. The
/// other keys follow `constrained::evaluation_options`. Output: the native merit policy.
fn quantity_evaluation(
    value: Option<&Bound<'_, PyDict>>,
    errors: &ErrorSlot,
) -> PyResult<EvaluationOptions> {
    let Some(value) = value else {
        return Ok(EvaluationOptions::default());
    };
    let rest = value.copy()?;
    let scalarizer = rest.get_item("scalarizer")?.filter(|item| !item.is_none());
    if rest.contains("scalarizer")? {
        rest.del_item("scalarizer")?;
    }
    let mut options = super::constrained::evaluation_options(rest.as_any(), errors.clone())?;
    if let Some(callable) = scalarizer {
        if !callable.is_callable() {
            return Err(PyValueError::new_err("scalarizer must be callable"));
        }
        let callable = callable.unbind();
        let errors = errors.clone();
        options.scalarizer = Some(Scalarizer::new(move |values: ArrayView2<'_, f64>| {
            Python::attach(|py| {
                match callable
                    .bind(py)
                    .call1((values.to_owned().into_pyarray(py),))
                    .and_then(|reply| reply.extract::<RealArray1>())
                {
                    Ok(reply) => Ok(reply.0),
                    Err(error) => callback_failure(&errors, error),
                }
            })
        }));
    }
    Ok(options)
}

/// Copy one mapping record: the full designs and their performance and physical-feasibility measures.
fn response_to_python<'py>(
    py: Python<'py>,
    record: &ResponseRecord,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("designs", record.designs.to_owned().into_pyarray(py))?;
    item.set_item(
        "performance",
        record.performance.to_owned().into_pyarray(py),
    )?;
    item.set_item(
        "physical_feasibility",
        record.physical_feasibility.to_owned().into_pyarray(py),
    )?;
    Ok(item)
}

/// Copy the retained mapping records in call order.
fn responses_to_python<'py>(
    py: Python<'py>,
    records: &[ResponseRecord],
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for record in records {
        list.append(response_to_python(py, record)?)?;
    }
    Ok(list)
}

/// Copy a mapped scalar result: the full design, the objective, the solve envelope, and the records.
fn mapped_result_to_python<'py>(
    py: Python<'py>,
    result: &MappedOptimizationResult,
    solver: &PointSolver,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("design", result.design.to_owned().into_pyarray(py))?;
    item.set_item("objective", result.objective)?;
    item.set_item(
        "optimization",
        solve_result_to_python(py, &result.optimization, solver, None)?,
    )?;
    item.set_item("evaluations", responses_to_python(py, &result.evaluations)?)?;
    item.set_item("number_of_evaluations", result.number_of_evaluations)?;
    item.set_item("response_retention", result.response_retention.as_str())?;
    item.set_item("responses_truncated", result.responses_truncated)?;
    item.set_item(
        "final_evaluation",
        result
            .final_evaluation
            .as_ref()
            .map(|record| response_to_python(py, record))
            .transpose()?,
    )?;
    Ok(item)
}

/// Copy a mapped Pareto result: the reconstructed archive, its verdicts, and the native Pareto record.
fn mapped_pareto_to_python<'py>(
    py: Python<'py>,
    result: &MappedParetoResult,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("designs", result.designs.to_owned().into_pyarray(py))?;
    item.set_item("objectives", result.objectives.to_owned().into_pyarray(py))?;
    item.set_item("rejected", result.rejected.to_owned().into_pyarray(py))?;
    item.set_item(
        "final_feasible",
        result.final_feasible.to_owned().into_pyarray(py),
    )?;
    item.set_item("status", result.status.as_str())?;
    item.set_item("success", result.success)?;
    item.set_item("feasible", result.feasible)?;
    item.set_item("final_hypervolume", result.final_hypervolume)?;
    item.set_item("message", &result.message)?;
    item.set_item(
        "optimization",
        super::population_domain::pareto_result_to_python(py, &result.optimization, seed)?,
    )?;
    item.set_item("evaluations", responses_to_python(py, &result.evaluations)?)?;
    item.set_item(
        "final_evaluation",
        result
            .final_evaluation
            .as_ref()
            .map(|record| response_to_python(py, record))
            .transpose()?,
    )?;
    item.set_item("number_of_evaluations", result.number_of_evaluations)?;
    item.set_item("response_retention", result.response_retention.as_str())?;
    item.set_item("responses_truncated", result.responses_truncated)?;
    Ok(item)
}

/// The Python mappers of one mapped quantity call.
struct PythonMappers<'a, 'py> {
    py: Python<'py>,
    errors: &'a RefCell<Option<PyErr>>,
    objective: &'a Bound<'py, PyAny>,
    inequality: Option<&'a Bound<'py, PyAny>>,
    equality: Option<&'a Bound<'py, PyAny>>,
    combined: Option<&'a Bound<'py, PyAny>>,
}

impl PythonMappers<'_, '_> {
    /// Call one mapper with copied `[performance, physical]` measures and read its rows.
    fn rows(
        &self,
        callable: &Bound<'_, PyAny>,
        performance: ArrayView2<'_, f64>,
        physical: ArrayView2<'_, f64>,
        absent: bool,
    ) -> Result<Array2<f64>> {
        if self.errors.borrow().is_some() {
            return Err(DesignOptError::Evaluation(
                "Python callback already failed".into(),
            ));
        }
        let rows = performance.nrows();
        match callable
            .call1((
                performance.to_owned().into_pyarray(self.py),
                physical.to_owned().into_pyarray(self.py),
            ))
            .and_then(|value| mapper_rows(&value, rows, absent))
        {
            Ok(values) => Ok(values),
            Err(error) => callback_failure(self.errors, error),
        }
    }

    /// Call the combined mapper and read `(inequality, equality)`; None or zero columns is an absent group.
    fn groups(
        &self,
        performance: ArrayView2<'_, f64>,
        physical: ArrayView2<'_, f64>,
    ) -> Result<(Array2<f64>, Array2<f64>)> {
        if self.errors.borrow().is_some() {
            return Err(DesignOptError::Evaluation(
                "Python callback already failed".into(),
            ));
        }
        let rows = performance.nrows();
        let reply = self
            .combined
            .expect("combined mapper supplied")
            .call1((
                performance.to_owned().into_pyarray(self.py),
                physical.to_owned().into_pyarray(self.py),
            ))
            .and_then(|value| {
                let groups = value.cast_into::<PySequence>()?;
                if groups.len()? != 2 {
                    return Err(PyValueError::new_err(
                        "a combined mapper must return (inequality, equality)",
                    ));
                }
                Ok((
                    mapper_rows(&groups.get_item(0)?, rows, true)?,
                    mapper_rows(&groups.get_item(1)?, rows, true)?,
                ))
            });
        match reply {
            Ok(groups) => Ok(groups),
            Err(error) => callback_failure(self.errors, error),
        }
    }
}

/// Run one mapped quantity workflow (scalar or Pareto) after its inputs are read.
///
/// Inputs: the Python mapping and mappers, the start rows, the bounds, and a closure that runs the native
/// workflow with the native mappers. Output: the closure's result after the first Python exception check.
fn with_mappers<'py, T>(
    py: Python<'py>,
    mapping: &Bound<'py, PyAny>,
    callables: &PythonMappers<'_, 'py>,
    run: impl FnOnce(&mut dyn BottomUpMapping, &mut QuantityMappers<'_>) -> Result<T>,
) -> PyResult<T> {
    let mut native_mapping = PythonMapping {
        py,
        callable: mapping,
        errors: callables.errors,
    };
    let mut objective = |performance: ArrayView2<'_, f64>, physical: ArrayView2<'_, f64>| {
        callables.rows(callables.objective, performance, physical, false)
    };
    let mut inequality = |performance: ArrayView2<'_, f64>, physical: ArrayView2<'_, f64>| {
        callables.rows(
            callables.inequality.expect("inequality mapper supplied"),
            performance,
            physical,
            true,
        )
    };
    let mut equality = |performance: ArrayView2<'_, f64>, physical: ArrayView2<'_, f64>| {
        callables.rows(
            callables.equality.expect("equality mapper supplied"),
            performance,
            physical,
            true,
        )
    };
    let mut combined = |performance: ArrayView2<'_, f64>, physical: ArrayView2<'_, f64>| {
        callables.groups(performance, physical)
    };
    let mut mappers = QuantityMappers {
        objective: &mut objective,
        inequality: callables
            .inequality
            .map(|_| &mut inequality as &mut QuantityMapper<'_>),
        equality: callables
            .equality
            .map(|_| &mut equality as &mut QuantityMapper<'_>),
        combined: callables
            .combined
            .map(|_| &mut combined as &mut CombinedQuantityMapper<'_>),
    };
    let result = run(&mut native_mapping, &mut mappers);
    if let Some(error) = callables.errors.borrow_mut().take() {
        return Err(error);
    }
    result.map_err(native_error)
}

/// Minimize mapped quantities of a Python bottom-up mapping over the free design coordinates.
///
/// Behavior: `mapping(designs) -> MappingResponse` maps full design rows. The mappers receive the copied
/// `[performance, physical]` measure matrices of the usable rows and return one row per row: `objective`
/// (one finite column or more), `inequality` (feasible when `<= 0`), `equality` (feasible when 0), or
/// `combined -> (inequality, equality)` in one call. A vector is one column, a scalar serves a one-row call,
/// and None (or zero columns) is an absent constraint group. `combined` together with a separate constraint
/// mapper raises ValueError. Rows that the model rejects (infinite measures) get the placeholders 1.0
/// (objective) and +1 (rejection column).
///
/// `initial_design` is one full design or zero rows; `lower` and `upper` cover every variable or only the
/// free ones; `fixed_variables` holds one Boolean per variable (True keeps the initial value).
/// `response_retention` is "none", "metrics" (default: first and latest), or "all", capped by
/// `maximum_response_records`. `evaluation_budget` caps the solver callback rows.
/// `noisy_repeat_evaluations=False` reuses responses through a cache of `response_cache_size` requests and
/// qualifies the returned design from it; True qualifies it with one fresh observation, judged with
/// `constraint_tolerance` (None: the tolerance of the solver verdict). `evaluation` is the merit record of
/// the solver objective; its `scalarizer(objective_rows) -> values` reduces several objective columns
/// (default: the row sum). Solver selection as in `solve`.
///
/// Result: `{design, objective, optimization, evaluations, number_of_evaluations, response_retention,
/// responses_truncated, final_evaluation}`; a rejected returned design gives "rejected_design". A Bayesian
/// result is qualified by its selected observation. Success does not certify a global optimum.
#[pyfunction(signature = (mapping, initial_design, lower, upper, objective, *, inequality=None, equality=None, combined=None, fixed_variables=None, solver="sqp", options=None, response_retention="metrics", maximum_response_records=None, evaluation_budget=None, noisy_repeat_evaluations=false, constraint_tolerance=None, response_cache_size=1, evaluation=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Python exposes the mapping, the mappers, the solver selection, and the workflow controls."
)]
fn optimize_quantities_of_interest<'py>(
    py: Python<'py>,
    mapping: Bound<'py, PyAny>,
    initial_design: RealArrayDyn,
    lower: RealArray1,
    upper: RealArray1,
    objective: Bound<'py, PyAny>,
    inequality: Option<Bound<'py, PyAny>>,
    equality: Option<Bound<'py, PyAny>>,
    combined: Option<Bound<'py, PyAny>>,
    fixed_variables: Option<BooleanArray1>,
    solver: &str,
    options: Option<&Bound<'py, PyDict>>,
    response_retention: &str,
    #[pyo3(from_py_with = super::scalars::checked_extract)] maximum_response_records: Option<usize>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] evaluation_budget: Option<usize>,
    noisy_repeat_evaluations: bool,
    #[pyo3(from_py_with = super::scalars::checked_extract)] constraint_tolerance: Option<f64>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] response_cache_size: usize,
    evaluation: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let errors: ErrorSlot = Rc::new(RefCell::new(None));
    let selected = point_solver(py, solver, options, &errors)?;
    let settings = QuantityOptions {
        mapped: mapped_options(
            fixed_variables,
            response_retention,
            maximum_response_records,
            evaluation_budget,
            noisy_repeat_evaluations,
            response_cache_size,
        )?,
        constraint_tolerance,
        evaluation: quantity_evaluation(evaluation, &errors)?,
    };
    let initial = design_rows(initial_design)?;
    let callables = PythonMappers {
        py,
        errors: &errors,
        objective: &objective,
        inequality: inequality.as_ref(),
        equality: equality.as_ref(),
        combined: combined.as_ref(),
    };
    let result = with_mappers(py, &mapping, &callables, |native_mapping, mappers| {
        designopt_point::workflow::optimize_quantities_of_interest(
            native_mapping,
            initial.view(),
            lower.as_array(),
            upper.as_array(),
            mappers,
            SolverSelection::Native(&selected),
            &settings,
        )
    })?;
    mapped_result_to_python(py, &result, &selected)
}

/// Run pareto-search on two or more mapped objective columns of a Python bottom-up mapping.
///
/// Behavior: the mapping, the mappers, and the shared keywords follow `optimize_quantities_of_interest`;
/// the bounds must be finite. `options` is `{options, feasibility, seed}`: the `pareto_search_domain`
/// options, its feasibility record (without merit terms), and the seed (default 0).
///
/// Result: `{designs, objectives, rejected, final_feasible, status, success, feasible, final_hypervolume,
/// message, optimization, evaluations, final_evaluation, number_of_evaluations, response_retention,
/// responses_truncated}`, where `optimization` is the native Pareto record. Success does not certify a
/// complete Pareto front.
#[pyfunction(signature = (mapping, initial_design, lower, upper, objective, *, inequality=None, equality=None, combined=None, fixed_variables=None, options=None, response_retention="metrics", maximum_response_records=None, evaluation_budget=None, noisy_repeat_evaluations=false, constraint_tolerance=None, response_cache_size=1))]
#[allow(
    clippy::too_many_arguments,
    reason = "Python exposes the mapping, the mappers, and the workflow controls as keywords."
)]
fn optimize_quantities_of_interest_pareto<'py>(
    py: Python<'py>,
    mapping: Bound<'py, PyAny>,
    initial_design: RealArrayDyn,
    lower: RealArray1,
    upper: RealArray1,
    objective: Bound<'py, PyAny>,
    inequality: Option<Bound<'py, PyAny>>,
    equality: Option<Bound<'py, PyAny>>,
    combined: Option<Bound<'py, PyAny>>,
    fixed_variables: Option<BooleanArray1>,
    options: Option<&Bound<'py, PyDict>>,
    response_retention: &str,
    #[pyo3(from_py_with = super::scalars::checked_extract)] maximum_response_records: Option<usize>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] evaluation_budget: Option<usize>,
    noisy_repeat_evaluations: bool,
    #[pyo3(from_py_with = super::scalars::checked_extract)] constraint_tolerance: Option<f64>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] response_cache_size: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let errors: ErrorSlot = Rc::new(RefCell::new(None));
    let record = wrapper(
        options,
        "pareto-search",
        &["options", "feasibility", "seed"],
    )?;
    let seed = seed_field(record.as_ref())?;
    let settings = ParetoQuantityOptions {
        mapped: mapped_options(
            fixed_variables,
            response_retention,
            maximum_response_records,
            evaluation_budget,
            noisy_repeat_evaluations,
            response_cache_size,
        )?,
        constraint_tolerance,
        pareto: ParetoSolver {
            options: super::population_extra::pareto_options(
                py,
                dictionary_field(record.as_ref(), "options")?.as_ref(),
            )?,
            feasibility: super::population_domain::feasibility_options(
                dictionary_field(record.as_ref(), "feasibility")?.as_ref(),
                &errors,
            )?,
            seed,
        },
    };
    let initial = design_rows(initial_design)?;
    let callables = PythonMappers {
        py,
        errors: &errors,
        objective: &objective,
        inequality: inequality.as_ref(),
        equality: equality.as_ref(),
        combined: combined.as_ref(),
    };
    let result = with_mappers(py, &mapping, &callables, |native_mapping, mappers| {
        designopt_point::workflow::optimize_quantities_of_interest_pareto(
            native_mapping,
            initial.view(),
            lower.as_array(),
            upper.as_array(),
            mappers,
            &settings,
        )
    })?;
    mapped_pareto_to_python(py, &result, seed)
}

/// Read one score rule of the performance-score workflow: None (the default rule), a rule name, or a callable.
///
/// Output: the rule name (None for a callable or the default) and the optional Python scorer.
fn score_rule<'py>(
    value: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Option<String>, Option<Bound<'py, PyAny>>)> {
    match value {
        None => Ok((None, None)),
        Some(value) if value.is_callable() => Ok((None, Some(value.clone()))),
        Some(value) => Ok((Some(value.extract::<String>()?), None)),
    }
}

/// Minimize the deficit score of a Python design evaluator under its weighted physical-feasibility deficits.
///
/// Behavior: `evaluator(designs) -> DesignEvaluation` evaluates full design rows (a `NativeEvaluator` runs
/// natively). The objective is the deficit score of the performance deficits with `performance_weight` and
/// the `score_good` ("geometric-mean", the default, or "worst-case") and `score_bad` ("euclidean-norm", the
/// default, or "worst-case") rules, or Python scorers `(deficits, weights) -> one score per row`. The
/// inequality residuals are the physical deficits multiplied by `physical_feasibility_weight`. Weights are
/// positive finite scalars or vectors. `evaluation` is the merit record of the solver objective (no
/// scalarizer: the score is one column). The other keywords follow `optimize_quantities_of_interest`.
///
/// Result: as `optimize_quantities_of_interest`; the final check also requires every raw physical deficit
/// of the qualifying observation to be `<= 0` (else "final_feasibility_failed").
#[pyfunction(signature = (evaluator, initial_design, lower, upper, *, performance_weight=None, physical_feasibility_weight=None, fixed_variables=None, score_good=None, score_bad=None, solver="sqp", options=None, response_retention="metrics", maximum_response_records=None, evaluation_budget=None, noisy_repeat_evaluations=false, response_cache_size=1, evaluation=None), text_signature = "(evaluator, initial_design, lower, upper, *, performance_weight=1.0, physical_feasibility_weight=1.0, fixed_variables=None, score_good=None, score_bad=None, solver='sqp', options=None, response_retention='metrics', maximum_response_records=None, evaluation_budget=None, noisy_repeat_evaluations=False, response_cache_size=1, evaluation=None)")]
#[allow(
    clippy::too_many_arguments,
    reason = "Python exposes the evaluator, the score rules, the solver selection, and the workflow controls."
)]
fn optimize_performance_score<'py>(
    py: Python<'py>,
    evaluator: Bound<'py, PyAny>,
    initial_design: RealArrayDyn,
    lower: RealArray1,
    upper: RealArray1,
    performance_weight: Option<RealArrayDyn>,
    physical_feasibility_weight: Option<RealArrayDyn>,
    fixed_variables: Option<BooleanArray1>,
    score_good: Option<Bound<'py, PyAny>>,
    score_bad: Option<Bound<'py, PyAny>>,
    solver: &str,
    options: Option<&Bound<'py, PyDict>>,
    response_retention: &str,
    #[pyo3(from_py_with = super::scalars::checked_extract)] maximum_response_records: Option<usize>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] evaluation_budget: Option<usize>,
    noisy_repeat_evaluations: bool,
    #[pyo3(from_py_with = super::scalars::checked_extract)] response_cache_size: usize,
    evaluation: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let errors: ErrorSlot = Rc::new(RefCell::new(None));
    let selected = point_solver(py, solver, options, &errors)?;
    let (good_name, good_callable) = score_rule(score_good.as_ref())?;
    let (bad_name, bad_callable) = score_rule(score_bad.as_ref())?;
    let mut settings = PerformanceScoreOptions {
        mapped: mapped_options(
            fixed_variables,
            response_retention,
            maximum_response_records,
            evaluation_budget,
            noisy_repeat_evaluations,
            response_cache_size,
        )?,
        evaluation: evaluation
            .map(|value| super::constrained::evaluation_options(value, errors.clone()))
            .transpose()?
            .unwrap_or_default(),
        ..PerformanceScoreOptions::default()
    };
    if let Some(weight) = super::scalar_or_vector(performance_weight, "performance_weight")? {
        settings.performance_weight = weight;
    }
    if let Some(weight) =
        super::scalar_or_vector(physical_feasibility_weight, "physical_feasibility_weight")?
    {
        settings.physical_feasibility_weight = weight;
    }
    if let Some(name) = good_name {
        settings.score_good = GoodScorePolicy::from_name(&name).ok_or_else(|| {
            PyValueError::new_err(format!(
                "score_good must be geometric-mean, worst-case, or a callable, not {name}"
            ))
        })?;
    }
    if let Some(name) = bad_name {
        settings.score_bad = BadScorePolicy::from_name(&name).ok_or_else(|| {
            PyValueError::new_err(format!(
                "score_bad must be euclidean-norm, worst-case, or a callable, not {name}"
            ))
        })?;
    }
    let initial = design_rows(initial_design)?;
    let scorer = |callable: Option<Bound<'py, PyAny>>| {
        callable.map(|callable| super::evaluators::PythonScore {
            callback: callable.unbind(),
            errors: errors.clone(),
        })
    };
    let mut good = scorer(good_callable);
    let mut bad = scorer(bad_callable);
    let scorers = PerformanceScorers {
        score_good: good.as_mut().map(|score| score as &mut dyn DeficitScore),
        score_bad: bad.as_mut().map(|score| score as &mut dyn DeficitScore),
    };
    let mut native_evaluator = super::evaluators::PythonEvaluator::new(py, evaluator, &errors)?;
    let result = designopt_point::workflow::optimize_performance_score(
        &mut native_evaluator,
        initial.view(),
        lower.as_array(),
        upper.as_array(),
        SolverSelection::Native(&selected),
        &settings,
        scorers,
    );
    drop(native_evaluator);
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    mapped_result_to_python(py, &result.map_err(native_error)?, &selected)
}

/// Register the solve workflow and the mapped workflows.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(solve, module)?)?;
    module.add_function(wrap_pyfunction!(optimize_quantities_of_interest, module)?)?;
    module.add_function(wrap_pyfunction!(
        optimize_quantities_of_interest_pareto,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(optimize_performance_score, module)?)?;
    Ok(())
}
