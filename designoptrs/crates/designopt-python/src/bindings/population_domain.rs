//! Bind the population methods with physical constraints, integer variables, and Python operator
//! callbacks.

use super::constrained::PyConstraintResiduals;
use super::{
    PyDesignBox, RealArray1, RealArray2, callback_failure, counts_to_python, native_error,
};
use designopt_core::{DesignBox, Result};
use designopt_point::constrained::{ConstraintTolerances, NonlinearConstraints};
use designopt_point::population::*;
use ndarray::ArrayView2;
use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::cell::RefCell;
use std::rc::Rc;

/// Read the `feasibility` mapping of `optimize_population_domain`; omitted keys keep the native
/// defaults.
///
/// The penalty callables of `evaluation` keep their first Python exception in `errors`. The native
/// entry point checks the combination of keys before any draw or callback.
pub(super) fn feasibility_options(
    dictionary: Option<&Bound<'_, PyDict>>,
    errors: &Rc<RefCell<Option<PyErr>>>,
) -> PyResult<PopulationFeasibilityOptions> {
    let mut options = PopulationFeasibilityOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match name.as_str() {
                "max_constraint_evaluations" => {
                    options.max_constraint_evaluations = super::scalars::checked_extract(&value)?
                }
                "integer_projection" => {
                    const PROJECTIONS: &[&str] = &["ties-to-even", "ties-away-from-zero"];
                    let given = value.extract::<String>()?;
                    options.integer_projection =
                        match designopt_core::choice!(given.as_str(), PROJECTIONS) {
                            Some("ties-to-even") => IntegerProjection::TiesToEven,
                            Some("ties-away-from-zero") => IntegerProjection::TiesAwayFromZero,
                            _ => {
                                return Err(PyValueError::new_err(
                                    designopt_core::choice_names::unknown_choice(
                                        "integer_projection",
                                        &given,
                                        PROJECTIONS,
                                    ),
                                ));
                            }
                        }
                }
                "infeasible_spread" => {
                    options.infeasible_spread = match designopt_core::choice!(
                        value.extract::<String>()?.as_str(),
                        ["continue-search", "stop-with-evidence"]
                    ) {
                        Some("continue-search") => InfeasibleSpreadPolicy::ContinueSearch,
                        Some("stop-with-evidence") => InfeasibleSpreadPolicy::StopWithEvidence,
                        _ => {
                            return Err(PyValueError::new_err(
                                "infeasible_spread must be continue_search or stop_with_evidence",
                            ));
                        }
                    }
                }
                "infeasible_objective" => {
                    options.infeasible_objective = match designopt_core::choice!(
                        value.extract::<String>()?.as_str(),
                        ["evaluate", "skip"]
                    ) {
                        Some("evaluate") => InfeasibleObjectiveEvaluation::Evaluate,
                        Some("skip") => InfeasibleObjectiveEvaluation::Skip,
                        _ => {
                            return Err(PyValueError::new_err(
                                "infeasible_objective must be evaluate or skip",
                            ));
                        }
                    }
                }
                "reuse_equal_designs" => {
                    options.reuse_equal_designs = super::scalars::checked_extract(&value)?
                }
                "constraint_selection" => {
                    options.constraint_selection = ConstraintSelection::from_name(
                        &value.extract::<String>()?,
                    )
                    .ok_or_else(|| {
                        PyValueError::new_err(
                            "constraint_selection must be feasible-first or scalar-merit",
                        )
                    })?
                }
                "evaluation" => {
                    options.evaluation =
                        super::constrained::evaluation_options(&value, errors.clone())?
                }
                "retain_evaluations" => {
                    options.retain_evaluations = super::scalars::checked_extract(&value)?
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown population feasibility option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Read the `direct` mapping of `optimize_population_domain`: `outside_points` ("reject", the
/// default, or "sweep").
pub(super) fn direct_options(
    direct: Option<&Bound<'_, PyDict>>,
) -> PyResult<DirectSamplingOptions> {
    let mut extension = DirectSamplingOptions::default();
    if let Some(dictionary) = direct {
        for (key, value) in dictionary {
            match key.extract::<String>()?.as_str() {
                "outside_points" => {
                    extension.outside_points = match designopt_core::choice!(
                        value.extract::<String>()?.as_str(),
                        ["reject", "sweep"]
                    ) {
                        Some("reject") => SamplingOutsidePolicy::Reject,
                        Some("sweep") => SamplingOutsidePolicy::Sweep,
                        _ => {
                            return Err(PyValueError::new_err(
                                "outside_points must be reject or sweep",
                            ));
                        }
                    }
                }
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown direct sampling control: {name}"
                    )));
                }
            }
        }
    }
    Ok(extension)
}

/// Copy one evaluated scalar candidate with its physical residual record.
fn candidate_to_python<'py>(
    py: Python<'py>,
    candidate: &FeasiblePopulationCandidate,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("point", candidate.point.to_owned().into_pyarray(py))?;
    item.set_item("objective_value", candidate.objective_value)?;
    item.set_item("merit", candidate.merit)?;
    item.set_item("objective_skipped", candidate.objective_skipped)?;
    item.set_item(
        "residuals",
        PyConstraintResiduals {
            inner: candidate.residuals.clone(),
        },
    )?;
    item.set_item("domain_feasible", candidate.domain_feasible)?;
    item.set_item("physically_feasible", candidate.physically_feasible)?;
    item.set_item("raw_violation", candidate.raw_violation)?;
    item.set_item("violation", candidate.violation)?;
    item.set_item(
        "evaluation",
        super::point_records::optional_evaluation(py, candidate.evaluation.as_ref())?,
    )?;
    Ok(item)
}

/// Copy every evaluated scalar candidate into a new dictionary.
fn candidates_to_python<'py>(
    py: Python<'py>,
    candidates: &[FeasiblePopulationCandidate],
) -> PyResult<Bound<'py, PyList>> {
    let items = PyList::empty(py);
    for candidate in candidates {
        items.append(candidate_to_python(py, candidate)?)?;
    }
    Ok(items)
}

/// Copy a convergence state; an unavailable previous value stays None.
fn convergence_to_python<'py>(
    py: Python<'py>,
    state: &PopulationConvergenceState<'_>,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("iteration", state.iteration)?;
    item.set_item("population", candidates_to_python(py, state.population)?)?;
    item.set_item(
        "population_previous",
        state
            .population_previous
            .map(|values| candidates_to_python(py, values))
            .transpose()?,
    )?;
    item.set_item(
        "optimum",
        state
            .optimum
            .map(|value| candidate_to_python(py, value))
            .transpose()?,
    )?;
    item.set_item(
        "optimum_previous",
        state
            .optimum_previous
            .map(|value| candidate_to_python(py, value))
            .transpose()?,
    )?;
    item.set_item("counts", counts_to_python(py, &state.counts)?)?;
    Ok(item)
}

/// Copy a generation record, whether or not the history is retained.
fn iteration_to_python<'py>(
    py: Python<'py>,
    record: &FeasiblePopulationIteration,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("iteration", record.iteration)?;
    item.set_item(
        "best_feasible",
        record
            .best_feasible
            .as_ref()
            .map(|value| candidate_to_python(py, value))
            .transpose()?,
    )?;
    item.set_item(
        "best_violation",
        record
            .best_violation
            .as_ref()
            .map(|value| candidate_to_python(py, value))
            .transpose()?,
    )?;
    item.set_item(
        "best_infeasible",
        record
            .best_infeasible
            .as_ref()
            .map(|value| candidate_to_python(py, value))
            .transpose()?,
    )?;
    item.set_item(
        "best_objective",
        record
            .best_objective
            .as_ref()
            .map(|value| candidate_to_python(py, value))
            .transpose()?,
    )?;
    item.set_item(
        "best_merit",
        record
            .best_merit
            .as_ref()
            .map(|value| candidate_to_python(py, value))
            .transpose()?,
    )?;
    item.set_item(
        "evaluation",
        super::point_records::optional_evaluation(py, record.evaluation.as_ref())?,
    )?;
    item.set_item("counts", counts_to_python(py, &record.counts)?)?;
    item.set_item("invalid_objectives", record.invalid_objectives)?;
    item.set_item(
        "population_spread_satisfied",
        record.population_spread_satisfied,
    )?;
    item.set_item("all_physical_feasible", record.all_physical_feasible)?;
    item.set_item(
        "population",
        record
            .population
            .as_ref()
            .map(|values| candidates_to_python(py, values))
            .transpose()?,
    )?;
    item.set_item(
        "details",
        record
            .details
            .as_ref()
            .map(|value| super::population::details_to_python(py, value))
            .transpose()?,
    )?;
    item.set_item("elapsed_seconds", record.elapsed_seconds)?;
    Ok(item)
}

/// Copy the physical-domain fields; absent constraints stay None and never count as zero violation.
pub(super) fn domain_to_python<'py>(
    py: Python<'py>,
    item: &Bound<'py, PyDict>,
    bounds: &DesignBox,
    integer_variables: &[usize],
    tolerances: Option<&ConstraintTolerances>,
    integer_projection: IntegerProjection,
) -> PyResult<()> {
    item.set_item(
        "bounds",
        PyDesignBox {
            inner: bounds.clone(),
        },
    )?;
    item.set_item("integer_variables", integer_variables)?;
    item.set_item(
        "constraint_tolerances",
        tolerances
            .map(|values| -> PyResult<Bound<'py, PyDict>> {
                let data = PyDict::new(py);
                data.set_item("inequality", values.inequality.to_owned().into_pyarray(py))?;
                data.set_item("equality", values.equality.to_owned().into_pyarray(py))?;
                Ok(data)
            })
            .transpose()?,
    )?;
    item.set_item(
        "integer_projection",
        match integer_projection {
            IntegerProjection::TiesToEven => "ties-to-even",
            IntegerProjection::TiesAwayFromZero => "ties-away-from-zero",
        },
    )?;
    Ok(())
}

/// Copy every scalar-domain result field and the optional observed population.
pub(super) fn result_to_python<'py>(
    py: Python<'py>,
    result: &FeasiblePopulationResult,
    method: &str,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item(
        "restart_summaries",
        super::population::restart_summaries(py, &result.restart_summaries)?,
    )?;
    item.set_item("method", method)?;
    item.set_item("seed", seed)?;
    item.set_item("random_algorithm", "ChaCha8Rng (rand_chacha 0.9)")?;
    item.set_item(
        "point",
        result
            .point
            .as_ref()
            .map(|array| array.to_owned().into_pyarray(py)),
    )?;
    item.set_item("objective_value", result.objective_value)?;
    item.set_item("qualification_available", result.qualification_available)?;
    item.set_item(
        "feasible",
        result.qualification_available.then_some(result.feasible),
    )?;
    item.set_item(
        "planned_initial_population",
        result
            .planned_initial_population
            .as_ref()
            .map(|rows| rows.to_owned().into_pyarray(py)),
    )?;
    item.set_item("success", result.success)?;
    item.set_item("status", result.public_status().as_str())?;
    item.set_item("solver_status", result.solver_status.as_str())?;
    item.set_item(
        "best_feasible",
        result
            .best_feasible
            .as_ref()
            .map(|value| candidate_to_python(py, value))
            .transpose()?,
    )?;
    item.set_item(
        "best_violation",
        result
            .best_violation
            .as_ref()
            .map(|value| candidate_to_python(py, value))
            .transpose()?,
    )?;
    item.set_item(
        "best_infeasible",
        result
            .best_infeasible
            .as_ref()
            .map(|value| candidate_to_python(py, value))
            .transpose()?,
    )?;
    item.set_item(
        "best_objective",
        result
            .best_objective
            .as_ref()
            .map(|value| candidate_to_python(py, value))
            .transpose()?,
    )?;
    item.set_item(
        "best_merit",
        result
            .best_merit
            .as_ref()
            .map(|value| candidate_to_python(py, value))
            .transpose()?,
    )?;
    item.set_item("constraint_violation", result.constraint_violation)?;
    item.set_item(
        "final_evaluation",
        super::point_records::optional_evaluation(py, result.final_evaluation.as_ref())?,
    )?;
    item.set_item(
        "initial_rng_state",
        super::regions::to_python(py, &result.initial_rng_state)?,
    )?;
    item.set_item("counts", counts_to_python(py, &result.counts)?)?;
    item.set_item("invalid_objectives", result.invalid_objectives)?;
    item.set_item("reused_evaluations", result.reused_evaluations)?;
    item.set_item("n_iterations", result.n_iterations)?;
    item.set_item(
        "population_spread_satisfied",
        result.population_spread_satisfied,
    )?;
    item.set_item("all_physical_feasible", result.all_physical_feasible)?;
    domain_to_python(
        py,
        &item,
        &result.bounds,
        &result.integer_variables,
        result.constraint_tolerances.as_ref(),
        result.integer_projection,
    )?;
    item.set_item(
        "outside_points",
        match result.outside_points {
            SamplingOutsidePolicy::Reject => "reject",
            SamplingOutsidePolicy::Sweep => "sweep",
        },
    )?;
    item.set_item(
        "initial_population",
        result
            .initial_population
            .as_ref()
            .map(|values| candidates_to_python(py, values))
            .transpose()?,
    )?;
    item.set_item(
        "final_population",
        result
            .final_population
            .as_ref()
            .map(|values| candidates_to_python(py, values))
            .transpose()?,
    )?;
    let history = PyList::empty(py);
    for record in &result.history {
        history.append(iteration_to_python(py, record)?)?;
    }
    item.set_item("history", history)?;
    item.set_item("elapsed_seconds", result.elapsed_seconds)?;
    Ok(item)
}

/// Accepted names of the `method` of `optimize_population_domain`.
const DOMAIN_POPULATION_METHOD_NAMES: &[&str] = &[
    "controlled-random-search",
    "esch",
    "stochastic-ranking-evolution-strategy",
    "natural-evolution-strategy",
    "artificial-bee-colony",
    "ant-colony",
    "covariance-matrix-adaptation",
    "genetic-algorithm",
    "sampling",
    "differential-evolution",
    "particle-swarm",
];

/// Run a population method with physical constraints and integer variables.
///
/// The method projects each proposal onto the integer variables before the objective and the
/// residual callbacks. A converged objective spread alone cannot make an infeasible design
/// successful.
///
/// Parameters:
/// - `method` (str): "differential-evolution", "particle-swarm", "genetic-algorithm",
///   "covariance-matrix-adaptation", "sampling" (direct sampling), "controlled-random-search",
///   "stochastic-ranking-evolution-strategy", "natural-evolution-strategy",
///   "artificial-bee-colony", "ant-colony", or "esch" (evolutionary strategy with Cauchy distribution).
/// - `objective` (callable): takes a copied 1D point and returns a float. With `vectorized=True`,
///   it takes a 2D array with one design per row and returns one value per row; each complete batch
///   then forms one call per channel.
/// - `bounds` (`DesignBox`): the domain.
/// - `initial` (2D array of float or None): starting rows. Natural evolution strategy requires
///   exactly one row. Covariance matrix adaptation uses `initial_mean` instead.
/// - `initial_mean` (1D array of float or None): required for "covariance-matrix-adaptation", and
///   only there.
/// - `constraints` (callable or None): returns `ConstraintResiduals` (with `vectorized=True`, a
///   sequence of them, one per row).
/// - `nonfinite_policy`, `inequality_tolerances`, `equality_tolerances`: as for
///   `optimize_constrained`. The tolerances need `constraints`.
/// - `integer_variables` (sequence of int or None): zero-based indices of the integer variables.
///   Stochastic ranking, natural evolution strategy and ant colony require continuous variables.
/// - `seed` (int): the seed of an independent ChaCha8 stream. The draws do not reproduce NumPy.
///   Default 0.
/// - `options` (dict or None): the method's options mapping from `designoptrs.contracts`.
///   Stochastic ranking and artificial bee colony take shared population controls under
///   `population`. Controlled random search, natural evolution strategy, ant colony and ESCH
///   take `max_iterations`, `max_evaluations`, `history` and `evaluation_budget` directly.
///   ESCH uses `population_size` parents and `offspring_count` children per generation.
///   See `EschOptions` for mutation controls. ESCH reports the best observation without
///   a global optimality certificate.
///   With Laplace crossover and power mutation together, `offspring` can still hold fractional
///   integer coordinates. The solver draws the floor or ceiling before evaluating `candidates`.
/// - `feasibility` (dict or None): the fields of the native `PopulationFeasibilityOptions`
///   (designopt-point), which documents their meanings and defaults: `max_constraint_evaluations`,
///   `integer_projection` ("ties-to-even" or "ties-away-from-zero"), `infeasible_spread`
///   ("continue-search" or "stop-with-evidence"), `infeasible_objective` ("evaluate" or "skip"),
///   `reuse_equal_designs`, `constraint_selection` ("feasible-first" or "scalar-merit"),
///   `evaluation` (the merit mapping of `optimize_constrained`), and `retain_evaluations` (keep one
///   `ObjectiveEvaluation` record per evaluated design).
/// - `sampling` (callable or None): `sampling(lower, upper, count, seed)` returns `count` new rows;
///   `seed` is an int drawn from the run stream. Natural evolution strategy, ant colony and ESCH
///   use their own sampling rules and reject this callback.
/// - `convergence` (callable or None): `convergence(state, **convergence_options)` receives a
///   copied generation state and returns True to stop. Controlled random search, stochastic
///   ranking, natural evolution strategy, ESCH and both colony methods use `progress` for early
///   stopping and reject `convergence` and `convergence_options`.
/// - `convergence_options` (dict or None): with `convergence`, keyword arguments for it. Without
///   it, `{"tolerance": float}` of the default rule; not for "sampling" or
///   "covariance-matrix-adaptation" (which use `point_tolerance` and `objective_tolerance`).
/// - `velocity_sampling`, `velocity_sampling_options`: particle swarm only; as for
///   `optimize_population`.
/// - `operators` (dict or None): genetic algorithm only. Optional callables that replace the
///   built-in operators. A custom crossover conflicts with Laplace crossover. A custom
///   mutation conflicts with power mutation. Each `seed` is an int drawn from the run stream:
///   - `fitness(values) -> list of float`, where `values` holds a float or None per row;
///   - `selection(fitness, count, seed) -> list of (int, int)` parent index pairs;
///   - `crossover(one, two, fitness_one, fitness_two, seed) -> (child_one, child_two)`;
///   - `mutation(points, lower, upper, seed) -> points`.
/// - `direct` (dict or None): "sampling" only. `{"outside_points": "reject" | "sweep"}`; "reject"
///   is the default. "sweep" records the outside-domain rows independently of residual feasibility.
/// - `progress` (callable or None): receives a copied generation record; True stops the run.
/// - `vectorized` (bool): see `objective`; the constraints then also receive 2D arrays. Default
///   False.
///
/// Returns: a dictionary with the physical incumbent, independent callback counts, the domain
/// fields, the status, and the optional history.
///
/// Raises:
/// - `ValueError`: an unknown method or option key, or a control that the method does not accept.
///
/// The first exception of a Python callable is raised unchanged.
#[pyfunction(signature = (method, objective, bounds, *, initial=None, initial_mean=None, constraints=None, nonfinite_policy="error", inequality_tolerances=None, equality_tolerances=None, integer_variables=None, seed=0, options=None, feasibility=None, sampling=None, convergence=None, convergence_options=None, velocity_sampling=None, velocity_sampling_options=None, operators=None, direct=None, progress=None, vectorized=false))]
#[allow(
    clippy::too_many_arguments,
    reason = "Physical domain, model callbacks, variation, and diagnostics are independent public controls."
)]
fn optimize_population_domain<'py>(
    py: Python<'py>,
    method: &str,
    objective: Bound<'py, PyAny>,
    bounds: &PyDesignBox,
    initial: Option<RealArray2>,
    initial_mean: Option<RealArray1>,
    constraints: Option<Bound<'py, PyAny>>,
    nonfinite_policy: &str,
    inequality_tolerances: Option<RealArray1>,
    equality_tolerances: Option<RealArray1>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] integer_variables: Option<Vec<usize>>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] seed: u64,
    options: Option<&Bound<'py, PyDict>>,
    feasibility: Option<&Bound<'py, PyDict>>,
    sampling: Option<Bound<'py, PyAny>>,
    convergence: Option<Bound<'py, PyAny>>,
    convergence_options: Option<&Bound<'py, PyDict>>,
    velocity_sampling: Option<Bound<'py, PyAny>>,
    velocity_sampling_options: Option<&Bound<'py, PyDict>>,
    operators: Option<&Bound<'py, PyDict>>,
    direct: Option<&Bound<'py, PyDict>>,
    progress: Option<Bound<'py, PyAny>>,
    vectorized: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let method =
        designopt_core::choice!(method, DOMAIN_POPULATION_METHOD_NAMES).ok_or_else(|| {
            PyValueError::new_err(designopt_core::choice_names::unknown_choice(
                "domain population method",
                method,
                DOMAIN_POPULATION_METHOD_NAMES,
            ))
        })?;
    if (method == "covariance-matrix-adaptation") != initial_mean.is_some() {
        return Err(PyValueError::new_err(
            "initial_mean is required only for covariance-matrix-adaptation",
        ));
    }
    if method == "covariance-matrix-adaptation" && initial.is_some() {
        return Err(PyValueError::new_err(
            "CMA uses initial_mean rather than initial rows",
        ));
    }
    if method != "genetic-algorithm" && operators.is_some() {
        return Err(PyValueError::new_err(
            "operators require method=genetic-algorithm",
        ));
    }
    if method != "sampling" && direct.is_some() {
        return Err(PyValueError::new_err(
            "direct controls require method=sampling",
        ));
    }
    if constraints.is_none() && (inequality_tolerances.is_some() || equality_tolerances.is_some()) {
        return Err(PyValueError::new_err(
            "residual tolerances require constraints",
        ));
    }
    super::population::validate_velocity_sampling(
        method,
        velocity_sampling.as_ref(),
        velocity_sampling_options,
    )?;
    if matches!(
        method,
        "controlled-random-search"
            | "esch"
            | "stochastic-ranking-evolution-strategy"
            | "natural-evolution-strategy"
            | "artificial-bee-colony"
            | "ant-colony"
    ) {
        if convergence.is_some() || convergence_options.is_some() {
            return Err(PyValueError::new_err(format!(
                "{method} does not accept convergence or convergence_options"
            )));
        }
        if velocity_sampling_options.is_some() {
            return Err(PyValueError::new_err(
                "velocity_sampling_options requires particle-swarm",
            ));
        }
    }
    if matches!(method, "ant-colony" | "esch") && sampling.is_some() {
        return Err(PyValueError::new_err(format!(
            "{method} does not accept a sampling callback"
        )));
    }
    if convergence_options.is_some() && method == "sampling" {
        return Err(PyValueError::new_err(
            "direct sampling uses threshold or exhaustion, not convergence_options",
        ));
    }
    if convergence_options.is_some()
        && convergence.is_none()
        && method == "covariance-matrix-adaptation"
    {
        return Err(PyValueError::new_err(
            "CMA default convergence uses point_tolerance and objective_tolerance",
        ));
    }
    if let Some(arguments) = convergence_options {
        for (key, _) in arguments {
            let _: String = key.extract()?;
        }
    }
    let default_tolerance = if convergence.is_none() {
        super::population::convergence_tolerance(convergence_options)?
    } else {
        None
    };
    let errors = Rc::new(RefCell::new(None));
    let feasibility = feasibility_options(feasibility, &errors)?;
    let extension = direct_options(direct)?;
    let (mut differential, mut swarm, mut genetic) = super::population::scalar_options(
        method,
        if matches!(
            method,
            "differential-evolution" | "particle-swarm" | "genetic-algorithm"
        ) {
            options
        } else {
            None
        },
    )?;
    if convergence.is_none() && convergence_options.is_some() {
        differential.population.convergence_tolerance = default_tolerance;
        swarm.population.convergence_tolerance = default_tolerance;
        genetic.population.convergence_tolerance = default_tolerance;
    }
    let covariance = super::population_extra::covariance_options(
        py,
        if method == "covariance-matrix-adaptation" {
            options
        } else {
            None
        },
    )?;
    let brute = super::population_extra::brute_options(
        py,
        if method == "sampling" { options } else { None },
    )?;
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
    let integer_variables = integer_variables.unwrap_or_default();
    let mut nonlinear = if let Some(residuals) = residuals.as_mut() {
        Some(super::constrained::apply_nonfinite_policy(
            NonlinearConstraints::with_optional_tolerances(
                residuals,
                inequality_tolerances.map(|array| array.0),
                equality_tolerances.map(|array| array.0),
            )
            .map_err(native_error)?,
            nonfinite_policy,
        )?)
    } else {
        None
    };
    let mut problem = PopulationProblem::new(&mut scalar, &bounds.inner);
    problem.constraints = nonlinear.as_mut();
    problem.integer_variables = integer_variables;
    let mut sampler = |bounds: &DesignBox, count: usize, rng: &mut dyn RngCore| {
        let result = sampling
            .as_ref()
            .expect("sampler supplied")
            .call1((
                bounds.lower().to_owned().into_pyarray(py),
                bounds.upper().to_owned().into_pyarray(py),
                count,
                rng.next_u64(),
            ))
            .and_then(|value| value.extract::<RealArray2>().map(|array| array.0));
        match result {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let mut stop = |state: &PopulationConvergenceState<'_>| {
        let result = convergence_to_python(py, state)
            .and_then(|state| {
                convergence
                    .as_ref()
                    .expect("convergence supplied")
                    .call((state,), convergence_options)
            })
            .and_then(|value| super::scalars::checked_extract::<bool>(&value));
        match result {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let mut velocity_sampler = |limits: &DesignBox, count: usize, rng: &mut dyn RngCore| {
        let payload = velocity_sampling_options
            .cloned()
            .unwrap_or_else(|| PyDict::new(py));
        let response = velocity_sampling
            .as_ref()
            .expect("velocity sampler supplied")
            .call1((
                limits.lower().to_owned().into_pyarray(py),
                limits.upper().to_owned().into_pyarray(py),
                count,
                rng.next_u64(),
                payload,
            ))
            .and_then(|value| value.extract::<RealArray2>().map(|rows| rows.0));
        match response {
            Ok(rows) => Ok(rows),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let mut callbacks = PopulationCallbacks {
        velocity_sampling: if velocity_sampling.is_some() {
            Some(&mut velocity_sampler)
        } else {
            None
        },
        sampling: if sampling.is_some() {
            Some(&mut sampler)
        } else {
            None
        },
        convergence: if convergence.is_some() {
            Some(&mut stop)
        } else {
            None
        },
    };
    if let Some(operators) = operators {
        for (key, _) in operators {
            if !matches!(
                key.extract::<String>()?.as_str(),
                "fitness" | "selection" | "crossover" | "mutation"
            ) {
                return Err(PyValueError::new_err(
                    "genetic operators accept fitness, selection, crossover, and mutation",
                ));
            }
        }
    }
    let fitness = operators
        .map(|dictionary| dictionary.get_item("fitness"))
        .transpose()?
        .flatten();
    let selection = operators
        .map(|dictionary| dictionary.get_item("selection"))
        .transpose()?
        .flatten();
    let crossover = operators
        .map(|dictionary| dictionary.get_item("crossover"))
        .transpose()?
        .flatten();
    let mutation = operators
        .map(|dictionary| dictionary.get_item("mutation"))
        .transpose()?
        .flatten();
    let mut fitness_callback = |values: &[Option<f64>]| {
        let result = fitness
            .as_ref()
            .expect("fitness supplied")
            .call1((values.to_vec(),))
            .and_then(|value| super::scalars::checked_extract::<Vec<f64>>(&value));
        match result {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let mut selection_callback = |values: &[f64], count: usize, rng: &mut dyn RngCore| {
        let result = selection
            .as_ref()
            .expect("selection supplied")
            .call1((values.to_vec(), count, rng.next_u64()))
            .and_then(|value| super::scalars::checked_extract::<Vec<[usize; 2]>>(&value));
        match result {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let mut crossover_callback = |one: ArrayView2<'_, f64>,
                                  two: ArrayView2<'_, f64>,
                                  one_fitness: &[f64],
                                  two_fitness: &[f64],
                                  rng: &mut dyn RngCore| {
        let result = crossover
            .as_ref()
            .expect("crossover supplied")
            .call1((
                one.to_owned().into_pyarray(py),
                two.to_owned().into_pyarray(py),
                one_fitness.to_vec(),
                two_fitness.to_vec(),
                rng.next_u64(),
            ))
            .and_then(|value| {
                let (one, two) = value.extract::<(RealArray2, RealArray2)>()?;
                Ok((one.0, two.0))
            });
        match result {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let mut mutation_callback =
        |points: ArrayView2<'_, f64>, bounds: &DesignBox, rng: &mut dyn RngCore| {
            let result = mutation
                .as_ref()
                .expect("mutation supplied")
                .call1((
                    points.to_owned().into_pyarray(py),
                    bounds.lower().to_owned().into_pyarray(py),
                    bounds.upper().to_owned().into_pyarray(py),
                    rng.next_u64(),
                ))
                .and_then(|value| value.extract::<RealArray2>().map(|array| array.0));
            match result {
                Ok(value) => Ok(value),
                Err(error) => callback_failure(&errors, error),
            }
        };
    let mut genetic_operators = GeneticOperators {
        fitness: if fitness.is_some() {
            Some(&mut fitness_callback)
        } else {
            None
        },
        selection: if selection.is_some() {
            Some(&mut selection_callback)
        } else {
            None
        },
        crossover: if crossover.is_some() {
            Some(&mut crossover_callback)
        } else {
            None
        },
        mutation: if mutation.is_some() {
            Some(&mut mutation_callback)
        } else {
            None
        },
    };
    let mut observer = |record: &FeasiblePopulationIteration| {
        let result = iteration_to_python(py, record)
            .and_then(|record| {
                progress
                    .as_ref()
                    .expect("progress supplied")
                    .call1((record,))
            })
            .and_then(|value| super::scalars::checked_extract::<bool>(&value));
        match result {
            Ok(value) => value,
            Err(error) => {
                let _: Result<()> = callback_failure(&errors, error);
                true
            }
        }
    };
    let progress = if progress.is_some() {
        Some(&mut observer as &mut FeasiblePopulationProgressCallback<'_>)
    } else {
        None
    };
    let initial = initial.as_ref().map(|array| array.as_array());
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let result = match method {
        "esch" => esch(
            &mut problem,
            initial,
            &mut rng,
            &super::esch::options(options)?,
            &feasibility,
            &mut callbacks,
            progress,
        ),
        "controlled-random-search" => controlled_random_search(
            &mut problem,
            initial,
            &mut rng,
            &super::controlled_random_search::options(options)?,
            &feasibility,
            &mut callbacks,
            progress,
        ),
        "stochastic-ranking-evolution-strategy" => stochastic_ranking_evolution_strategy(
            &mut problem,
            initial,
            &mut rng,
            &super::stochastic_ranking_evolution_strategy::options(options)?,
            &feasibility,
            &mut callbacks,
            progress,
        ),
        "natural-evolution-strategy" => natural_evolution_strategy(
            &mut problem,
            initial,
            &mut rng,
            &super::natural_evolution_strategy::options(options)?,
            &feasibility,
            &mut callbacks,
            progress,
        ),
        "artificial-bee-colony" => artificial_bee_colony(
            &mut problem,
            initial,
            &mut rng,
            &super::artificial_bee_colony::options(options)?,
            &feasibility,
            &mut callbacks,
            progress,
        ),
        "ant-colony" => ant_colony(
            &mut problem,
            initial,
            &mut rng,
            &super::ant_colony::options(options)?,
            &feasibility,
            progress,
        ),
        "differential-evolution" => differential_evolution_with_callbacks(
            &mut problem,
            initial,
            &mut rng,
            &differential,
            &feasibility,
            &mut callbacks,
            progress,
        ),
        "particle-swarm" => particle_swarm_with_callbacks(
            &mut problem,
            initial,
            &mut rng,
            &swarm,
            &feasibility,
            &mut callbacks,
            progress,
        ),
        "genetic-algorithm" => genetic_algorithm_with_callbacks(
            &mut problem,
            initial,
            &mut rng,
            &genetic,
            &feasibility,
            &mut callbacks,
            &mut genetic_operators,
            progress,
        ),
        "covariance-matrix-adaptation" => covariance_matrix_adaptation_with_callbacks(
            &mut problem,
            initial_mean
                .as_ref()
                .expect("validated initial mean")
                .as_array(),
            &mut rng,
            &covariance,
            &feasibility,
            &mut callbacks,
            progress,
        ),
        "sampling" => brute_force_sampling_with_callbacks(
            &mut problem,
            initial,
            &mut rng,
            &brute,
            &feasibility,
            &extension,
            &mut callbacks,
            progress,
        ),
        _ => unreachable!("validated domain population method"),
    };
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    result_to_python(py, &result.map_err(native_error)?, method, seed)
}

/// Copy one vector observation and its physical-domain record.
pub(super) fn pareto_candidate_to_python<'py>(
    py: Python<'py>,
    candidate: &FeasibleParetoCandidate,
) -> PyResult<Bound<'py, PyDict>> {
    let item = super::point_records::record(py, candidate, &["residuals"])?;
    item.set_item(
        "residuals",
        PyConstraintResiduals {
            inner: candidate.residuals.clone(),
        },
    )?;
    Ok(item)
}

/// Copy vector candidate rows without scalarization.
pub(super) fn pareto_candidates_to_python<'py>(
    py: Python<'py>,
    values: &[FeasibleParetoCandidate],
) -> PyResult<Bound<'py, PyList>> {
    let items = PyList::empty(py);
    for value in values {
        items.append(pareto_candidate_to_python(py, value)?)?;
    }
    Ok(items)
}

/// Copy a Pareto archive transition and the optional survivor selection record.
fn pareto_iteration_to_python<'py>(
    py: Python<'py>,
    record: &FeasibleParetoIteration,
) -> PyResult<Bound<'py, PyDict>> {
    let item = super::point_records::record(py, record, &["archive", "population", "offspring"])?;
    for (name, candidates) in [
        ("archive", &record.archive),
        ("population", &record.population),
        ("offspring", &record.offspring),
    ] {
        item.set_item(
            name,
            candidates
                .as_ref()
                .map(|values| pareto_candidates_to_python(py, values))
                .transpose()?,
        )?;
    }
    Ok(item)
}

/// Approximate a Pareto front with physical constraints and integer variables, then verify the
/// archive.
///
/// Every objective is minimized. The method projects each proposal onto the integer variables
/// before the callbacks. An archive stall does not certify that the front is complete or globally
/// optimal. When the final budget denies verification, the observed archive rows stay, with
/// qualification unavailable.
///
/// Parameters:
/// - `objective` (callable): takes a copied 1D point and returns a fixed-length vector of at least
///   two floats. With `vectorized=True`, it takes a 2D array with one design per row and returns
///   one objective row per design.
/// - `bounds`, `initial`, `constraints`, `nonfinite_policy`, `inequality_tolerances`,
///   `equality_tolerances`, `integer_variables`, `seed`, `feasibility`, `sampling`, `progress`,
///   `vectorized`: as for `optimize_population_domain`.
/// - `options` (dict or None): as for `pareto_search`.
/// - `violation_ties` (dict or None): how infeasible rows share a violation rank. `{"kind":
///   "relative", "relative": 1e-5, "absolute": 1e-8}` (the defaults) ties adjacent sorted
///   violations within `absolute + relative * abs(previous)`; `{"kind": "exact"}` ties only equal
///   violations. The ties change only the ranking of infeasible rows.
///
/// Returns: a dictionary with the observed and the verified archives, the verification rejections
/// and completeness, separate counts, the domain policies, and the optional history.
///
/// Raises:
/// - `ValueError`: invalid inputs, an unknown option key, or tolerances without `constraints`.
/// - `RuntimeError`: an objective vector with fewer than two entries or a changing length.
///
/// The first exception of a Python callable is raised unchanged.
#[pyfunction(signature = (objective, bounds, *, initial=None, constraints=None, nonfinite_policy="error", inequality_tolerances=None, equality_tolerances=None, integer_variables=None, seed=0, options=None, feasibility=None, violation_ties=None, sampling=None, progress=None, vectorized=false))]
#[allow(
    clippy::too_many_arguments,
    reason = "Pareto ranking and physical-domain controls require independent inputs."
)]
fn pareto_search_domain<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    bounds: &PyDesignBox,
    initial: Option<RealArray2>,
    constraints: Option<Bound<'py, PyAny>>,
    nonfinite_policy: &str,
    inequality_tolerances: Option<RealArray1>,
    equality_tolerances: Option<RealArray1>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] integer_variables: Option<Vec<usize>>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] seed: u64,
    options: Option<&Bound<'py, PyDict>>,
    feasibility: Option<&Bound<'py, PyDict>>,
    violation_ties: Option<&Bound<'py, PyDict>>,
    sampling: Option<Bound<'py, PyAny>>,
    progress: Option<Bound<'py, PyAny>>,
    vectorized: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let options = super::population_extra::pareto_options(py, options)?;
    let errors = Rc::new(RefCell::new(None));
    let feasibility = feasibility_options(feasibility, &errors)?;
    if constraints.is_none() && (inequality_tolerances.is_some() || equality_tolerances.is_some()) {
        return Err(PyValueError::new_err(
            "residual tolerances require constraints",
        ));
    }
    let mut ties = ParetoViolationTies::default();
    if let Some(dictionary) = violation_ties {
        let kind = dictionary
            .get_item("kind")?
            .map(|value| value.extract::<String>())
            .transpose()?
            .unwrap_or_else(|| "relative".into());
        for (key, _) in dictionary {
            if !matches!(
                key.extract::<String>()?.as_str(),
                "kind" | "relative" | "absolute"
            ) {
                return Err(PyValueError::new_err(
                    "violation_ties accepts kind, relative, and absolute",
                ));
            }
        }
        ties = match designopt_core::choice!(kind.as_str(), ["exact", "relative"]) {
            Some("exact") => {
                if dictionary.contains("relative")? || dictionary.contains("absolute")? {
                    return Err(PyValueError::new_err(
                        "exact violation ties do not accept relative or absolute controls",
                    ));
                }
                ParetoViolationTies::Exact
            }
            Some("relative") => ParetoViolationTies::Relative {
                relative: dictionary
                    .get_item("relative")?
                    .map(|value| super::scalars::checked_extract(&value))
                    .transpose()?
                    .unwrap_or(1e-5),
                absolute: dictionary
                    .get_item("absolute")?
                    .map(|value| super::scalars::checked_extract(&value))
                    .transpose()?
                    .unwrap_or(1e-8),
            },
            _ => {
                return Err(PyValueError::new_err(
                    "violation_ties.kind must be exact or relative",
                ));
            }
        };
    }
    let mut vector = super::point::PythonMultiObjective {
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
    let integer_variables = integer_variables.unwrap_or_default();
    let mut nonlinear = if let Some(residuals) = residuals.as_mut() {
        Some(super::constrained::apply_nonfinite_policy(
            NonlinearConstraints::with_optional_tolerances(
                residuals,
                inequality_tolerances.map(|array| array.0),
                equality_tolerances.map(|array| array.0),
            )
            .map_err(native_error)?,
            nonfinite_policy,
        )?)
    } else {
        None
    };
    let mut problem = ParetoProblem::new(&mut vector, &bounds.inner);
    problem.constraints = nonlinear.as_mut();
    problem.integer_variables = integer_variables;
    problem.violation_ties = ties;
    let mut sampler = |bounds: &DesignBox, count: usize, rng: &mut dyn RngCore| {
        let result = sampling
            .as_ref()
            .expect("sampling supplied")
            .call1((
                bounds.lower().to_owned().into_pyarray(py),
                bounds.upper().to_owned().into_pyarray(py),
                count,
                rng.next_u64(),
            ))
            .and_then(|value| value.extract::<RealArray2>().map(|array| array.0));
        match result {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let mut callbacks = PopulationCallbacks {
        velocity_sampling: None,
        sampling: if sampling.is_some() {
            Some(&mut sampler)
        } else {
            None
        },
        convergence: None,
    };
    let mut observer = |record: &FeasibleParetoIteration| {
        let result = pareto_iteration_to_python(py, record)
            .and_then(|record| {
                progress
                    .as_ref()
                    .expect("progress supplied")
                    .call1((record,))
            })
            .and_then(|value| super::scalars::checked_extract::<bool>(&value));
        match result {
            Ok(value) => value,
            Err(error) => {
                let _: Result<()> = callback_failure(&errors, error);
                true
            }
        }
    };
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let result = pareto_search_with_callbacks(
        &mut problem,
        initial.as_ref().map(|array| array.as_array()),
        &mut rng,
        &options,
        &feasibility,
        &mut callbacks,
        if progress.is_some() {
            Some(&mut observer)
        } else {
            None
        },
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    pareto_result_to_python(py, &result.map_err(native_error)?, seed)
}

/// Copy every Pareto-domain result field, the archives, and the optional populations and history.
///
/// Success does not certify a complete Pareto front.
pub(super) fn pareto_result_to_python<'py>(
    py: Python<'py>,
    result: &FeasibleParetoResult,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    evolution_result_to_python(
        py,
        result,
        seed,
        "pareto-search",
        pareto_iteration_to_python,
    )
}

/// Convert shared archive evidence and retain each method's selection history.
pub(super) fn evolution_result_to_python<'py, I>(
    py: Python<'py>,
    result: &FeasibleParetoResult<I>,
    seed: u64,
    method: &str,
    iteration_to_python: impl Fn(Python<'py>, &I) -> PyResult<Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("method", method)?;
    item.set_item("budget_exhausted", result.budget_exhausted())?;
    item.set_item("verify_final_archive", result.verify_final_archive)?;
    item.set_item("seed", seed)?;
    item.set_item("random_algorithm", "ChaCha8Rng (rand_chacha 0.9)")?;
    item.set_item("archive", pareto_candidates_to_python(py, &result.archive)?)?;
    item.set_item(
        "observed_archive",
        pareto_candidates_to_python(py, &result.observed_archive)?,
    )?;
    item.set_item(
        "archive_verification_complete",
        result.archive_verification_complete,
    )?;
    item.set_item(
        "verification_rejections",
        pareto_candidates_to_python(py, &result.verification_rejections)?,
    )?;
    item.set_item("qualification_available", result.qualification_available)?;
    item.set_item(
        "feasible",
        result.qualification_available.then_some(result.feasible),
    )?;
    item.set_item("constraint_violation", result.constraint_violation)?;
    item.set_item(
        "initial_rng_state",
        super::regions::to_python(py, &result.initial_rng_state)?,
    )?;
    item.set_item(
        "planned_initial_population",
        result
            .planned_initial_population
            .as_ref()
            .map(|rows| rows.to_owned().into_pyarray(py)),
    )?;
    item.set_item("success", result.success)?;
    item.set_item("status", result.public_status().as_str())?;
    item.set_item("solver_status", result.solver_status.as_str())?;
    item.set_item("final_hypervolume", result.final_hypervolume)?;
    item.set_item(
        "hypervolume_target",
        super::population_extra::hypervolume_target_to_python(
            py,
            result.hypervolume_target.as_ref(),
        )?,
    )?;
    item.set_item("objective_count", result.objective_count)?;
    item.set_item("counts", counts_to_python(py, &result.counts)?)?;
    item.set_item("invalid_objectives", result.invalid_objectives)?;
    item.set_item("reused_evaluations", result.reused_evaluations)?;
    item.set_item(
        "best_violation",
        result
            .best_violation
            .as_ref()
            .map(|value| pareto_candidate_to_python(py, value))
            .transpose()?,
    )?;
    item.set_item(
        "best_infeasible",
        result
            .best_infeasible
            .as_ref()
            .map(|value| pareto_candidate_to_python(py, value))
            .transpose()?,
    )?;
    item.set_item("n_iterations", result.n_iterations)?;
    domain_to_python(
        py,
        &item,
        &result.bounds,
        &result.integer_variables,
        result.constraint_tolerances.as_ref(),
        result.integer_projection,
    )?;
    let ties = PyDict::new(py);
    match result.violation_ties {
        ParetoViolationTies::Exact => ties.set_item("kind", "exact")?,
        ParetoViolationTies::Relative { relative, absolute } => {
            ties.set_item("kind", "relative")?;
            ties.set_item("relative", relative)?;
            ties.set_item("absolute", absolute)?;
        }
    }
    item.set_item("violation_ties", ties)?;
    item.set_item(
        "initial_population",
        result
            .initial_population
            .as_ref()
            .map(|values| pareto_candidates_to_python(py, values))
            .transpose()?,
    )?;
    item.set_item(
        "final_population",
        result
            .final_population
            .as_ref()
            .map(|values| pareto_candidates_to_python(py, values))
            .transpose()?,
    )?;
    let history = PyList::empty(py);
    for record in &result.history {
        history.append(iteration_to_python(py, record)?)?;
    }
    item.set_item("history", history)?;
    item.set_item("elapsed_seconds", result.elapsed_seconds)?;
    Ok(item)
}

/// Register `optimize_population_domain` and `pareto_search_domain`.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(optimize_population_domain, module)?)?;
    module.add_function(wrap_pyfunction!(pareto_search_domain, module)?)?;
    Ok(())
}
