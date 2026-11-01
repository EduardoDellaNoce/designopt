//! Preserve physical constraints, integer domains, and callback work in native population methods.

use super::constrained::PyConstraintResiduals;
use super::{
    PyDesignBox, RealArray1, RealArray2, callback_failure, counts_to_python, native_error,
};
use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_point::constrained::{ConstraintTolerances, NonlinearConstraints};
use designopt_point::population::*;
use ndarray::{ArrayView1, ArrayView2};
use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::cell::RefCell;

/// Read physical-domain policies, leaving native defaults unchanged when fields are omitted.
fn feasibility_options(
    dictionary: Option<&Bound<'_, PyDict>>,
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
                    options.integer_projection = match value.extract::<String>()?.as_str() {
                        "ties-to-even" => IntegerProjection::TiesToEven,
                        "ties-away-from-zero" => IntegerProjection::TiesAwayFromZero,
                        _ => {
                            return Err(PyValueError::new_err(
                                "integer_projection must be ties_to_even or ties_away_from_zero",
                            ));
                        }
                    }
                }
                "violation_measure" => {
                    options.violation_measure = match value.extract::<String>()?.as_str() {
                        "maximum-excess" => PopulationViolationMeasure::MaximumExcess,
                        "euclidean-excess" => PopulationViolationMeasure::EuclideanExcess,
                        "sum-excess" => PopulationViolationMeasure::SumExcess,
                        _ => {
                            return Err(PyValueError::new_err(
                                "violation_measure must be maximum_excess, euclidean_excess, or sum_excess",
                            ));
                        }
                    }
                }
                "infeasible_spread" => {
                    options.infeasible_spread = match value.extract::<String>()?.as_str() {
                        "continue-search" => InfeasibleSpreadPolicy::ContinueSearch,
                        "stop-with-evidence" => InfeasibleSpreadPolicy::StopWithEvidence,
                        _ => {
                            return Err(PyValueError::new_err(
                                "infeasible_spread must be continue_search or stop_with_evidence",
                            ));
                        }
                    }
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

/// Copy one fully evaluated scalar candidate and its original physical residual evidence.
fn candidate_to_python<'py>(
    py: Python<'py>,
    candidate: &FeasiblePopulationCandidate,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("point", candidate.point.to_owned().into_pyarray(py))?;
    item.set_item("objective_value", candidate.objective_value)?;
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
    item.set_item("violation_scale", candidate.violation_scale)?;
    item.set_item("scaled_violation", candidate.scaled_violation)?;
    Ok(item)
}

/// Copy all fully evaluated scalar candidate records into independent Python dictionaries.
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

/// Copy a native convergence state, including unavailable previous evidence as None.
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

/// Copy generation evidence independently of whether native history retention is enabled.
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

/// Copy physical-domain metadata without treating absent constraints as zero measured violation.
fn domain_to_python<'py>(
    py: Python<'py>,
    item: &Bound<'py, PyDict>,
    bounds: &DesignBox,
    integer_variables: &[usize],
    tolerances: Option<&ConstraintTolerances>,
    violation_measure: PopulationViolationMeasure,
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
        "violation_measure",
        match violation_measure {
            PopulationViolationMeasure::MaximumExcess => "maximum-excess",
            PopulationViolationMeasure::EuclideanExcess => "euclidean-excess",
            PopulationViolationMeasure::SumExcess => "sum-excess",
        },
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

/// Copy every native scalar-domain result signal and optional observed population.
fn result_to_python<'py>(
    py: Python<'py>,
    result: &FeasiblePopulationResult,
    method: &str,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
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
    item.set_item("status", result.status.as_str())?;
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
    item.set_item("counts", counts_to_python(py, &result.counts)?)?;
    item.set_item("invalid_objectives", result.invalid_objectives)?;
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
        result.violation_measure,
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

/// Run a native population method with explicit physical constraints and integer-domain policies.
///
/// Method selects differential_evolution, particle_swarm, genetic_algorithm,
/// covariance_matrix_adaptation, or brute_force_sampling. Initial contains owned
/// rows; CMA instead requires initial_mean. Constraints returns ConstraintResiduals
/// and requires matching tolerance vectors. Integer indices are zero-based.
/// Native code projects proposals before objective and residual callbacks.
/// Sampling receives owned lower/upper vectors, missing row count, and a drawn
/// native u64 seed. Convergence receives copied native generation evidence.
/// Genetic operator overrides receive owned arrays and explicit drawn seeds.
/// Return physical incumbents, independent callback counts, domain metadata,
/// native status, and optional history. Objective spread alone cannot make an
/// infeasible design successful. Explicit sweep sampling records outside-domain
/// evidence independently of residual feasibility.
#[pyfunction(signature = (method, objective, bounds, *, initial=None, initial_mean=None, constraints=None, inequality_tolerances=None, equality_tolerances=None, integer_variables=None, seed=0, options=None, feasibility=None, sampling=None, convergence=None, convergence_options=None, velocity_sampling=None, velocity_sampling_options=None, operators=None, direct=None, progress=None))]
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
) -> PyResult<Bound<'py, PyDict>> {
    if !matches!(
        method,
        "differential_evolution"
            | "particle_swarm"
            | "genetic_algorithm"
            | "covariance_matrix_adaptation"
            | "brute_force_sampling"
    ) {
        return Err(PyValueError::new_err(
            "unknown native domain population method",
        ));
    }
    if (method == "covariance_matrix_adaptation") != initial_mean.is_some() {
        return Err(PyValueError::new_err(
            "initial_mean is required only for covariance_matrix_adaptation",
        ));
    }
    if method == "covariance_matrix_adaptation" && initial.is_some() {
        return Err(PyValueError::new_err(
            "CMA uses initial_mean rather than initial rows",
        ));
    }
    if method != "genetic_algorithm" && operators.is_some() {
        return Err(PyValueError::new_err(
            "operators require method=genetic_algorithm",
        ));
    }
    if method != "brute_force_sampling" && direct.is_some() {
        return Err(PyValueError::new_err(
            "direct controls require method=brute-force-sampling",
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
    if convergence_options.is_some() && method == "brute_force_sampling" {
        return Err(PyValueError::new_err(
            "direct sampling uses threshold or exhaustion, not convergence_options",
        ));
    }
    if convergence_options.is_some()
        && convergence.is_none()
        && method == "covariance_matrix_adaptation"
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
    let feasibility = feasibility_options(feasibility)?;
    let mut extension = DirectSamplingOptions::default();
    if let Some(dictionary) = direct {
        for (key, value) in dictionary {
            match key.extract::<String>()?.as_str() {
                "initial_designs" => {
                    extension.initial_designs = if value.is_none() {
                        None
                    } else {
                        Some(value.extract::<RealArray2>()?.0)
                    }
                }
                "outside_points" => {
                    extension.outside_points = match value.extract::<String>()?.as_str() {
                        "reject" => SamplingOutsidePolicy::Reject,
                        "sweep" => SamplingOutsidePolicy::Sweep,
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
    let (mut differential, mut swarm, mut genetic) = super::population::scalar_options(
        method,
        if matches!(
            method,
            "differential_evolution" | "particle_swarm" | "genetic_algorithm"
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
        if method == "covariance_matrix_adaptation" {
            options
        } else {
            None
        },
    )?;
    let brute = super::population_extra::brute_options(
        py,
        if method == "brute_force_sampling" {
            options
        } else {
            None
        },
    )?;
    let errors = RefCell::new(None);
    let mut scalar = |point: ArrayView1<'_, f64>| {
        if errors.borrow().is_some() {
            return Err(DesignOptError::Evaluation(
                "Python callback already failed".into(),
            ));
        }
        match objective
            .call1((point.to_owned().into_pyarray(py),))
            .and_then(|value| super::scalars::checked_extract::<f64>(&value))
        {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let mut residuals = |point: ArrayView1<'_, f64>| {
        let result = constraints
            .as_ref()
            .expect("constraints supplied")
            .call1((point.to_owned().into_pyarray(py),))
            .and_then(|value| {
                let residuals = value.extract::<PyRef<'_, PyConstraintResiduals>>()?;
                Ok(residuals.inner.clone())
            });
        match result {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let integer_variables = integer_variables.unwrap_or_default();
    let mut nonlinear = if constraints.is_some() {
        let probe = super::constrained::width_probe(&bounds.inner, &integer_variables)?;
        let tolerances = super::constrained::tolerances_or_default(
            inequality_tolerances,
            equality_tolerances,
            probe.view(),
            &mut residuals,
        );
        if let Some(error) = errors.borrow_mut().take() {
            return Err(error);
        }
        let tolerances = tolerances.map_err(native_error)?;
        Some(NonlinearConstraints::new(&mut residuals, tolerances).map_err(native_error)?)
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
        "differential_evolution" => differential_evolution_with_callbacks(
            &mut problem,
            initial,
            &mut rng,
            &differential,
            &feasibility,
            &mut callbacks,
            progress,
        ),
        "particle_swarm" => particle_swarm_with_callbacks(
            &mut problem,
            initial,
            &mut rng,
            &swarm,
            &feasibility,
            &mut callbacks,
            progress,
        ),
        "genetic_algorithm" => genetic_algorithm_with_callbacks(
            &mut problem,
            initial,
            &mut rng,
            &genetic,
            &feasibility,
            &mut callbacks,
            &mut genetic_operators,
            progress,
        ),
        "covariance_matrix_adaptation" => covariance_matrix_adaptation_with_callbacks(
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
        _ => brute_force_sampling_with_callbacks(
            &mut problem,
            initial,
            &mut rng,
            &brute,
            &feasibility,
            &extension,
            &mut callbacks,
            progress,
        ),
    };
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    result_to_python(py, &result.map_err(native_error)?, method, seed)
}

/// Copy one original vector observation and its independent physical-domain evidence.
fn pareto_candidate_to_python<'py>(
    py: Python<'py>,
    candidate: &FeasibleParetoCandidate,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("point", candidate.point.to_owned().into_pyarray(py))?;
    item.set_item(
        "objectives",
        candidate
            .objectives
            .as_ref()
            .map(|array| array.to_owned().into_pyarray(py)),
    )?;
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
    item.set_item("violation_scale", candidate.violation_scale)?;
    item.set_item("scaled_violation", candidate.scaled_violation)?;
    Ok(item)
}

/// Copy vector candidate rows without scalarization or merged physical evidence.
fn pareto_candidates_to_python<'py>(
    py: Python<'py>,
    values: &[FeasibleParetoCandidate],
) -> PyResult<Bound<'py, PyList>> {
    let items = PyList::empty(py);
    for value in values {
        items.append(pareto_candidate_to_python(py, value)?)?;
    }
    Ok(items)
}

/// Copy an observed Pareto archive transition and optional survivor selection evidence.
fn pareto_iteration_to_python<'py>(
    py: Python<'py>,
    record: &FeasibleParetoIteration,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("iteration", record.iteration)?;
    item.set_item("counts", counts_to_python(py, &record.counts)?)?;
    item.set_item("invalid_objectives", record.invalid_objectives)?;
    item.set_item("front_change", record.front_change)?;
    item.set_item("stall_iterations", record.stall_iterations)?;
    item.set_item(
        "archive",
        record
            .archive
            .as_ref()
            .map(|values| pareto_candidates_to_python(py, values))
            .transpose()?,
    )?;
    item.set_item(
        "population",
        record
            .population
            .as_ref()
            .map(|values| pareto_candidates_to_python(py, values))
            .transpose()?,
    )?;
    item.set_item("selection_ranks", &record.selection_ranks)?;
    item.set_item("selection_crowding", &record.selection_crowding)?;
    item.set_item("elapsed_seconds", record.elapsed_seconds)?;
    Ok(item)
}

/// Approximate and independently verify a constrained/integer Pareto archive with native selection.
///
/// Objective returns a fixed vector with at least two minimized objectives from
/// each owned point. Residuals and tolerances follow optimize_population_domain.
/// Native code projects integer proposals before callbacks. Sampling receives
/// owned lower/upper vectors, count, and a drawn native seed. Violation ties
/// affect infeasible ranking only. Return observed and verified archives,
/// verification rejections/completeness, separate counts, domain policies, and
/// optional history. Final-budget denial retains observed archive rows with unavailable qualification.
/// Archive stall does not certify front completeness or global optimality.
#[pyfunction(signature = (objective, bounds, *, initial=None, constraints=None, inequality_tolerances=None, equality_tolerances=None, integer_variables=None, seed=0, options=None, feasibility=None, violation_ties=None, sampling=None, progress=None))]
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
    inequality_tolerances: Option<RealArray1>,
    equality_tolerances: Option<RealArray1>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] integer_variables: Option<Vec<usize>>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] seed: u64,
    options: Option<&Bound<'py, PyDict>>,
    feasibility: Option<&Bound<'py, PyDict>>,
    violation_ties: Option<&Bound<'py, PyDict>>,
    sampling: Option<Bound<'py, PyAny>>,
    progress: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let options = super::population_extra::pareto_options(py, options)?;
    let feasibility = feasibility_options(feasibility)?;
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
        ties = match kind.as_str() {
            "exact" => {
                if dictionary.contains("relative")? || dictionary.contains("absolute")? {
                    return Err(PyValueError::new_err(
                        "exact violation ties do not accept relative or absolute controls",
                    ));
                }
                ParetoViolationTies::Exact
            }
            "relative" => ParetoViolationTies::Relative {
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
    let errors = RefCell::new(None);
    let mut vector = |point: ArrayView1<'_, f64>| {
        if errors.borrow().is_some() {
            return Err(DesignOptError::Evaluation(
                "Python callback already failed".into(),
            ));
        }
        match objective
            .call1((point.to_owned().into_pyarray(py),))
            .and_then(|value| value.extract::<RealArray1>().map(|array| array.0))
        {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let mut residuals = |point: ArrayView1<'_, f64>| {
        let result = constraints
            .as_ref()
            .expect("constraints supplied")
            .call1((point.to_owned().into_pyarray(py),))
            .and_then(|value| {
                let value = value.extract::<PyRef<'_, PyConstraintResiduals>>()?;
                Ok(value.inner.clone())
            });
        match result {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let integer_variables = integer_variables.unwrap_or_default();
    let mut nonlinear = if constraints.is_some() {
        let probe = super::constrained::width_probe(&bounds.inner, &integer_variables)?;
        let tolerances = super::constrained::tolerances_or_default(
            inequality_tolerances,
            equality_tolerances,
            probe.view(),
            &mut residuals,
        );
        if let Some(error) = errors.borrow_mut().take() {
            return Err(error);
        }
        let tolerances = tolerances.map_err(native_error)?;
        Some(NonlinearConstraints::new(&mut residuals, tolerances).map_err(native_error)?)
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
    let result = result.map_err(native_error)?;
    let item = PyDict::new(py);
    item.set_item("method", "pareto_search")?;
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
    item.set_item(
        "planned_initial_population",
        result
            .planned_initial_population
            .as_ref()
            .map(|rows| rows.to_owned().into_pyarray(py)),
    )?;
    item.set_item("success", result.success)?;
    item.set_item("status", result.status.as_str())?;
    item.set_item("solver_status", result.solver_status.as_str())?;
    item.set_item("objective_count", result.objective_count)?;
    item.set_item("counts", counts_to_python(py, &result.counts)?)?;
    item.set_item("invalid_objectives", result.invalid_objectives)?;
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
        result.violation_measure,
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
        history.append(pareto_iteration_to_python(py, record)?)?;
    }
    item.set_item("history", history)?;
    item.set_item("elapsed_seconds", result.elapsed_seconds)?;
    Ok(item)
}

/// Register complete physical-domain scalar and Pareto population workflows.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(optimize_population_domain, module)?)?;
    module.add_function(wrap_pyfunction!(pareto_search_domain, module)?)?;
    Ok(())
}
