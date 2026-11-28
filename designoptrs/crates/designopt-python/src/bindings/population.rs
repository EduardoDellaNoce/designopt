//! Expose native population variation and stopping evidence without changing search policy.

use super::{PyDesignBox, RealArray1, RealArray2, RealArrayDyn, callback_failure, native_error};
use designopt_core::Result;
use designopt_point::accounting::{EvaluationBudget, EvaluationLedger};
use designopt_point::population::*;
use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::cell::RefCell;

/// Override native shared controls, retaining each algorithm's own population-size default.
pub(super) fn population_options(
    dictionary: &Bound<'_, PyDict>,
    options: &mut PopulationOptions,
) -> PyResult<()> {
    for (key, value) in dictionary {
        let name: String = key.extract()?;
        match name.as_str() {
            "population_size" => options.population_size = super::scalars::checked_extract(&value)?,
            "max_iterations" => options.max_iterations = super::scalars::checked_extract(&value)?,
            "max_evaluations" => options.max_evaluations = super::scalars::checked_extract(&value)?,
            // Stop once a feasible ranked scalar is finite and at or below this target; None (default) disables it.
            "objective_threshold" => {
                options.objective_threshold = super::scalars::checked_extract(&value)?
            }
            "evaluation_budget" => options.evaluation_ledger = evaluation_ledger(&value)?,
            "convergence_options" => {
                options.convergence_tolerance =
                    convergence_tolerance(Some(value.cast::<PyDict>()?))?;
            }
            "population_tolerance" => {
                options.population_tolerance = super::scalars::checked_extract(&value)?
            }
            "retain_populations" => {
                options.retain_populations = super::scalars::checked_extract(&value)?
            }
            "invalid_objective" => {
                options.invalid_objective = match designopt_core::choice!(
                    value.extract::<String>()?.as_str(),
                    ["error", "positive-infinity", "reject"]
                ) {
                    Some("error") => InvalidObjectivePolicy::Error,
                    Some("positive-infinity") => InvalidObjectivePolicy::PositiveInfinity,
                    Some("reject") => InvalidObjectivePolicy::Reject,
                    _ => {
                        return Err(PyValueError::new_err(
                            "invalid_objective must be error, positive_infinity, or reject",
                        ));
                    }
                }
            }
            "sampling" => {
                options.sampling = match designopt_core::choice!(
                    value.extract::<String>()?.as_str(),
                    ["uniform", "latin-hypercube"]
                ) {
                    Some("uniform") => PopulationSampling::Uniform,
                    Some("latin-hypercube") => PopulationSampling::LatinHypercube,
                    _ => {
                        return Err(PyValueError::new_err(
                            "sampling must be uniform or latin-hypercube",
                        ));
                    }
                }
            }
            "history" => {
                for (key, value) in value.cast::<PyDict>()? {
                    let name: String = key.extract()?;
                    match name.as_str() {
                        "retain" => {
                            options.history.retain = super::scalars::checked_extract(&value)?
                        }
                        "stride" => {
                            options.history.stride = super::scalars::checked_extract(&value)?
                        }
                        "limit" => options.history.limit = super::scalars::checked_extract(&value)?,
                        "populations" => {
                            options.history.populations = super::scalars::checked_extract(&value)?
                        }
                        "algorithm_details" => {
                            options.history.algorithm_details =
                                super::scalars::checked_extract(&value)?
                        }
                        _ => {
                            return Err(PyValueError::new_err(format!(
                                "unknown population history option: {name}"
                            )));
                        }
                    }
                }
            }
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown population option: {name}"
                )));
            }
        }
    }
    Ok(())
}

/// Read the sole default convergence option. Unknown keys fail before callback work.
/// Return a finite nonnegative tolerance override, or None for the native method default.
pub(super) fn convergence_tolerance(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<Option<f64>> {
    let mut tolerance = None;
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            if key.extract::<String>()? != "tolerance" {
                return Err(PyValueError::new_err(
                    "the default convergence criterion accepts only tolerance",
                ));
            }
            let selected: f64 = super::scalars::checked_extract(&value)?;
            if !selected.is_finite() || selected < 0.0 {
                return Err(PyValueError::new_err(
                    "convergence tolerance must be finite and nonnegative",
                ));
            }
            tolerance = Some(selected);
        }
    }
    Ok(tolerance)
}

/// Construct one shared total-row ledger from a strict {total: nonnegative integer or None} mapping.
/// None disables the additional shared limit. Existing per-channel native caps still apply.
pub(super) fn evaluation_ledger(value: &Bound<'_, PyAny>) -> PyResult<Option<EvaluationLedger>> {
    if value.is_none() {
        return Ok(None);
    }
    let dictionary = value.cast::<PyDict>()?;
    let mut total = None;
    for (key, value) in dictionary {
        if key.extract::<String>()? != "total" {
            return Err(PyValueError::new_err(
                "evaluation_budget accepts only total",
            ));
        }
        total = super::scalars::checked_extract::<Option<usize>>(&value)?;
    }
    Ok(Some(EvaluationLedger::new(EvaluationBudget { total })))
}

/// Validate the separate swarm velocity collaborator and its string-keyed option payload.
pub(super) fn validate_velocity_sampling(
    method: &str,
    callback: Option<&Bound<'_, PyAny>>,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<()> {
    let method = designopt_core::choice!(method, ["particle-swarm"]).unwrap_or(method);
    if callback.is_some() && method != "particle-swarm" {
        return Err(PyValueError::new_err(
            "velocity_sampling requires particle-swarm",
        ));
    }
    if callback.is_some_and(|callback| !callback.is_callable()) {
        return Err(PyValueError::new_err("velocity_sampling must be callable"));
    }
    if let Some(options) = options {
        for (key, _) in options {
            let _: String = key.extract()?;
        }
    }
    Ok(())
}

/// Copy evaluated rows and retain None for invoked nonfinite observations.
fn population_to_python<'py>(
    py: Python<'py>,
    population: &ScalarPopulation,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("points", population.points.to_owned().into_pyarray(py))?;
    item.set_item("objectives", &population.objectives)?;
    Ok(item)
}

/// Copy mutation, personal-memory, age, or distribution data with a variant discriminator.
pub(super) fn details_to_python<'py>(
    py: Python<'py>,
    details: &PopulationDetails,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    match details {
        PopulationDetails::DifferentialEvolution {
            starting_population,
            donor_indices,
            base_vectors,
            difference_vectors,
            donors,
            trials,
            trial_evaluations,
            donor_coordinates,
            recombination_factors,
            forced_coordinates,
            accepted,
        } => {
            item.set_item("kind", "differential-evolution")?;
            item.set_item(
                "starting_population",
                starting_population.to_owned().into_pyarray(py),
            )?;
            item.set_item("donor_indices", donor_indices)?;
            item.set_item("forced_coordinates", forced_coordinates)?;
            item.set_item("base_vectors", base_vectors.to_owned().into_pyarray(py))?;
            item.set_item(
                "difference_vectors",
                difference_vectors.to_owned().into_pyarray(py),
            )?;
            item.set_item("donors", donors.to_owned().into_pyarray(py))?;
            item.set_item("trials", trials.to_owned().into_pyarray(py))?;
            item.set_item(
                "trial_evaluations",
                trial_evaluations
                    .as_ref()
                    .map(|records| super::point_records::optional_evaluations(py, records))
                    .transpose()?,
            )?;
            item.set_item(
                "donor_coordinates",
                donor_coordinates.to_owned().into_pyarray(py),
            )?;
            item.set_item(
                "recombination_factors",
                recombination_factors.to_owned().into_pyarray(py),
            )?;
            item.set_item("accepted", accepted)?;
        }
        PopulationDetails::ParticleSwarm {
            starting_population,
            velocities,
            starting_personal_best,
            starting_global_best,
            personal_best,
            improved,
        } => {
            item.set_item("kind", "particle-swarm")?;
            item.set_item(
                "starting_population",
                starting_population.to_owned().into_pyarray(py),
            )?;
            item.set_item("velocities", velocities.to_owned().into_pyarray(py))?;
            item.set_item(
                "starting_personal_best",
                starting_personal_best.to_owned().into_pyarray(py),
            )?;
            item.set_item(
                "starting_global_best",
                starting_global_best
                    .as_ref()
                    .map(|array| array.to_owned().into_pyarray(py)),
            )?;
            item.set_item("personal_best", population_to_python(py, personal_best)?)?;
            item.set_item("improved", improved)?;
        }
        PopulationDetails::Genetic {
            starting_population,
            fitness,
            parent_indices,
            offspring,
            candidates,
            crossed,
            crossover_factors,
            mutated,
            mutation_factors,
            evaluation_is_reused,
            accepted,
            ages,
        } => {
            item.set_item("kind", "genetic-algorithm")?;
            item.set_item(
                "starting_population",
                starting_population.to_owned().into_pyarray(py),
            )?;
            item.set_item("fitness", fitness)?;
            item.set_item("parent_indices", parent_indices)?;
            item.set_item("offspring", offspring.to_owned().into_pyarray(py))?;
            item.set_item("candidates", candidates.to_owned().into_pyarray(py))?;
            item.set_item("crossed", crossed)?;
            item.set_item("crossover_factors", crossover_factors)?;
            item.set_item("mutated", mutated)?;
            item.set_item("mutation_factors", mutation_factors)?;
            item.set_item("evaluation_is_reused", evaluation_is_reused)?;
            item.set_item("accepted", accepted)?;
            item.set_item("ages", ages)?;
        }
        PopulationDetails::CovarianceMatrixAdaptation {
            free_indices,
            starting_mean,
            mean,
            starting_covariance,
            covariance,
            starting_step_size,
            step_size,
            covariance_path,
            step_size_path,
            selected_indices,
            recombination_weights,
        } => {
            item.set_item("kind", "covariance-matrix-adaptation")?;
            item.set_item("free_indices", free_indices)?;
            item.set_item("starting_mean", starting_mean.to_owned().into_pyarray(py))?;
            item.set_item("mean", mean.to_owned().into_pyarray(py))?;
            item.set_item(
                "starting_covariance",
                starting_covariance.to_owned().into_pyarray(py),
            )?;
            item.set_item("covariance", covariance.to_owned().into_pyarray(py))?;
            item.set_item("starting_step_size", starting_step_size)?;
            item.set_item("step_size", step_size)?;
            item.set_item(
                "covariance_path",
                covariance_path.to_owned().into_pyarray(py),
            )?;
            item.set_item("step_size_path", step_size_path.to_owned().into_pyarray(py))?;
            item.set_item("selected_indices", selected_indices)?;
            item.set_item("recombination_weights", recombination_weights)?;
        }
    }
    Ok(item)
}

/// Copy the incumbent and optional retained current-population evidence after a completed generation.
pub(super) fn iteration_to_python<'py>(
    py: Python<'py>,
    record: &PopulationIteration,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("iteration", record.iteration)?;
    item.set_item(
        "point",
        record
            .point
            .as_ref()
            .map(|array| array.to_owned().into_pyarray(py)),
    )?;
    item.set_item("objective_value", record.objective_value)?;
    item.set_item("evaluations", record.evaluations)?;
    item.set_item("invalid_evaluations", record.invalid_evaluations)?;
    item.set_item("elapsed_seconds", record.elapsed_seconds)?;
    item.set_item(
        "population",
        record
            .population
            .as_ref()
            .map(|value| population_to_python(py, value))
            .transpose()?,
    )?;
    item.set_item(
        "details",
        record
            .details
            .as_ref()
            .map(|value| details_to_python(py, value))
            .transpose()?,
    )?;
    Ok(item)
}

/// Copy native endpoint, exact call counts, and optional histories; record the binding-owned seed.
pub(super) fn result_to_python<'py>(
    py: Python<'py>,
    result: &PopulationResult,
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
    item.set_item("status", result.status.status().as_str())?;
    item.set_item("solver_status", result.solver_status.as_str())?;
    item.set_item("success", result.success)?;
    item.set_item("qualification_available", result.qualification_available)?;
    item.set_item(
        "feasible",
        result.qualification_available.then_some(result.feasible),
    )?;
    item.set_item("counts", super::counts_to_python(py, &result.counts)?)?;
    item.set_item(
        "planned_initial_population",
        result
            .planned_initial_population
            .as_ref()
            .map(|rows| rows.to_owned().into_pyarray(py)),
    )?;
    item.set_item("n_iterations", result.n_iterations)?;
    item.set_item("evaluations", result.evaluations)?;
    item.set_item("invalid_evaluations", result.invalid_evaluations)?;
    item.set_item("elapsed_seconds", result.elapsed_seconds)?;
    item.set_item(
        "initial_rng_state",
        super::regions::to_python(py, &result.initial_rng_state)?,
    )?;
    item.set_item(
        "initial_population",
        result
            .initial_population
            .as_ref()
            .map(|value| population_to_python(py, value))
            .transpose()?,
    )?;
    item.set_item(
        "final_population",
        result
            .final_population
            .as_ref()
            .map(|value| population_to_python(py, value))
            .transpose()?,
    )?;
    let history = PyList::empty(py);
    for record in &result.history {
        history.append(iteration_to_python(py, record)?)?;
    }
    item.set_item("history", history)?;
    Ok(item)
}

/// Read native scalar-population variation controls while retaining method-specific defaults.
pub(super) fn scalar_options(
    method: &str,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<(
    DifferentialEvolutionOptions,
    ParticleSwarmOptions,
    GeneticAlgorithmOptions,
)> {
    let mut differential = DifferentialEvolutionOptions::default();
    let mut swarm = ParticleSwarmOptions::default();
    let mut genetic = GeneticAlgorithmOptions::default();
    if let Some(options) = options {
        if options
            .get_item("rank_fitness")?
            .map(|value| super::scalars::checked_extract::<bool>(&value))
            .transpose()?
            .unwrap_or(false)
            && options.contains("fitness_exponent")?
        {
            return Err(PyValueError::new_err(
                "rank_fitness=True and fitness_exponent select different fitness policies",
            ));
        }
        for (key, value) in options {
            let name: String = key.extract()?;
            match (method, name.as_str()) {
                (_, "population") => population_options(
                    value.cast::<PyDict>()?,
                    match designopt_core::choice!(
                        method,
                        ["differential-evolution", "particle-swarm"]
                    ) {
                        Some("differential-evolution") => &mut differential.population,
                        Some("particle-swarm") => &mut swarm.population,
                        _ => &mut genetic.population,
                    },
                )?,
                ("differential-evolution", "mutation_factor") => {
                    differential.mutation_factor = super::scalars::checked_extract(&value)?
                }
                ("differential-evolution", "crossover_probability") => {
                    differential.crossover_probability = super::scalars::checked_extract(&value)?
                }
                ("differential-evolution", "crossover") => {
                    differential.crossover = match designopt_core::choice!(
                        value.extract::<String>()?.as_str(),
                        ["whole-vector", "binomial"]
                    ) {
                        Some("whole-vector") => DifferentialCrossover::WholeVector,
                        Some("binomial") => DifferentialCrossover::Binomial,
                        _ => {
                            return Err(PyValueError::new_err(
                                "differential crossover must be whole_vector or binomial",
                            ));
                        }
                    }
                }
                ("particle-swarm", "inertia") => {
                    swarm.inertia = super::scalars::checked_extract(&value)?
                }
                ("particle-swarm", "cognitive") => {
                    swarm.cognitive = super::scalars::checked_extract(&value)?
                }
                ("particle-swarm", "social") => {
                    swarm.social = super::scalars::checked_extract(&value)?
                }
                ("particle-swarm", "coefficients") => {
                    swarm.coefficients = match designopt_core::choice!(
                        value.extract::<String>()?.as_str(),
                        ["fixed", "signed-uniform", "positive-uniform"]
                    ) {
                        Some("fixed") => SwarmCoefficients::Fixed,
                        Some("signed-uniform") => SwarmCoefficients::SignedUniform,
                        Some("positive-uniform") => SwarmCoefficients::PositiveUniform,
                        _ => {
                            return Err(PyValueError::new_err(
                                "coefficients must be fixed, signed_uniform, or positive_uniform",
                            ));
                        }
                    }
                }
                ("particle-swarm", "velocity_bounds") => {
                    swarm.velocity_bounds = if let Ok(dictionary) = value.cast::<PyDict>() {
                        for (key, _) in dictionary {
                            if !matches!(key.extract::<String>()?.as_str(), "lower" | "upper") {
                                return Err(PyValueError::new_err(
                                    "velocity bounds accept only lower and upper",
                                ));
                            }
                        }
                        let lower = dictionary
                            .get_item("lower")?
                            .ok_or_else(|| {
                                PyValueError::new_err("explicit velocity bounds require lower")
                            })?
                            .extract::<RealArray1>()?;
                        let upper = dictionary
                            .get_item("upper")?
                            .ok_or_else(|| {
                                PyValueError::new_err("explicit velocity bounds require upper")
                            })?
                            .extract::<RealArray1>()?;
                        VelocityBounds::Explicit {
                            lower: lower.0,
                            upper: upper.0,
                        }
                    } else {
                        let array = value.extract::<RealArrayDyn>()?;
                        match array.0.ndim() {
                            0 => VelocityBounds::Magnitude(array.0[ndarray::IxDyn(&[])]),
                            1 => VelocityBounds::PerCoordinate(
                                array.0.into_dimensionality().map_err(|_| {
                                    PyValueError::new_err("expected velocity vector")
                                })?,
                            ),
                            _ => {
                                return Err(PyValueError::new_err(
                                    "velocity_bounds must be scalar, vector, or lower/upper dictionary",
                                ));
                            }
                        }
                    };
                }
                ("genetic-algorithm", "crossover_rate") => {
                    genetic.crossover_rate = super::scalars::checked_extract(&value)?
                }
                ("genetic-algorithm", "mutation_rate") => {
                    genetic.mutation_rate = super::scalars::checked_extract(&value)?
                }
                ("genetic-algorithm", "maximum_population_age") => {
                    genetic.maximum_population_age = super::scalars::checked_extract(&value)?
                }
                ("genetic-algorithm", "reuse_equal_designs") => {
                    genetic.reuse_equal_designs = super::scalars::checked_extract(&value)?
                }
                ("genetic-algorithm", "fitness_exponent") => {
                    genetic.fitness = GeneticFitness::Normalized {
                        exponent: super::scalars::checked_extract(&value)?,
                    }
                }
                ("genetic-algorithm", "rank_fitness") => {
                    if super::scalars::checked_extract::<bool>(&value)? {
                        genetic.fitness = GeneticFitness::Rank;
                    }
                }
                ("genetic-algorithm", "tournament_size") => {
                    genetic.selection = GeneticSelection::Tournament {
                        size: super::scalars::checked_extract(&value)?,
                    }
                }
                ("genetic-algorithm", "crossover") => {
                    genetic.crossover = match designopt_core::choice!(
                        value.extract::<String>()?.as_str(),
                        ["heuristic", "arithmetic", "variable-exchange"]
                    ) {
                        Some("heuristic") => GeneticCrossover::Heuristic,
                        Some("arithmetic") => GeneticCrossover::Arithmetic,
                        Some("variable-exchange") => GeneticCrossover::VariableExchange,
                        _ => {
                            return Err(PyValueError::new_err(
                                "genetic crossover must be heuristic, arithmetic, or variable_exchange",
                            ));
                        }
                    }
                }
                ("genetic-algorithm", "gaussian_mutation_scale") => {
                    genetic.mutation = GeneticMutation::Gaussian {
                        relative_scale: super::scalars::checked_extract(&value)?,
                    }
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown {method} option: {name}"
                    )));
                }
            }
        }
    }
    Ok((differential, swarm, genetic))
}

/// Minimize a scalar over a finite-width box with one explicit native population method.
///
/// Initial rows are optional, finite, and box feasible; native sampling fills missing rows.
/// Each method preserves its own defaults. Nested population options control budgets,
/// invalid observations, sampling, and retention. Method-specific controls select variation.
/// Objective callbacks receive copied points. Progress receives copied records; True stops.
/// Return the best finite observation when available, exact counts, native termination,
/// seed provenance, and optional variation evidence. Spread convergence does not prove
/// stationarity or global optimality. Native seeds do not reproduce NumPy random draws.
/// With vectorized=True the objective receives one 2-D array of design rows per call and
/// returns a 1-D array with one value per row; complete batches then form one call.
#[pyfunction(signature = (method, objective, bounds, *, initial=None, seed=0, options=None, convergence_options=None, velocity_sampling=None, velocity_sampling_options=None, progress=None, vectorized=false))]
#[allow(
    clippy::too_many_arguments,
    reason = "Python exposes independent initialization, randomness, controls, and observation."
)]
fn optimize_population<'py>(
    py: Python<'py>,
    method: &str,
    objective: Bound<'py, PyAny>,
    bounds: &PyDesignBox,
    initial: Option<RealArray2>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] seed: u64,
    options: Option<&Bound<'py, PyDict>>,
    convergence_options: Option<&Bound<'py, PyDict>>,
    velocity_sampling: Option<Bound<'py, PyAny>>,
    velocity_sampling_options: Option<&Bound<'py, PyDict>>,
    progress: Option<Bound<'py, PyAny>>,
    vectorized: bool,
) -> PyResult<Bound<'py, PyDict>> {
    if !matches!(
        method,
        "differential-evolution" | "particle-swarm" | "genetic-algorithm"
    ) {
        return Err(PyValueError::new_err(
            "method must be differential-evolution, particle-swarm, or genetic-algorithm",
        ));
    }
    let (mut differential, mut swarm, mut genetic) = scalar_options(method, options)?;
    let tolerance = convergence_tolerance(convergence_options)?;
    if convergence_options.is_some() {
        differential.population.convergence_tolerance = tolerance;
        swarm.population.convergence_tolerance = tolerance;
        genetic.population.convergence_tolerance = tolerance;
    }
    validate_velocity_sampling(
        method,
        velocity_sampling.as_ref(),
        velocity_sampling_options,
    )?;
    let errors = RefCell::new(None);
    let mut scalar = super::point::PythonObjective {
        py,
        callable: &objective,
        errors: &errors,
        vectorized,
    };
    let mut observer = |record: &PopulationIteration| {
        let result = iteration_to_python(py, record)
            .and_then(|record| {
                progress
                    .as_ref()
                    .expect("observer is used only when supplied")
                    .call1((record,))
            })
            .and_then(|value| super::scalars::checked_extract::<bool>(&value));
        match result {
            Ok(stop) => stop,
            Err(error) => {
                let _: Result<()> = callback_failure(&errors, error);
                true
            }
        }
    };
    let callback = if progress.is_some() {
        Some(&mut observer as &mut PopulationProgressCallback<'_>)
    } else {
        None
    };
    let initial = initial.as_ref().map(|array| array.as_array());
    let mut velocity_sampler =
        |limits: &designopt_core::DesignBox, count: usize, rng: &mut dyn RngCore| {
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
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let result = match designopt_core::choice!(method, ["differential-evolution", "particle-swarm"])
    {
        Some("differential-evolution") => differential_evolution(
            &mut scalar,
            &bounds.inner,
            initial,
            &mut rng,
            &differential,
            callback,
        ),
        Some("particle-swarm") => particle_swarm_with_velocity_sampling(
            &mut scalar,
            &bounds.inner,
            initial,
            &mut rng,
            &swarm,
            if velocity_sampling.is_some() {
                Some(&mut velocity_sampler)
            } else {
                None
            },
            callback,
        ),
        _ => genetic_algorithm(
            &mut scalar,
            &bounds.inner,
            initial,
            &mut rng,
            &genetic,
            callback,
        ),
    };
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    result_to_python(py, &result.map_err(native_error)?, method, seed)
}

/// Register explicit scalar population search with native results and seeded randomness.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(optimize_population, module)?)?;
    Ok(())
}
