//! Bind the scalar population methods: differential evolution, particle swarm, and the genetic
//! algorithm.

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

/// Override the shared population options; `optimize_population` documents the keys.
///
/// An omitted key keeps the default of the method, including its own population size.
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
            // None (default) disables the objective threshold.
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
                const POLICIES: &[&str] = &["error", "positive-infinity", "reject"];
                let given = value.extract::<String>()?;
                options.invalid_objective = match designopt_core::choice!(given.as_str(), POLICIES)
                {
                    Some("error") => InvalidObjectivePolicy::Error,
                    Some("positive-infinity") => InvalidObjectivePolicy::PositiveInfinity,
                    Some("reject") => InvalidObjectivePolicy::Reject,
                    _ => {
                        return Err(PyValueError::new_err(
                            designopt_core::choice_names::unknown_choice(
                                "invalid_objective",
                                &given,
                                POLICIES,
                            ),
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

/// Read the default convergence mapping, which accepts only `tolerance`.
///
/// Returns the finite nonnegative tolerance, or None for the method default. An unknown key raises
/// `ValueError` before any callback runs.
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

/// Build the shared row ledger of an `evaluation_budget` mapping `{total: int or None}`.
///
/// None as the value, or a None total, adds no shared limit. The per-channel caps of the method
/// still apply.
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

/// Check the swarm `velocity_sampling` callable and the keys of its option mapping.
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

/// Copy evaluated rows; an observed nonfinite value stays None.
fn population_to_python<'py>(
    py: Python<'py>,
    population: &ScalarPopulation,
) -> PyResult<Bound<'py, PyDict>> {
    super::point_records::record(py, population, &[])
}

/// Copy the mutation, personal-memory, age, or distribution record, tagged with its variant.
pub(super) fn details_to_python<'py>(
    py: Python<'py>,
    details: &PopulationDetails,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    match details {
        PopulationDetails::ControlledRandomSearch(record) => {
            let detail = super::controlled_random_search::details(py, record)?;
            detail.set_item("kind", "controlled-random-search")?;
            return Ok(detail);
        }
        PopulationDetails::Esch(record) => {
            let detail = super::point_records::record(py, record.as_ref(), &[])?;
            detail.set_item("kind", "esch")?;
            return Ok(detail);
        }
        PopulationDetails::StochasticRankingEvolutionStrategy(record) => {
            let detail = super::stochastic_ranking_evolution_strategy::details(py, record)?;
            detail.set_item("kind", "stochastic-ranking-evolution-strategy")?;
            return Ok(detail);
        }
        PopulationDetails::NaturalEvolutionStrategy(record) => {
            let detail = super::natural_evolution_strategy::details(py, record)?;
            detail.set_item("kind", "natural-evolution-strategy")?;
            return Ok(detail);
        }
        PopulationDetails::ArtificialBeeColony(record) => {
            let detail = super::artificial_bee_colony::details(py, record)?;
            detail.set_item("kind", "artificial-bee-colony")?;
            return Ok(detail);
        }
        PopulationDetails::AntColony(record) => {
            let detail = super::ant_colony::details(py, record)?;
            detail.set_item("kind", "ant-colony")?;
            return Ok(detail);
        }
        PopulationDetails::DifferentialEvolution {
            starting_population,
            donor_indices,
            strategy_indices,
            starting_best_index,
            adaptation,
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
            item.set_item(
                "donor_indices",
                donor_indices
                    .rows()
                    .into_iter()
                    .map(|row| row.to_vec())
                    .collect::<Vec<_>>(),
            )?;
            item.set_item("strategy_indices", strategy_indices)?;
            item.set_item("starting_best_index", starting_best_index)?;
            item.set_item(
                "adaptation",
                adaptation
                    .as_deref()
                    .map(|record| super::point_records::record(py, record, &[]))
                    .transpose()?,
            )?;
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

/// Copy the incumbent and the optional current population after a completed generation.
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

/// Copy the CMA-ES summaries for both scalar and domain searches.
pub(super) fn restart_summaries<'py>(
    py: Python<'py>,
    runs: &[CovarianceMatrixAdaptationRun],
) -> PyResult<Bound<'py, PyList>> {
    let rows = PyList::empty(py);
    for run in runs {
        let item = PyDict::new(py);
        item.set_item("regime", run.regime.as_str())?;
        item.set_item("population_size", run.population_size)?;
        item.set_item("initial_step_size", run.initial_step_size)?;
        item.set_item("status", run.status.as_str())?;
        item.set_item("best_value", run.best_value)?;
        item.set_item("evaluations", run.evaluations)?;
        item.set_item("n_iterations", run.n_iterations)?;
        rows.append(item)?;
    }
    Ok(rows)
}

/// Copy the native result, with the exact call counts, the optional histories, and the seed.
pub(super) fn result_to_python<'py>(
    py: Python<'py>,
    result: &PopulationResult,
    method: &str,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item(
        "restart_summaries",
        restart_summaries(py, &result.restart_summaries)?,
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

/// Read the differential evolution control shared by scalar and constrained solvers.
pub(super) fn differential_control(
    value: &Bound<'_, PyAny>,
) -> PyResult<DifferentialEvolutionControl> {
    let name = value.extract::<String>()?;
    DifferentialEvolutionControl::from_name(&name).ok_or_else(|| {
        PyValueError::new_err(designopt_core::choice_names::unknown_choice(
            "control",
            &name,
            &DifferentialEvolutionControl::ALL.map(DifferentialEvolutionControl::as_str),
        ))
    })
}

/// Read the `options` mapping of `optimize_population`; omitted keys keep the defaults of the
/// method.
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
        if options.contains("mutation")? && options.contains("gaussian_mutation_scale")? {
            return Err(PyValueError::new_err(
                "mutation and gaussian_mutation_scale select different mutation policies",
            ));
        }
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
                ("differential-evolution", "control") => {
                    differential.control = differential_control(&value)?
                }
                ("differential-evolution", "learning_period") => {
                    differential.learning_period = super::scalars::checked_extract(&value)?
                }
                ("differential-evolution", "retain_adaptation") => {
                    differential.retain_adaptation = super::scalars::checked_extract(&value)?
                }
                ("differential-evolution", "crossover_probability") => {
                    differential.crossover_probability = super::scalars::checked_extract(&value)?
                }
                ("differential-evolution", "crossover") => {
                    const CROSSOVERS: &[&str] = &["whole-vector", "binomial"];
                    let given = value.extract::<String>()?;
                    differential.crossover =
                        match designopt_core::choice!(given.as_str(), CROSSOVERS) {
                            Some("whole-vector") => DifferentialCrossover::WholeVector,
                            Some("binomial") => DifferentialCrossover::Binomial,
                            _ => {
                                return Err(PyValueError::new_err(
                                    designopt_core::choice_names::unknown_choice(
                                        "differential crossover",
                                        &given,
                                        CROSSOVERS,
                                    ),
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
                        ["heuristic", "arithmetic", "variable-exchange", "laplace"]
                    ) {
                        Some("heuristic") => GeneticCrossover::Heuristic,
                        Some("arithmetic") => GeneticCrossover::Arithmetic,
                        Some("variable-exchange") => GeneticCrossover::VariableExchange,
                        Some("laplace") => {
                            GeneticCrossover::Laplace(LaplaceCrossoverOptions::default())
                        }
                        _ => {
                            return Err(PyValueError::new_err(
                                "genetic crossover must be heuristic, arithmetic, variable-exchange or laplace",
                            ));
                        }
                    }
                }
                ("genetic-algorithm", "mutation") => {
                    genetic.mutation = match designopt_core::choice!(
                        value.extract::<String>()?.as_str(),
                        ["uniform", "power"]
                    ) {
                        Some("uniform") => GeneticMutation::UniformCoordinate,
                        Some("power") => GeneticMutation::Power(PowerMutationOptions::default()),
                        _ => {
                            return Err(PyValueError::new_err("mutation must be uniform or power"));
                        }
                    };
                }
                // Read operator parameters after the choices, independent of dictionary order.
                ("genetic-algorithm", "crossover_options" | "mutation_options") => {}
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
        if let Some(parameters) = options.get_item("crossover_options")? {
            let GeneticCrossover::Laplace(settings) = &mut genetic.crossover else {
                return Err(PyValueError::new_err(
                    "crossover_options requires laplace crossover",
                ));
            };
            for (key, value) in parameters.cast::<PyDict>()? {
                let name: String = key.extract()?;
                match name.as_str() {
                    "location" => settings.location = super::scalars::checked_extract(&value)?,
                    "scale" => settings.scale = super::scalars::checked_extract(&value)?,
                    "integer_scale" => {
                        settings.integer_scale = super::scalars::checked_extract(&value)?
                    }
                    _ => {
                        return Err(PyValueError::new_err(format!(
                            "unknown crossover_options key: {name}"
                        )));
                    }
                }
            }
        }
        if let Some(parameters) = options.get_item("mutation_options")? {
            let GeneticMutation::Power(settings) = &mut genetic.mutation else {
                return Err(PyValueError::new_err(
                    "mutation_options requires power mutation",
                ));
            };
            for (key, value) in parameters.cast::<PyDict>()? {
                let name: String = key.extract()?;
                match name.as_str() {
                    "exponent" => settings.exponent = super::scalars::checked_extract(&value)?,
                    "integer_exponent" => {
                        settings.integer_exponent = super::scalars::checked_extract(&value)?
                    }
                    _ => {
                        return Err(PyValueError::new_err(format!(
                            "unknown mutation_options key: {name}"
                        )));
                    }
                }
            }
        }
    }
    Ok((differential, swarm, genetic))
}

/// Minimize a scalar objective over a box with one population method.
///
/// The result is the best finite observation. A converged population spread does not prove
/// stationarity or global optimality.
///
/// Parameters:
/// - `method` (str): "differential-evolution", "particle-swarm", or "genetic-algorithm".
/// - `objective` (callable): takes a copied 1D point and returns a float. With `vectorized=True`,
///   it takes a 2D array with one design per row and returns a 1D array with one value per row;
///   each complete batch then forms one call.
/// - `bounds` (`DesignBox`): a box with finite widths.
/// - `initial` (2D array of float or None): finite starting rows inside the box; sampling fills the
///   missing rows.
/// - `seed` (int): the seed of an independent ChaCha8 stream. The draws do not reproduce NumPy.
///   Default 0.
/// - `options` (dict or None): the controls of the method, with the field names of the native
///   option types (designopt-point), which document their meanings and defaults. An omitted key
///   keeps the default of the method.
///   - "differential-evolution": `mutation_factor`, `crossover_probability`, and `crossover`
///     ("whole-vector" or "binomial"). `control` selects fixed parameters ("fixed", default)
///     or adaptive binomial trials ("jde" or "sade"). Only SaDE permits a custom
///     `learning_period` (positive, default 50). It requires six or more members and default
///     mutation and crossover parameters. Set `retain_adaptation` to keep trial controls
///     and learning diagnostics with algorithm details.
///   - "particle-swarm": `inertia`, `cognitive`, `social`, `coefficients` ("fixed",
///     "signed-uniform", or "positive-uniform"), and `velocity_bounds` (a scalar magnitude, one
///     value per coordinate, or `{"lower": ..., "upper": ...}`).
///   - "genetic-algorithm": `crossover_rate`, `mutation_rate`, `maximum_population_age`,
///     `reuse_equal_designs`, `fitness_exponent` or `rank_fitness=True` (not both),
///     `tournament_size`, `crossover` ("heuristic", "arithmetic", "variable-exchange" or "laplace"),
///     `mutation` ("uniform" or "power") or `gaussian_mutation_scale`.
///     Laplace `crossover_options` accepts location, scale and integer_scale.
///     Power `mutation_options` accepts exponent and integer_exponent.
///   - `population` (every method): a mapping with `population_size`, `max_iterations`,
///     `max_evaluations`, `objective_threshold` (stop when a feasible ranked value is finite and at
///     or below it; None disables it), `evaluation_budget` (`{"total": int or None}`, a shared row
///     limit), `convergence_options` (`{"tolerance": float}`), `population_tolerance`,
///     `retain_populations`, `invalid_objective` ("error", "positive-infinity", or "reject"),
///     `sampling` ("uniform" or "latin-hypercube"), and `history` (a mapping with `retain`,
///     `stride`, `limit`, `populations`, and `algorithm_details`).
/// - `convergence_options` (dict or None): `{"tolerance": float}`, a finite nonnegative tolerance
///   of the default convergence rule. It replaces the tolerance of `options["population"]`.
/// - `velocity_sampling` (callable or None): particle swarm only. It is called as
///   `velocity_sampling(lower, upper, count, seed, velocity_sampling_options)`, with the velocity
///   limits, the particle count, and an int drawn from the run stream. It returns finite initial
///   velocities, one row per particle, inside the limits. A run with zero iterations does not call
///   it.
/// - `velocity_sampling_options` (dict or None): passed unchanged to `velocity_sampling`.
/// - `progress` (callable or None): receives a copied iteration record after each generation; True
///   stops the run.
/// - `vectorized` (bool): see `objective`. Default False.
///
/// Returns: a dictionary with the fields of the native `PopulationResult` (designopt-point), which
/// documents the status meanings: `point` (None without a finite observation), `objective_value`,
/// `status`, `solver_status`, `success`, `qualification_available`, `feasible` (None when no
/// qualification is available), `counts`, `planned_initial_population`, `n_iterations`,
/// `evaluations`, `invalid_evaluations`, `elapsed_seconds`, `initial_rng_state`,
/// `initial_population` and `final_population` (None unless retained), and `history`. It also
/// records `method`, `seed`, and `random_algorithm`.
///
/// Raises:
/// - `ValueError`: an unknown method or option key, conflicting options, or invalid input.
///
/// The first exception of a Python callable is raised unchanged.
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

/// Register `optimize_population`.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(optimize_population, module)?)?;
    Ok(())
}
