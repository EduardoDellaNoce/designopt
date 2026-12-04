//! Bind native covariance adaptation, direct sampling, and vector-objective Pareto search.

use super::{PyDesignBox, RealArray1, RealArray2, callback_failure, native_error};
use designopt_core::Result;
use designopt_point::population::*;
use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::cell::RefCell;

/// Read one shared policy through the existing strict population options boundary.
fn shared_option<'py>(
    py: Python<'py>,
    name: &str,
    value: &Bound<'py, PyAny>,
    options: &mut PopulationOptions,
) -> PyResult<()> {
    let dictionary = PyDict::new(py);
    dictionary.set_item(name, value)?;
    super::population::population_options(&dictionary, options)
}

/// Read all native covariance-adaptation controls without changing their defaults.
pub(super) fn covariance_options(
    py: Python<'_>,
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<CovarianceMatrixAdaptationOptions> {
    let mut options = CovarianceMatrixAdaptationOptions::default();
    let mut shared = PopulationOptions {
        history: options.history.clone(),
        invalid_objective: options.invalid_objective,
        retain_populations: options.retain_populations,
        ..Default::default()
    };
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match name.as_str() {
                "max_iterations" => {
                    options.max_iterations = super::scalars::checked_extract(&value)?
                }
                "max_evaluations" => {
                    options.max_evaluations = super::scalars::checked_extract(&value)?
                }
                "population_size" => {
                    options.population_size = super::scalars::checked_extract(&value)?
                }
                "initial_step_size" => {
                    options.initial_step_size = super::scalars::checked_extract(&value)?
                }
                "point_tolerance" => {
                    options.point_tolerance = super::scalars::checked_extract(&value)?
                }
                "objective_tolerance" => {
                    options.objective_tolerance = super::scalars::checked_extract(&value)?
                }
                "boundary_repair" => {
                    options.boundary_repair = match designopt_core::choice!(
                        value.extract::<String>()?.as_str(),
                        ["mirrored", "clipped"]
                    ) {
                        Some("mirrored") => CovarianceBoundaryRepair::Mirrored,
                        Some("clipped") => CovarianceBoundaryRepair::Clipped,
                        _ => {
                            return Err(PyValueError::new_err(
                                "boundary_repair must be mirrored or clipped",
                            ));
                        }
                    }
                }
                "history" | "invalid_objective" | "retain_populations" | "evaluation_budget" => {
                    shared_option(py, &name, &value, &mut shared)?
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown covariance-adaptation option: {name}"
                    )));
                }
            }
        }
    }
    options.evaluation_ledger = shared.evaluation_ledger;
    options.history = shared.history;
    options.invalid_objective = shared.invalid_objective;
    options.retain_populations = shared.retain_populations;
    Ok(options)
}

/// Read direct-sampling controls with threshold-independent square-root batch defaults.
pub(super) fn brute_options(
    py: Python<'_>,
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<BruteForceOptions> {
    let mut options = BruteForceOptions::default();
    let mut shared = PopulationOptions {
        history: options.history.clone(),
        sampling: options.sampling,
        invalid_objective: options.invalid_objective,
        retain_populations: options.retain_populations,
        ..Default::default()
    };
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match name.as_str() {
                "max_evaluations" => {
                    options.max_evaluations = super::scalars::checked_extract(&value)?
                }
                "batch_size" => options.batch_size = super::scalars::checked_extract(&value)?,
                // Draw each sampling batch only when it is evaluated (default False draws all rows first).
                "lazy_sampling" => options.lazy_sampling = super::scalars::checked_extract(&value)?,
                "objective_threshold" => {
                    options.objective_threshold = super::scalars::checked_extract(&value)?
                }
                "initial_designs" => {
                    options.initial_designs = if value.is_none() {
                        None
                    } else {
                        Some(value.extract::<RealArray2>()?.0)
                    }
                }
                "history" | "sampling" | "invalid_objective" | "retain_populations"
                | "evaluation_budget" => shared_option(py, &name, &value, &mut shared)?,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown brute-force option: {name}"
                    )));
                }
            }
        }
    }
    options.evaluation_ledger = shared.evaluation_ledger;
    options.history = shared.history;
    options.sampling = shared.sampling;
    options.invalid_objective = shared.invalid_objective;
    options.retain_populations = shared.retain_populations;
    Ok(options)
}

/// Read `None` or a dictionary with exactly `reference_point` (one finite value per objective) and a
/// positive finite `target`. The native search validates both values before its first evaluation.
fn hypervolume_target(value: &Bound<'_, PyAny>) -> PyResult<Option<HypervolumeTarget>> {
    if value.is_none() {
        return Ok(None);
    }
    let dictionary = value.cast::<PyDict>()?;
    if dictionary.len() != 2 {
        return Err(PyValueError::new_err(
            "hypervolume_target needs exactly reference_point and target",
        ));
    }
    let field = |name: &str| {
        dictionary
            .get_item(name)?
            .ok_or_else(|| PyValueError::new_err(format!("hypervolume_target needs {name}")))
    };
    Ok(Some(HypervolumeTarget {
        reference_point: field("reference_point")?.extract::<RealArray1>()?.0,
        target: super::scalars::checked_extract(&field("target")?)?,
    }))
}

/// Read the optional hypervolume controls of a Pareto search from a dictionary.
///
/// Keys: `remove_dominated_rows`, `remove_contained_section_rows`, and `dimension_sweep` (Booleans,
/// default false), and `workers` (an integer, at least one, default one). Omitted keys keep the
/// exact slicing on one thread. Threads run only native slicing work and hold no Python object.
fn hypervolume_options(dictionary: &Bound<'_, PyDict>) -> PyResult<HypervolumeOptions> {
    let mut options = HypervolumeOptions::default();
    for (key, value) in dictionary {
        let name: String = key.extract()?;
        match name.as_str() {
            "remove_dominated_rows" => {
                options.remove_dominated_rows = super::scalars::checked_extract(&value)?
            }
            "remove_contained_section_rows" => {
                options.remove_contained_section_rows = super::scalars::checked_extract(&value)?
            }
            "dimension_sweep" => options.dimension_sweep = super::scalars::checked_extract(&value)?,
            "workers" => {
                options.workers =
                    super::distance::worker_count(super::scalars::checked_extract(&value)?)?
            }
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown hypervolume option: {name}"
                )));
            }
        }
    }
    Ok(options)
}

/// Copy a hypervolume target to a dictionary, or `None` without a target.
pub(super) fn hypervolume_target_to_python<'py>(
    py: Python<'py>,
    target: Option<&HypervolumeTarget>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    target
        .map(|target| {
            let item = PyDict::new(py);
            item.set_item(
                "reference_point",
                target.reference_point.to_owned().into_pyarray(py),
            )?;
            item.set_item("target", target.target)?;
            Ok(item)
        })
        .transpose()
}

/// Read native Pareto selection, variation, archive, budget, sampling, and retention controls.
pub(super) fn pareto_options(
    py: Python<'_>,
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<ParetoSearchOptions> {
    let mut options = ParetoSearchOptions::default();
    let mut shared = PopulationOptions {
        history: options.history.clone(),
        sampling: options.sampling,
        invalid_objective: options.invalid_objective,
        retain_populations: options.retain_populations,
        ..Default::default()
    };
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match name.as_str() {
                "population_size" => {
                    options.population_size = super::scalars::checked_extract(&value)?
                }
                "offspring_size" => {
                    options.offspring_size = super::scalars::checked_extract(&value)?
                }
                "max_iterations" => {
                    options.max_iterations = super::scalars::checked_extract(&value)?
                }
                "max_evaluations" => {
                    options.max_evaluations = super::scalars::checked_extract(&value)?
                }
                "crossover_rate" => {
                    options.crossover_rate = super::scalars::checked_extract(&value)?
                }
                "mutation_rate" => options.mutation_rate = super::scalars::checked_extract(&value)?,
                "mutation_scale" => {
                    options.mutation_scale = super::scalars::checked_extract(&value)?
                }
                "max_stall_iterations" => {
                    options.max_stall_iterations = super::scalars::checked_extract(&value)?
                }
                "front_tolerance" => {
                    options.front_tolerance = super::scalars::checked_extract(&value)?
                }
                "archive_size_limit" => {
                    options.archive_size_limit = super::scalars::checked_extract(&value)?
                }
                "hypervolume_target" => options.hypervolume_target = hypervolume_target(&value)?,
                "hypervolume_options" => {
                    options.hypervolume_options = hypervolume_options(value.cast::<PyDict>()?)?
                }
                "history" | "sampling" | "invalid_objective" | "retain_populations"
                | "evaluation_budget" => shared_option(py, &name, &value, &mut shared)?,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown Pareto option: {name}"
                    )));
                }
            }
        }
    }
    options.evaluation_ledger = shared.evaluation_ledger;
    options.history = shared.history;
    options.sampling = shared.sampling;
    options.invalid_objective = shared.invalid_objective;
    options.retain_populations = shared.retain_populations;
    Ok(options)
}

/// Minimize a finite scalar with native full-covariance matrix adaptation evolution strategy.
///
/// Initial_mean is a finite box-feasible vector. Objective receives owned vectors
/// and returns real scalars. Options configure positive-weight recombination,
/// mirrored or clipped repair, native budgets, convergence tests, and diagnostics.
/// Progress receives copied generation records and returns a Boolean stop request.
/// Return the best verified observation, exact counts, native status, seed, and
/// optional distribution history. Small sampling scale and spread do not certify
/// stationarity. Native random seeds do not reproduce NumPy random draws.
/// With vectorized=True the objective receives one 2-D array of design rows per call and
/// returns a 1-D array with one value per row; complete batches then form one call.
#[pyfunction(name = "covariance_matrix_adaptation", signature = (objective, initial_mean, bounds, *, seed=0, options=None, progress=None, vectorized=false))]
#[allow(
    clippy::too_many_arguments,
    reason = "Python exposes the objective, its row form, controls, and observation separately."
)]
fn py_covariance_matrix_adaptation<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    initial_mean: RealArray1,
    bounds: &PyDesignBox,
    #[pyo3(from_py_with = super::scalars::checked_extract)] seed: u64,
    options: Option<&Bound<'py, PyDict>>,
    progress: Option<Bound<'py, PyAny>>,
    vectorized: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let options = covariance_options(py, options)?;
    let errors = RefCell::new(None);
    let mut scalar = super::point::PythonObjective {
        py,
        callable: &objective,
        errors: &errors,
        vectorized,
    };
    let mut observer = |record: &PopulationIteration| {
        let observed = super::population::iteration_to_python(py, record)
            .and_then(|record| {
                progress
                    .as_ref()
                    .expect("observer supplied")
                    .call1((record,))
            })
            .and_then(|value| super::scalars::checked_extract::<bool>(&value));
        match observed {
            Ok(stop) => stop,
            Err(error) => {
                let _: Result<()> = callback_failure(&errors, error);
                true
            }
        }
    };
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let result = covariance_matrix_adaptation(
        &mut scalar,
        &bounds.inner,
        initial_mean.as_array(),
        &mut rng,
        &options,
        if progress.is_some() {
            Some(&mut observer)
        } else {
            None
        },
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    super::population::result_to_python(
        py,
        &result.map_err(native_error)?,
        "covariance-matrix-adaptation",
        seed,
    )
}

/// Compare explicit or natively sampled finite box rows without a population-update model.
///
/// Objective receives owned vectors. Optional points are finite feasible rows.
/// Omitted points select native sampling. Options set a hard evaluation budget,
/// batch size, optional non-NaN threshold, rejection policy, and diagnostics.
/// Progress receives copied batch records and returns a Boolean stop request.
/// Return the best finite observation, native status, exact counts, seed, and
/// optional samples. Explicit rows cannot bypass the hard budget. A threshold
/// hit is successful sampling completion; it does not establish optimality.
/// With vectorized=True the objective receives one 2-D array of design rows per call and
/// returns a 1-D array with one value per row; complete batches then form one call.
#[pyfunction(name = "brute_force_sampling", signature = (objective, bounds, *, points=None, seed=0, options=None, progress=None, vectorized=false))]
#[allow(
    clippy::too_many_arguments,
    reason = "Python exposes the objective, its row form, controls, and observation separately."
)]
fn py_brute_force_sampling<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    bounds: &PyDesignBox,
    points: Option<RealArray2>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] seed: u64,
    options: Option<&Bound<'py, PyDict>>,
    progress: Option<Bound<'py, PyAny>>,
    vectorized: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let options = brute_options(py, options)?;
    let errors = RefCell::new(None);
    let mut scalar = super::point::PythonObjective {
        py,
        callable: &objective,
        errors: &errors,
        vectorized,
    };
    let mut observer = |record: &PopulationIteration| {
        let observed = super::population::iteration_to_python(py, record)
            .and_then(|record| {
                progress
                    .as_ref()
                    .expect("observer supplied")
                    .call1((record,))
            })
            .and_then(|value| super::scalars::checked_extract::<bool>(&value));
        match observed {
            Ok(stop) => stop,
            Err(error) => {
                let _: Result<()> = callback_failure(&errors, error);
                true
            }
        }
    };
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let result = brute_force_sampling(
        &mut scalar,
        &bounds.inner,
        points.as_ref().map(|array| array.as_array()),
        &mut rng,
        &options,
        if progress.is_some() {
            Some(&mut observer)
        } else {
            None
        },
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    super::population::result_to_python(py, &result.map_err(native_error)?, "sampling", seed)
}

/// Copy evaluated multiobjective rows, retaining None for invoked rejected vector observations.
fn multi_population_to_python<'py>(
    py: Python<'py>,
    population: &MultiobjectivePopulation,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("points", population.points.to_owned().into_pyarray(py))?;
    let objectives = PyList::empty(py);
    for value in &population.objectives {
        objectives.append(
            value
                .as_ref()
                .map(|array| array.to_owned().into_pyarray(py)),
        )?;
    }
    item.set_item("objectives", objectives)?;
    Ok(item)
}

/// Copy archive changes, optional survivor observations, and rank/crowding selection evidence.
fn pareto_iteration_to_python<'py>(
    py: Python<'py>,
    record: &ParetoIteration,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("iteration", record.iteration)?;
    item.set_item("evaluations", record.evaluations)?;
    item.set_item("invalid_evaluations", record.invalid_evaluations)?;
    item.set_item("front_change", record.front_change)?;
    item.set_item("stall_iterations", record.stall_iterations)?;
    item.set_item("hypervolume", record.hypervolume)?;
    item.set_item(
        "pareto_designs",
        record
            .pareto_designs
            .as_ref()
            .map(|array| array.to_owned().into_pyarray(py)),
    )?;
    item.set_item(
        "pareto_objectives",
        record
            .pareto_objectives
            .as_ref()
            .map(|array| array.to_owned().into_pyarray(py)),
    )?;
    item.set_item(
        "population",
        record
            .population
            .as_ref()
            .map(|value| multi_population_to_python(py, value))
            .transpose()?,
    )?;
    item.set_item(
        "offspring",
        record
            .offspring
            .as_ref()
            .map(|value| multi_population_to_python(py, value))
            .transpose()?,
    )?;
    item.set_item("selection_ranks", &record.selection_ranks)?;
    item.set_item("selection_crowding", &record.selection_crowding)?;
    item.set_item("elapsed_seconds", record.elapsed_seconds)?;
    Ok(item)
}

/// Approximate a finite-box Pareto front with native dominance ranks and crowding selection.
///
/// Objective receives an owned point and returns a fixed vector of at least two
/// minimized real objectives. Options configure variation, archive tolerance/cap,
/// sampling, hard budget, and diagnostics. Optional initial rows are feasible.
/// Progress receives copied generation records and returns a Boolean stop request.
/// Return finite nondominated archive rows, optional populations, exact counts,
/// status, seed, and elapsed seconds. Archive stall does not prove front completeness.
/// An archive stall reports `status` `converged` and keeps `solver_status` `archive_stall`.
/// Dominance tolerance and archive change use raw objective units.
/// With vectorized=True the objective receives one 2-D array of design rows per call and
/// returns a 2-D array with one objective row per design; complete batches then form one call.
#[pyfunction(name = "pareto_search", signature = (objective, bounds, *, initial=None, seed=0, options=None, progress=None, vectorized=false))]
#[allow(
    clippy::too_many_arguments,
    reason = "Python exposes the objective, its row form, controls, and observation separately."
)]
fn py_pareto_search<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    bounds: &PyDesignBox,
    initial: Option<RealArray2>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] seed: u64,
    options: Option<&Bound<'py, PyDict>>,
    progress: Option<Bound<'py, PyAny>>,
    vectorized: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let options = pareto_options(py, options)?;
    let errors = RefCell::new(None);
    let mut vector = super::point::PythonMultiObjective {
        py,
        callable: &objective,
        errors: &errors,
        vectorized,
    };
    let mut observer = |record: &ParetoIteration| {
        let observed = pareto_iteration_to_python(py, record)
            .and_then(|record| {
                progress
                    .as_ref()
                    .expect("observer supplied")
                    .call1((record,))
            })
            .and_then(|value| super::scalars::checked_extract::<bool>(&value));
        match observed {
            Ok(stop) => stop,
            Err(error) => {
                let _: Result<()> = callback_failure(&errors, error);
                true
            }
        }
    };
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let result = pareto_search(
        &mut vector,
        &bounds.inner,
        initial.as_ref().map(|array| array.as_array()),
        &mut rng,
        &options,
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
    // Read the public status before the archive arrays move into Python.
    let status = result.public_status();
    let item = PyDict::new(py);
    item.set_item("method", "pareto-search")?;
    item.set_item("seed", seed)?;
    item.set_item("random_algorithm", "ChaCha8Rng (rand_chacha 0.9)")?;
    item.set_item("pareto_designs", result.pareto_designs.into_pyarray(py))?;
    item.set_item(
        "pareto_objectives",
        result.pareto_objectives.into_pyarray(py),
    )?;
    item.set_item("objective_count", result.objective_count)?;
    item.set_item("status", status.as_str())?;
    item.set_item("solver_status", result.solver_status.as_str())?;
    item.set_item("final_hypervolume", result.final_hypervolume)?;
    item.set_item(
        "hypervolume_target",
        hypervolume_target_to_python(py, result.hypervolume_target.as_ref())?,
    )?;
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
            .map(|value| multi_population_to_python(py, value))
            .transpose()?,
    )?;
    item.set_item(
        "final_population",
        result
            .final_population
            .as_ref()
            .map(|value| multi_population_to_python(py, value))
            .transpose()?,
    )?;
    let history = PyList::empty(py);
    for record in &result.history {
        history.append(pareto_iteration_to_python(py, record)?)?;
    }
    item.set_item("history", history)?;
    Ok(item)
}

/// Mark finite objective rows not significantly dominated by another row, minimizing every column.
///
/// Objectives is a finite sample-major matrix. Tolerance is finite and
/// nonnegative in raw objective units. Return one Boolean label per row.
/// Duplicate rows can both remain nondominated. This checks only supplied rows.
#[pyfunction(name = "nondominated_mask", signature = (objectives, tolerance=0.0))]
fn py_nondominated_mask<'py>(
    py: Python<'py>,
    objectives: RealArray2,
    #[pyo3(from_py_with = super::scalars::checked_extract)] tolerance: f64,
) -> PyResult<Bound<'py, numpy::PyArray1<bool>>> {
    Ok(nondominated_mask(objectives.as_array(), tolerance)
        .map_err(native_error)?
        .into_pyarray(py))
}

/// Register complete native scalar and vector population workflows.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_covariance_matrix_adaptation, module)?)?;
    module.add_function(wrap_pyfunction!(py_brute_force_sampling, module)?)?;
    module.add_function(wrap_pyfunction!(py_pareto_search, module)?)?;
    module.add_function(wrap_pyfunction!(py_nondominated_mask, module)?)?;
    Ok(())
}
