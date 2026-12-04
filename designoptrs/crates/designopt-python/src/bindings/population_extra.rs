//! Bind covariance matrix adaptation, direct sampling, Pareto search, and the nondominated mask.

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

/// Read one shared population key (such as `history`) through the population option reader.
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

/// Read the `options` mapping of `covariance_matrix_adaptation`; omitted keys keep the native
/// defaults.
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

/// Read the `options` mapping of `brute_force_sampling`; omitted keys keep the native defaults.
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
                // Draw each sampling batch only when it is evaluated (default False draws all rows
                // first).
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

/// Read `hypervolume_target`: None, or a mapping with exactly `reference_point` and `target`.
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

/// Read the `hypervolume_options` mapping of `pareto_search`; omitted keys keep exact slicing on
/// one thread.
///
/// Threads run only native slicing work and hold no Python object.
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

/// Read the `options` mapping of `pareto_search`; omitted keys keep the native defaults.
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

/// Minimize a scalar objective with the covariance matrix adaptation evolution strategy (CMA-ES).
///
/// The method adapts a full covariance matrix. A small step size and spread do not certify
/// stationarity.
///
/// Parameters:
/// - `objective` (callable): takes a copied 1D point and returns a float. With `vectorized=True`,
///   it takes a 2D array with one design per row and returns a 1D array with one value per row;
///   each complete batch then forms one call.
/// - `initial_mean` (1D array of float): a finite start inside `bounds`.
/// - `bounds` (`DesignBox`): the domain.
/// - `seed` (int): the seed of an independent ChaCha8 stream. The draws do not reproduce NumPy.
///   Default 0.
/// - `options` (dict or None): the fields of the native `CovarianceMatrixAdaptationOptions`
///   (designopt-point), which documents their meanings and defaults: `max_iterations`,
///   `max_evaluations`, `population_size`, `initial_step_size`, `point_tolerance`,
///   `objective_tolerance`, and `boundary_repair` ("mirrored" or "clipped"). The shared keys
///   `history`, `invalid_objective`, `retain_populations`, and `evaluation_budget` are as in the
///   `population` mapping of `optimize_population`.
/// - `progress` (callable or None): receives a copied generation record; True stops the run.
/// - `vectorized` (bool): see `objective`. Default False.
///
/// Returns: a dictionary with the best observation, the exact counts, the status, the seed, and the
/// optional distribution history.
///
/// Raises:
/// - `ValueError`: invalid inputs or an unknown option key.
///
/// The first exception of a Python callable is raised unchanged.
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

/// Evaluate explicit or sampled designs in a box and keep the best; no population model guides the
/// draws.
///
/// Reaching the threshold completes the sampling successfully; it does not establish optimality.
///
/// Parameters:
/// - `objective` (callable): as for `covariance_matrix_adaptation`.
/// - `bounds` (`DesignBox`): the domain.
/// - `points` (2D array of float or None): finite feasible rows to evaluate; None samples rows.
///   Explicit rows count against `max_evaluations`.
/// - `seed` (int): as for `covariance_matrix_adaptation`.
/// - `options` (dict or None): the fields of the native `BruteForceOptions` (designopt-point),
///   which documents their meanings and defaults: `max_evaluations` (a hard budget), `batch_size`,
///   `lazy_sampling` (draw each batch only when it is evaluated; default False draws all rows
///   first), `objective_threshold` (not NaN), and `initial_designs`. The shared keys `history`,
///   `sampling`, `invalid_objective`, `retain_populations`, and `evaluation_budget` are as in the
///   `population` mapping of `optimize_population`.
/// - `progress` (callable or None): receives a copied batch record; True stops the run.
/// - `vectorized` (bool): as for `covariance_matrix_adaptation`.
///
/// Returns: a dictionary with the best finite observation, the status, the exact counts, the seed,
/// and the optional samples.
///
/// Raises:
/// - `ValueError`: invalid inputs or an unknown option key.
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

/// Copy evaluated multiobjective rows; a rejected observation stays None.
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

/// Copy the archive changes, the optional survivors, and the rank and crowding record of a
/// generation.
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

/// Approximate the Pareto front in a box with dominance ranks and crowding selection.
///
/// Every objective is minimized. The dominance tolerance and the archive change use raw objective
/// units. An archive stall does not prove that the front is complete; it reports `status`
/// "converged" and keeps `solver_status` "archive_stall".
///
/// Parameters:
/// - `objective` (callable): takes a copied 1D point and returns a fixed-length vector of at least
///   two floats. With `vectorized=True`, it takes a 2D array with one design per row and returns a
///   2D array with one objective row per design; each complete batch then forms one call.
/// - `bounds` (`DesignBox`): the domain.
/// - `initial` (2D array of float or None): feasible starting rows.
/// - `seed` (int): as for `covariance_matrix_adaptation`.
/// - `options` (dict or None): the fields of the native `ParetoSearchOptions` (designopt-point),
///   which documents their meanings and defaults: `population_size`, `offspring_size`,
///   `max_iterations`, `max_evaluations`, `crossover_rate`, `mutation_rate`, `mutation_scale`,
///   `max_stall_iterations`, `front_tolerance`, `archive_size_limit`, `hypervolume_target`, and
///   `hypervolume_options`, plus the shared keys `history`, `sampling`, `invalid_objective`,
///   `retain_populations`, and `evaluation_budget` of the `population` mapping of
///   `optimize_population`.
///   - `hypervolume_target`: None, or `{"reference_point": one finite value per objective,
///     "target": a positive finite float}`.
///   - `hypervolume_options`: `remove_dominated_rows`, `remove_contained_section_rows`, and
///     `dimension_sweep` (bool; default False), and `workers` (int, at least 1; default 1).
/// - `progress` (callable or None): receives a copied generation record; True stops the run.
/// - `vectorized` (bool): see `objective`. Default False.
///
/// Returns: a dictionary with `pareto_designs` and `pareto_objectives` (the finite nondominated
/// archive), `objective_count`, `status`, `solver_status`, `final_hypervolume`,
/// `hypervolume_target`, `success`, `qualification_available`, `feasible`, `counts`, the optional
/// populations, the seed, and `elapsed_seconds`.
///
/// Raises:
/// - `ValueError`: invalid inputs or an unknown option key.
/// - `RuntimeError`: an objective vector with fewer than two entries or a changing length.
///
/// The first exception of a Python callable is raised unchanged.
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

/// Return a mask of the rows that no other row dominates by more than `tolerance`; every column is
/// minimized.
///
/// `objectives` is a finite 2D array with one row per design; `tolerance` (float, finite, at least
/// 0; default 0) is in raw objective units. Returns one bool per row. Duplicate rows can both stay
/// nondominated. The test covers only the supplied rows.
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

/// Register the covariance adaptation, direct sampling, and Pareto functions.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_covariance_matrix_adaptation, module)?)?;
    module.add_function(wrap_pyfunction!(py_brute_force_sampling, module)?)?;
    module.add_function(wrap_pyfunction!(py_pareto_search, module)?)?;
    module.add_function(wrap_pyfunction!(py_nondominated_mask, module)?)?;
    Ok(())
}
