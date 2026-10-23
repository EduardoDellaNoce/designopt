//! Native product-family assignment, commonality, grouping, and bounded design workflows.

use super::components::region_values;
use super::dynamic_regions::finish_native;
use super::family_execution::{PyFamilySearchCache, PythonOptimizer, prepared_assignments};
use super::regions::to_python;
use super::scalars::checked_extract;
use super::{PyDesignBox, RealArray1, callback_failure, native_error};
use designopt_core::{DesignBox, Result};
use designopt_regions::CandidateRegion;
use designopt_sso::family::*;
use ndarray::ArrayView1;
use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::cell::RefCell;

/// Immutable canonical labels identifying which variants share each component design.
#[pyclass(name = "AssignmentScheme", frozen, module = "designopt_rust")]
#[derive(Clone)]
pub(super) struct PyAssignmentScheme {
    pub(super) inner: AssignmentScheme,
}
#[pymethods]
impl PyAssignmentScheme {
    /// Check restricted-growth canonical group labels; the empty assignment represents zero variants.
    #[new]
    fn new(#[pyo3(from_py_with = checked_extract)] groups: Vec<usize>) -> PyResult<Self> {
        Ok(Self {
            inner: AssignmentScheme::new(groups).map_err(native_error)?,
        })
    }
    /// Relabel arbitrary nonnegative group labels by first appearance, preserving their sharing relation.
    #[staticmethod]
    fn canonicalize(#[pyo3(from_py_with = checked_extract)] labels: Vec<usize>) -> Self {
        Self {
            inner: AssignmentScheme::canonicalize(&labels),
        }
    }
    /// Return independent canonical labels in original variant order.
    #[getter]
    fn groups(&self) -> Vec<usize> {
        self.inner.groups().to_vec()
    }
    /// Return the number of canonical shared-component groups.
    #[getter]
    fn number_of_groups(&self) -> usize {
        self.inner.number_of_groups()
    }
    /// Return original zero-based variant indices in each canonical group.
    #[getter]
    fn memberships(&self) -> Vec<Vec<usize>> {
        self.inner.memberships()
    }
}

/// Lazy native partition traversal with storage proportional to variant count and supplied restrictions.
#[pyclass(name = "AssignmentIterator", module = "designopt_rust")]
struct PyAssignmentIterator {
    inner: AssignmentIter,
}
#[pymethods]
impl PyAssignmentIterator {
    /// Return this iterator without collecting the remaining assignment space.
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }
    /// Return the next canonical partition, or stop after complete traversal.
    fn __next__(&mut self) -> Option<PyAssignmentScheme> {
        self.inner.next().map(|inner| PyAssignmentScheme { inner })
    }
}

/// Parse the explicit native lazy assignment order.
fn assignment_order(name: &str) -> PyResult<AssignmentOrder> {
    match name {
        "by_groups" => Ok(AssignmentOrder::ByGroups),
        "restricted_growth" => Ok(AssignmentOrder::RestrictedGrowth),
        _ => Err(PyValueError::new_err(
            "order must be by_groups or restricted_growth",
        )),
    }
}

/// Iterate every canonical partition, optionally restricting complete groups to supplied Boolean membership patterns.
#[pyfunction(signature = (n_variants, *, order="by_groups", allowed_patterns=None))]
fn iter_assignment_schemes(
    #[pyo3(from_py_with = checked_extract)] n_variants: usize,
    order: &str,
    #[pyo3(from_py_with = checked_extract)] allowed_patterns: Option<Vec<Vec<bool>>>,
) -> PyResult<PyAssignmentIterator> {
    let order = assignment_order(order)?;
    Ok(PyAssignmentIterator {
        inner: if let Some(patterns) = allowed_patterns {
            AssignmentIter::restricted(n_variants, &patterns, order).map_err(native_error)?
        } else {
            AssignmentIter::new(n_variants, order)
        },
    })
}

/// Collect all canonical partitions after native Bell-count and optional storage-cap checks.
#[pyfunction(signature = (n_variants, *, order="by_groups", maximum_schemes=None))]
fn assignment_schemes(
    #[pyo3(from_py_with = checked_extract)] n_variants: usize,
    order: &str,
    #[pyo3(from_py_with = checked_extract)] maximum_schemes: Option<usize>,
) -> PyResult<Vec<PyAssignmentScheme>> {
    Ok(
        all_assignment_schemes(n_variants, assignment_order(order)?, maximum_schemes)
            .map_err(native_error)?
            .into_iter()
            .map(|inner| PyAssignmentScheme { inner })
            .collect(),
    )
}

/// Copy finite immutable boxes from a Python sequence into native input geometry.
fn box_values(boxes: &Bound<'_, PyAny>) -> PyResult<Vec<DesignBox>> {
    boxes
        .try_iter()?
        .map(|value| Ok(value?.extract::<PyRef<'_, PyDesignBox>>()?.inner.clone()))
        .collect()
}

/// Copy canonical assignment wrappers or strictly checked index sequences without silently canonicalizing invalid input.
fn assignment_values(values: &Bound<'_, PyAny>) -> PyResult<Vec<AssignmentScheme>> {
    values
        .try_iter()?
        .map(|value| {
            let value = value?;
            if value.is_instance_of::<PyAssignmentScheme>() {
                Ok(value
                    .extract::<PyRef<'_, PyAssignmentScheme>>()?
                    .inner
                    .clone())
            } else {
                AssignmentScheme::new(checked_extract(&value)?).map_err(native_error)
            }
        })
        .collect()
}

/// Copy native exact grouping and replace geometry and assignments with checked immutable Python classes.
fn box_group_to_python<'py>(py: Python<'py>, value: &BoxGrouping) -> PyResult<Bound<'py, PyDict>> {
    let output = to_python(py, value)?.into_bound(py).cast_into::<PyDict>()?;
    output.set_item(
        "assignment",
        PyAssignmentScheme {
            inner: value.assignment.clone(),
        },
    )?;
    output.set_item(
        "shared_boxes",
        value
            .shared_boxes
            .iter()
            .map(|inner| PyDesignBox {
                inner: inner.clone(),
            })
            .collect::<Vec<_>>(),
    )?;
    Ok(output)
}

/// Group ordered finite intervals with the native minimum-cardinality one-dimensional stabbing algorithm.
#[pyfunction(name = "group_intervals")]
fn py_group_intervals<'py>(
    py: Python<'py>,
    #[pyo3(from_py_with = checked_extract)] intervals: Vec<[f64; 2]>,
) -> PyResult<Bound<'py, PyDict>> {
    box_group_to_python(py, &group_intervals(&intervals).map_err(native_error)?)
}

/// Greedily group boxes independently for each requested ordered coordinate component.
/// Only one-dimensional components receive a minimum-group-count certificate.
#[pyfunction(name = "group_boxes", signature = (boxes, component_indices=None))]
fn py_group_boxes<'py>(
    py: Python<'py>,
    boxes: &Bound<'_, PyAny>,
    #[pyo3(from_py_with = checked_extract)] component_indices: Option<Vec<Vec<usize>>>,
) -> PyResult<Bound<'py, PyList>> {
    let result =
        group_boxes(&box_values(boxes)?, component_indices.as_deref()).map_err(native_error)?;
    let output = PyList::empty(py);
    for value in &result {
        output.append(box_group_to_python(py, value)?)?;
    }
    Ok(output)
}

/// Evaluate a user constraint on an owned local design and copy inequality and equality residual arrays.
fn constraint_value(
    py: Python<'_>,
    callback: &Bound<'_, PyAny>,
    errors: &RefCell<Option<PyErr>>,
    design: ArrayView1<'_, f64>,
) -> Result<FamilyConstraints> {
    let value = callback
        .call1((design.to_owned().into_pyarray(py),))
        .and_then(|value| {
            let (inequalities, equalities): (RealArray1, RealArray1) = value.extract()?;
            Ok(FamilyConstraints {
                inequalities: inequalities.0.to_vec(),
                equalities: equalities.0.to_vec(),
            })
        });
    match value {
        Ok(value) => Ok(value),
        Err(error) => callback_failure(errors, error),
    }
}

/// Call a strict Boolean cancellation predicate; retain its original exception and stop native work after failure.
fn cancellation_value(callback: &Bound<'_, PyAny>, errors: &RefCell<Option<PyErr>>) -> bool {
    match callback
        .call0()
        .and_then(|value| checked_extract::<bool>(&value))
    {
        Ok(stop) => stop,
        Err(error) => {
            let _: Result<()> = callback_failure(errors, error);
            true
        }
    }
}

/// Parse ContinuousSearchOptions overrides with strict controls and unchanged omitted native defaults.
fn continuous_options(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<ContinuousSearchOptions> {
    let mut options = ContinuousSearchOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            match key.extract::<String>()?.as_str() {
                "method" => {
                    options.method = match value.extract::<String>()?.as_str() {
                        "differential_evolution" => ContinuousSearchMethod::DifferentialEvolution,
                        "coordinate_poll" => ContinuousSearchMethod::CoordinatePoll,
                        _ => return Err(PyValueError::new_err("invalid continuous search method")),
                    }
                }
                "maximum_iterations" => options.maximum_iterations = checked_extract(&value)?,
                "maximum_evaluations" => options.maximum_evaluations = checked_extract(&value)?,
                "population_per_dimension" => {
                    options.population_per_dimension = checked_extract(&value)?
                }
                "mutation_factor" => options.mutation_factor = checked_extract(&value)?,
                "crossover_probability" => options.crossover_probability = checked_extract(&value)?,
                "initial_step" => options.initial_step = checked_extract(&value)?,
                "minimum_step" => options.minimum_step = checked_extract(&value)?,
                "step_contraction" => options.step_contraction = checked_extract(&value)?,
                "stop_when_feasible" => options.stop_when_feasible = checked_extract(&value)?,
                "retain_history" => options.retain_history = checked_extract(&value)?,
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown continuous_options option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Parse CommonDesignOptions overrides with strict controls and unchanged omitted native defaults.
fn common_options(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<CommonDesignOptions> {
    let mut options = CommonDesignOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            match key.extract::<String>()?.as_str() {
                "known_designs" => {
                    options.known_designs = value
                        .try_iter()?
                        .map(|value| Ok(value?.extract::<RealArray1>()?.0))
                        .collect::<PyResult<Vec<_>>>()?
                }
                "check_existing_samples" => {
                    options.check_existing_samples = checked_extract(&value)?
                }
                "use_variant_score" => options.use_variant_score = checked_extract(&value)?,
                "equality_tolerance" => options.equality_tolerance = checked_extract(&value)?,
                "maximum_classification_cells" => {
                    options.maximum_classification_cells = checked_extract(&value)?
                }
                "search" => options.search = continuous_options(Some(value.cast::<PyDict>()?))?,
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown common_options option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Parse GroupingOptions overrides with strict controls and unchanged omitted native defaults.
fn grouping_options(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<GroupingOptions> {
    let mut options = GroupingOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            match key.extract::<String>()?.as_str() {
                "maximum_pattern_checks" => {
                    options.maximum_pattern_checks = checked_extract(&value)?
                }
                "maximum_common_design_searches" => {
                    options.maximum_common_design_searches = checked_extract(&value)?
                }
                "maximum_classification_cells" => {
                    options.maximum_classification_cells = checked_extract(&value)?
                }
                "retain_history" => options.retain_history = checked_extract(&value)?,
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown grouping_options option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Parse RandomGroupingOptions overrides with strict controls and unchanged omitted native defaults.
fn random_options(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<RandomGroupingOptions> {
    let mut options = RandomGroupingOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            match key.extract::<String>()?.as_str() {
                "number_samples" => options.number_samples = checked_extract(&value)?,
                "maximum_sampling_attempts" => {
                    options.maximum_sampling_attempts = checked_extract(&value)?
                }
                "work" => options.work = grouping_options(Some(value.cast::<PyDict>()?))?,
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown random_options option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Parse AssignmentGeneticOptions overrides with strict controls and unchanged omitted native defaults.
fn genetic_options(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<AssignmentGeneticOptions> {
    let mut options = AssignmentGeneticOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            match key.extract::<String>()?.as_str() {
                "population_size" => options.population_size = checked_extract(&value)?,
                "maximum_generations" => options.maximum_generations = checked_extract(&value)?,
                "mutation_probability" => options.mutation_probability = checked_extract(&value)?,
                "tournament_size" => options.tournament_size = checked_extract(&value)?,
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown genetic_options option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Parse FamilyOptimizationOptions overrides with strict controls and unchanged omitted native defaults.
fn family_options(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<FamilyOptimizationOptions> {
    let mut options = FamilyOptimizationOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            match key.extract::<String>()?.as_str() {
                "assignment_search" => {
                    options.assignment_search = if value
                        .extract::<String>()
                        .is_ok_and(|name| name == "exhaustive")
                    {
                        FamilyAssignmentSearch::Exhaustive
                    } else {
                        let dictionary = value.cast::<PyDict>()?;
                        if dictionary.len() != 1 {
                            return Err(PyValueError::new_err(
                                "assignment_search needs exactly genetic",
                            ));
                        }
                        let value = dictionary.get_item("genetic")?.ok_or_else(|| {
                            PyValueError::new_err("assignment_search needs exhaustive or genetic")
                        })?;
                        FamilyAssignmentSearch::Genetic(genetic_options(Some(
                            value.cast::<PyDict>()?,
                        ))?)
                    }
                }
                "maximum_assignments" => options.maximum_assignments = checked_extract(&value)?,
                "maximum_objective_evaluations" => {
                    options.maximum_objective_evaluations = checked_extract(&value)?
                }
                "maximum_classification_cells" => {
                    options.maximum_classification_cells = checked_extract(&value)?
                }
                "continuous" => {
                    options.continuous = continuous_options(Some(value.cast::<PyDict>()?))?
                }
                "common_design" => {
                    options.common_design = common_options(Some(value.cast::<PyDict>()?))?
                }
                "inequality_tolerance" => options.inequality_tolerance = checked_extract(&value)?,
                "equality_tolerance" => options.equality_tolerance = checked_extract(&value)?,
                "retain_candidates" => options.retain_candidates = checked_extract(&value)?,
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown family_options option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Preserve every native common-design signal and expose optional certified outer bounds as immutable geometry.
fn common_to_python<'py>(
    py: Python<'py>,
    value: &CommonDesignResult,
) -> PyResult<Bound<'py, PyDict>> {
    let output = to_python(py, value)?.into_bound(py).cast_into::<PyDict>()?;
    output.set_item(
        "bounds",
        value.bounds.as_ref().map(|inner| PyDesignBox {
            inner: inner.clone(),
        }),
    )?;
    Ok(output)
}

/// Preserve verified group witnesses, unresolved variants, actual native work, and optional common-design histories.
fn grouping_to_python<'py>(
    py: Python<'py>,
    value: &GroupingResult,
) -> PyResult<Bound<'py, PyDict>> {
    let output = to_python(py, value)?.into_bound(py).cast_into::<PyDict>()?;
    output.set_item(
        "assignment",
        PyAssignmentScheme {
            inner: value.assignment.clone(),
        },
    )?;
    output.set_item(
        "bounds",
        value
            .bounds
            .iter()
            .map(|inner| {
                inner.as_ref().map(|inner| PyDesignBox {
                    inner: inner.clone(),
                })
            })
            .collect::<Vec<_>>(),
    )?;
    let history = value
        .history
        .as_ref()
        .map(|values| -> PyResult<_> {
            let history = PyList::empty(py);
            for value in values {
                history.append(common_to_python(py, value)?)?;
            }
            Ok(history)
        })
        .transpose()?;
    output.set_item("history", history)?;
    Ok(output)
}

/// Seek a verified design inside every region and optional user constraints through native bounded search.
/// Search misses remain unresolved. Only certified empty outer-box intersections establish infeasibility.
#[pyfunction(name = "find_common_design", signature = (regions, *, options=None, seed=0, constraint=None, cancellation=None, optimizer=None))]
fn py_find_common_design<'py>(
    py: Python<'py>,
    regions: &Bound<'py, PyAny>,
    options: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with = checked_extract)] seed: u64,
    constraint: Option<Bound<'py, PyAny>>,
    cancellation: Option<Bound<'py, PyAny>>,
    optimizer: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let owned_regions = region_values(regions)?;
    let regions: Vec<&dyn CandidateRegion> = owned_regions
        .iter()
        .map(|value| value as &dyn CandidateRegion)
        .collect();
    let errors = RefCell::new(None);
    let mut optimizer = optimizer.map(|callback| PythonOptimizer {
        py,
        callback,
        errors: &errors,
    });
    let mut constraints = |point: ArrayView1<'_, f64>| {
        constraint_value(
            py,
            constraint.as_ref().expect("supplied constraint"),
            &errors,
            point,
        )
    };
    let mut cancel = || {
        cancellation_value(
            cancellation.as_ref().expect("supplied cancellation"),
            &errors,
        )
    };
    let result = find_common_design_with_optimizer(
        &regions,
        &common_options(options)?,
        &mut ChaCha8Rng::seed_from_u64(seed),
        if constraint.is_some() {
            Some(&mut constraints)
        } else {
            None
        },
        if cancellation.is_some() {
            Some(&mut cancel)
        } else {
            None
        },
        optimizer
            .as_mut()
            .map(|value| value as &mut dyn FamilyContinuousOptimizer),
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    common_to_python(py, &finish_native(result, &owned_regions)?)
}

/// Group native regions through explicit score, clique, or random witness-search methods.
/// Exhaustive subset scoring remains the default. Cheaper methods can return more groups or unresolved variants.
#[pyfunction(signature = (regions, *, method="exhaustive", common_options=None, options=None, seed=0, constraint=None, cancellation=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Independent search, work, and user callback policies remain explicit."
)]
fn group_regions<'py>(
    py: Python<'py>,
    regions: &Bound<'py, PyAny>,
    method: &str,
    common_options: Option<&Bound<'py, PyDict>>,
    options: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with = checked_extract)] seed: u64,
    constraint: Option<Bound<'py, PyAny>>,
    cancellation: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    if method == "random" && common_options.is_some() {
        return Err(PyValueError::new_err(
            "native random grouping uses sampling options, not common-design search options",
        ));
    }
    let owned_regions = region_values(regions)?;
    let regions: Vec<&dyn CandidateRegion> = owned_regions
        .iter()
        .map(|value| value as &dyn CandidateRegion)
        .collect();
    let errors = RefCell::new(None);
    let mut constraints = |point: ArrayView1<'_, f64>| {
        constraint_value(
            py,
            constraint.as_ref().expect("supplied constraint"),
            &errors,
            point,
        )
    };
    let mut cancel = || {
        cancellation_value(
            cancellation.as_ref().expect("supplied cancellation"),
            &errors,
        )
    };
    let constraint = if constraint.is_some() {
        Some(&mut constraints as &mut FamilyConstraint<'_>)
    } else {
        None
    };
    let cancellation = if cancellation.is_some() {
        Some(&mut cancel as &mut dyn FnMut() -> bool)
    } else {
        None
    };
    let common = self::common_options(common_options)?;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let result = match method {
        "exhaustive" | "worst_incompatible_removal" => score_compatible_groups(
            &regions,
            if method == "exhaustive" {
                ScoreGroupingMethod::Exhaustive
            } else {
                ScoreGroupingMethod::WorstIncompatibleRemoval
            },
            &common,
            &grouping_options(options)?,
            &mut rng,
            constraint,
            cancellation,
        ),
        "clique_auto"
        | "clique_repeat_search"
        | "clique_depth_level"
        | "clique_pure_backtracking" => clique_compatible_groups(
            &regions,
            match method {
                "clique_auto" => CliqueSelectionMethod::Auto,
                "clique_repeat_search" => CliqueSelectionMethod::RepeatSearch,
                "clique_depth_level" => CliqueSelectionMethod::DepthLevel,
                _ => CliqueSelectionMethod::PureBacktracking,
            },
            &common,
            &grouping_options(options)?,
            &mut rng,
            constraint,
            cancellation,
        ),
        "random" => {
            if constraint.is_some() {
                return Err(PyValueError::new_err(
                    "native random grouping does not accept user constraints",
                ));
            }
            random_compatible_groups(&regions, &random_options(options)?, &mut rng, cancellation)
        }
        _ => return Err(PyValueError::new_err("unsupported native grouping method")),
    };
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    grouping_to_python(py, &finish_native(result, &owned_regions)?)
}

/// Test requested Boolean sharing patterns with native witness searches and explicit unresolved outcomes.
/// Omitted patterns enumerate all nonempty subsets lazily. Work caps retain only tested entries.
#[pyfunction(name = "validate_component_commonality", signature = (regions, patterns=None, *, common_options=None, options=None, seed=0, constraint=None, cancellation=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Pattern, witness, work, and user callback controls have distinct contracts."
)]
fn py_component_commonality<'py>(
    py: Python<'py>,
    regions: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = checked_extract)] patterns: Option<Vec<Vec<bool>>>,
    common_options: Option<&Bound<'py, PyDict>>,
    options: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with = checked_extract)] seed: u64,
    constraint: Option<Bound<'py, PyAny>>,
    cancellation: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let owned_regions = region_values(regions)?;
    let regions: Vec<&dyn CandidateRegion> = owned_regions
        .iter()
        .map(|value| value as &dyn CandidateRegion)
        .collect();
    let errors = RefCell::new(None);
    let mut constraints = |point: ArrayView1<'_, f64>| {
        constraint_value(
            py,
            constraint.as_ref().expect("supplied constraint"),
            &errors,
            point,
        )
    };
    let mut cancel = || {
        cancellation_value(
            cancellation.as_ref().expect("supplied cancellation"),
            &errors,
        )
    };
    let result = validate_component_commonality(
        &regions,
        patterns.as_deref(),
        &self::common_options(common_options)?,
        &grouping_options(options)?,
        &mut ChaCha8Rng::seed_from_u64(seed),
        if constraint.is_some() {
            Some(&mut constraints)
        } else {
            None
        },
        if cancellation.is_some() {
            Some(&mut cancel)
        } else {
            None
        },
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    let value = finish_native(result, &owned_regions)?;
    let output = to_python(py, &value)?
        .into_bound(py)
        .cast_into::<PyDict>()?;
    let entries = PyList::empty(py);
    for entry in &value.entries {
        let item = PyDict::new(py);
        item.set_item("pattern", &entry.pattern)?;
        item.set_item("evidence", common_to_python(py, &entry.evidence)?)?;
        entries.append(item)?;
    }
    output.set_item("entries", entries)?;
    Ok(output)
}

/// Copy one processed family assignment with immutable bounds and a verified design or an explicit unresolved outcome.
fn candidate_to_python<'py>(
    py: Python<'py>,
    value: &FamilyOptimizationCandidate,
) -> PyResult<Bound<'py, PyDict>> {
    let output = to_python(py, value)?.into_bound(py).cast_into::<PyDict>()?;
    output.set_item(
        "assignment",
        PyAssignmentScheme {
            inner: value.assignment.clone(),
        },
    )?;
    output.set_item(
        "bounds",
        value.bounds.as_ref().map(|inner| PyDesignBox {
            inner: inner.clone(),
        }),
    )?;
    Ok(output)
}

/// Optimize native family assignments and bounded shared designs using verified model-free region geometry.
/// Supply exactly one of boxes or regions. Cost receives owned canonical group blocks and an immutable assignment.
/// Exhaustive assignment traversal and differential evolution remain defaults. Genetic search is explicit and can miss better sharing.
/// Return the best verified incumbent, native work counts, optional candidates, and truthful traversal/termination signals.
/// Optional generator optimizers and prepared inputs still use native membership, constraint, and work checks.
/// Persistent caches require a nonblank caller revision identifying opaque callback state; hits reuse earlier heuristic answers.
/// Complete geometry revisions are separate optional caller assertions. None never substitutes a metadata-based proof.
#[pyfunction(name = "optimize_product_family", signature = (cost, *, boxes=None, coordinates=None, regions=None, assignments=None, options=None, seed=0, constraint=None, cancellation=None, prepared_assignments=None, optimizer=None, common_optimizer=None, cache=None, problem_revision="", complete_geometry_revision=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Geometry alternatives, algorithms, budgets, and callbacks remain explicit Python keywords."
)]
fn py_optimize_family<'py>(
    py: Python<'py>,
    cost: Bound<'py, PyAny>,
    boxes: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = checked_extract)] coordinates: Option<Vec<usize>>,
    regions: Option<&Bound<'py, PyAny>>,
    assignments: Option<&Bound<'py, PyAny>>,
    options: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with = checked_extract)] seed: u64,
    constraint: Option<Bound<'py, PyAny>>,
    cancellation: Option<Bound<'py, PyAny>>,
    prepared_assignments: Option<&Bound<'py, PyAny>>,
    optimizer: Option<Bound<'py, PyAny>>,
    common_optimizer: Option<Bound<'py, PyAny>>,
    mut cache: Option<PyRefMut<'py, PyFamilySearchCache>>,
    problem_revision: &str,
    #[pyo3(from_py_with = checked_extract)] complete_geometry_revision: Option<String>,
) -> PyResult<Bound<'py, PyDict>> {
    if boxes.is_some() == regions.is_some() {
        return Err(PyValueError::new_err(
            "supply exactly one of boxes or regions",
        ));
    }
    if regions.is_some() && coordinates.is_some() {
        return Err(PyValueError::new_err("coordinates applies only to boxes"));
    }
    let boxes = boxes.map(box_values).transpose()?;
    let regions = regions.map(region_values).transpose()?;
    let coordinates = coordinates.unwrap_or_else(|| {
        boxes
            .as_ref()
            .and_then(|values| values.first())
            .map_or_else(Vec::new, |value| (0..value.dimension()).collect())
    });
    let region_refs: Vec<&dyn CandidateRegion> = regions.as_ref().map_or_else(Vec::new, |values| {
        values
            .iter()
            .map(|value| value as &dyn CandidateRegion)
            .collect()
    });
    let geometry = if let Some(boxes) = &boxes {
        FamilyGeometry::Boxes {
            boxes,
            coordinates: &coordinates,
        }
    } else {
        FamilyGeometry::Components {
            regions: &region_refs,
        }
    };
    let assignments = assignments.map(assignment_values).transpose()?;
    let prepared_assignments = self::prepared_assignments(prepared_assignments)?;
    let errors = RefCell::new(None);
    let mut optimizer = optimizer.map(|callback| PythonOptimizer {
        py,
        callback,
        errors: &errors,
    });
    let mut common_optimizer = common_optimizer.map(|callback| PythonOptimizer {
        py,
        callback,
        errors: &errors,
    });
    let mut execution = FamilyExecution {
        prepared_assignments,
        optimizer: optimizer
            .as_mut()
            .map(|value| value as &mut dyn FamilyContinuousOptimizer),
        common_optimizer: common_optimizer
            .as_mut()
            .map(|value| value as &mut dyn FamilyContinuousOptimizer),
        cache: cache.as_mut().map(|value| &mut value.inner),
        problem_revision: problem_revision.to_owned(),
        complete_geometry_revision,
    };
    let mut objective = |point: ArrayView1<'_, f64>, assignment: &AssignmentScheme| match cost
        .call1((
            point.to_owned().into_pyarray(py),
            PyAssignmentScheme {
                inner: assignment.clone(),
            },
        ))
        .and_then(|value| checked_extract::<f64>(&value))
    {
        Ok(value) => Ok(value),
        Err(error) => callback_failure(&errors, error),
    };
    let mut constraints = |point: ArrayView1<'_, f64>| {
        constraint_value(
            py,
            constraint.as_ref().expect("supplied constraint"),
            &errors,
            point,
        )
    };
    let mut cancel = || {
        cancellation_value(
            cancellation.as_ref().expect("supplied cancellation"),
            &errors,
        )
    };
    let result = optimize_product_family_with_execution(
        geometry,
        assignments.as_deref(),
        &family_options(options)?,
        &mut ChaCha8Rng::seed_from_u64(seed),
        &mut objective,
        if constraint.is_some() {
            Some(&mut constraints)
        } else {
            None
        },
        if cancellation.is_some() {
            Some(&mut cancel)
        } else {
            None
        },
        &mut execution,
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    let value = finish_native(result, regions.as_deref().unwrap_or(&[]))?;
    let output = to_python(py, &value)?
        .into_bound(py)
        .cast_into::<PyDict>()?;
    output.set_item(
        "best",
        value
            .best
            .as_ref()
            .map(|value| candidate_to_python(py, value))
            .transpose()?,
    )?;
    let candidates = value
        .candidates
        .as_ref()
        .map(|values| -> PyResult<_> {
            let output = PyList::empty(py);
            for value in values {
                output.append(candidate_to_python(py, value)?)?;
            }
            Ok(output)
        })
        .transpose()?;
    output.set_item("candidates", candidates)?;
    Ok(output)
}

/// Register canonical partitions, exact box grouping, general region witness workflows, and family optimization.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyAssignmentScheme>()?;
    module.add_class::<PyAssignmentIterator>()?;
    module.add_function(wrap_pyfunction!(iter_assignment_schemes, module)?)?;
    module.add_function(wrap_pyfunction!(assignment_schemes, module)?)?;
    module.add_function(wrap_pyfunction!(py_group_intervals, module)?)?;
    module.add_function(wrap_pyfunction!(py_group_boxes, module)?)?;
    module.add_function(wrap_pyfunction!(py_find_common_design, module)?)?;
    module.add_function(wrap_pyfunction!(group_regions, module)?)?;
    module.add_function(wrap_pyfunction!(py_component_commonality, module)?)?;
    module.add_function(wrap_pyfunction!(py_optimize_family, module)?)?;
    Ok(())
}
