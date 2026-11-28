//! Native product-family assignment, commonality, grouping, and bounded design workflows.

use super::components::region_values;
use super::dynamic_regions::finish_native;
use super::family_execution::{PythonMetaheuristic, PythonOptimizer, prepared_assignments};
use super::regions::to_python;
use super::scalars::checked_extract;
use super::{PyDesignBox, RealArray1, RealArray2, callback_failure, native_error};
use designopt_core::{DesignBox, Result};
use designopt_regions::CandidateRegion;
use designopt_sso::family::*;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::cell::RefCell;
use std::collections::HashMap;

/// Immutable canonical labels identifying which variants share each component design.
#[pyclass(name = "AssignmentScheme", frozen, module = "designoptrs")]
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
#[pyclass(name = "AssignmentIterator", module = "designoptrs")]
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
    match designopt_core::choice!(name, ["by-groups", "restricted-growth"]) {
        Some("by-groups") => Ok(AssignmentOrder::ByGroups),
        Some("restricted-growth") => Ok(AssignmentOrder::RestrictedGrowth),
        _ => Err(PyValueError::new_err(
            "order must be by-groups or restricted-growth",
        )),
    }
}

/// Iterate every canonical partition, optionally restricting complete groups to supplied Boolean membership patterns.
#[pyfunction(signature = (n_variants, *, order="by-groups", allowed_patterns=None))]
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

/// Collect all canonical partitions without an item-count cap. Use the lazy iterator for a prefix.
#[pyfunction(signature = (n_variants, *, order="by-groups"))]
fn assignment_schemes(
    #[pyo3(from_py_with = checked_extract)] n_variants: usize,
    order: &str,
) -> PyResult<Vec<PyAssignmentScheme>> {
    Ok(all_assignment_schemes(n_variants, assignment_order(order)?)
        .map_err(native_error)?
        .into_iter()
        .map(|inner| PyAssignmentScheme { inner })
        .collect())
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

/// Canonical names of `continuous search method`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const CONTINUOUS_SEARCH_METHOD_NAMES: &[&str] = &[
    "sequential-quadratic-programming",
    "differential-evolution",
    "coordinate-poll",
];

/// Parse ContinuousSearchOptions overrides with strict controls and unchanged omitted native defaults.
fn continuous_options(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<ContinuousSearchOptions> {
    let mut options = ContinuousSearchOptions {
        method: ContinuousSearchMethod::SequentialQuadraticProgramming,
        ..Default::default()
    };
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            match key.extract::<String>()?.as_str() {
                "method" => {
                    options.method = match designopt_core::choice!(
                        value.extract::<String>()?.as_str(),
                        CONTINUOUS_SEARCH_METHOD_NAMES
                    ) {
                        Some("sequential-quadratic-programming") => {
                            ContinuousSearchMethod::SequentialQuadraticProgramming
                        }
                        Some("differential-evolution") => {
                            ContinuousSearchMethod::DifferentialEvolution
                        }
                        Some("coordinate-poll") => ContinuousSearchMethod::CoordinatePoll,
                        _ => {
                            return Err(PyValueError::new_err(
                                designopt_core::choice_names::unknown_choice(
                                    "continuous search method",
                                    &value.to_string(),
                                    CONTINUOUS_SEARCH_METHOD_NAMES,
                                ),
                            ));
                        }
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

/// Copy optional linear rows `{matrix, rhs}`: `matrix @ x <= rhs` for inequality rows, `matrix @ x = rhs` for
/// equality rows.
///
/// Input: None (no rows) or a mapping with the real `matrix` (one row per linear row, one column per design
/// coordinate) and the real vector `rhs` (one right-hand side per row), and the option name for the error text.
/// Output: the copied `(matrix, rhs)` pair, or None. The native validation checks finiteness, the right-hand side
/// count, and the width. Errors: `ValueError("<name> needs matrix")` or `"... needs rhs"` for a missing field,
/// `TypeError` for a value that is not a mapping, and the array-reader error for a field that is not a real array.
pub(super) fn linear_rows(
    value: &Bound<'_, PyAny>,
    name: &str,
) -> PyResult<Option<(Array2<f64>, Array1<f64>)>> {
    if value.is_none() {
        return Ok(None);
    }
    let rows = value.cast::<PyDict>()?;
    let field = |key: &str| {
        rows.get_item(key)?
            .ok_or_else(|| PyValueError::new_err(format!("{name} needs {key}")))
    };
    Ok(Some((
        field("matrix")?.extract::<RealArray2>()?.0,
        field("rhs")?.extract::<RealArray1>()?.0,
    )))
}

/// Parse CommonDesignOptions overrides with strict controls and unchanged omitted native defaults.
///
/// The keys `physical_linear_inequalities`, `linear_inequalities`, and `linear_equalities` take a `{matrix, rhs}`
/// mapping or None (`linear_rows`). Unknown keys raise `ValueError("unknown common_options option: <name>")`.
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
                "initial_design" => {
                    options.initial_design = if value.is_none() {
                        None
                    } else {
                        Some(value.extract::<RealArray1>()?.0)
                    }
                }
                "stop_when_existing_feasible" => {
                    options.stop_when_existing_feasible = checked_extract(&value)?
                }
                "check_score_optimization" => {
                    options.check_score_optimization = checked_extract(&value)?
                }
                "existing_sample_ranking" => options.existing_sample_ranking = ranking(&value)?,
                "score_function"
                | "membership_residual_function"
                | "membership_residual_options"
                | "score_optimizer"
                | "score_optimizer_options" => {}
                "check_existing_samples" => {
                    options.check_existing_samples = checked_extract(&value)?
                }
                "use_variant_score" => options.use_variant_score = checked_extract(&value)?,
                "variant_score_policy" => {
                    options.variant_score_policy =
                        super::sso::scoring_from_python(value.cast::<PyDict>()?)?
                }
                "variant_score_weights" => {
                    options.variant_score_weights = variant_weights(&value)?;
                }
                "feasibility_tolerance" => options.feasibility_tolerance = checked_extract(&value)?,
                "search" => options.search = continuous_options(Some(value.cast::<PyDict>()?))?,
                "check_with_linear_program" => {
                    options.check_with_linear_program = checked_extract(&value)?
                }
                "physical_linear_inequalities" => {
                    options.physical_linear_inequalities =
                        linear_rows(&value, "physical_linear_inequalities")?
                            .map(|(matrix, rhs)| LinearInequalities { matrix, rhs })
                }
                "linear_inequalities" => {
                    options.linear_inequalities = linear_rows(&value, "linear_inequalities")?
                        .map(|(matrix, rhs)| LinearInequalities { matrix, rhs })
                }
                "linear_equalities" => {
                    options.linear_equalities = linear_rows(&value, "linear_equalities")?
                        .map(|(matrix, rhs)| LinearEqualities { matrix, rhs })
                }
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
                "evaluation_budget" => options.evaluation_budget = checked_extract(&value)?,
                "auto_repeat_search_maximum_variants" => {
                    options.auto_repeat_search_maximum_variants = checked_extract(&value)?
                }
                "auto_depth_level_maximum_variants" => {
                    options.auto_depth_level_maximum_variants = checked_extract(&value)?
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
                "sample_ranking" => options.sample_ranking = ranking(&value)?,
                "feasibility_tolerance" => options.feasibility_tolerance = checked_extract(&value)?,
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
                "generations" => options.generations = checked_extract(&value)?,
                "crossover_fraction" => options.crossover_fraction = checked_extract(&value)?,
                "mutation_probability" => options.mutation_probability = checked_extract(&value)?,
                "tournament_size" => options.tournament_size = checked_extract(&value)?,
                "elite_count" => options.elite_count = checked_extract(&value)?,
                "stall_generations" => options.stall_generations = checked_extract(&value)?,
                "function_tolerance" => options.function_tolerance = checked_extract(&value)?,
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
                    options.assignment_search = if let Ok(name) = value.extract::<String>() {
                        match designopt_core::choice!(name.as_str(), ["exhaustive", "custom"]) {
                            Some("exhaustive") => FamilyAssignmentSearch::Exhaustive,
                            Some("custom") => FamilyAssignmentSearch::Custom,
                            _ => {
                                return Err(PyValueError::new_err(
                                    "assignment_search needs exhaustive, custom, or genetic",
                                ));
                            }
                        }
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
                "evaluation_budget" => options.evaluation_budget = checked_extract(&value)?,
                "continuous" => {
                    options.continuous = continuous_options(Some(value.cast::<PyDict>()?))?
                }
                "common_design" => {
                    options.common_design = common_options(Some(value.cast::<PyDict>()?))?
                }
                "feasibility_tolerance" => options.feasibility_tolerance = checked_extract(&value)?,
                "use_variant_score" => options.use_variant_score = checked_extract(&value)?,
                "variant_score_policy" => {
                    options.variant_score_policy =
                        super::sso::scoring_from_python(value.cast::<PyDict>()?)?
                }
                "variant_score_weights" => {
                    options.variant_score_weights = variant_weights(&value)?;
                }
                "retain_candidates" => options.retain_candidates = checked_extract(&value)?,
                "reuse_evaluated_costs" => options.reuse_evaluated_costs = checked_extract(&value)?,
                "assignment_streams" => options.assignment_streams = assignment_streams(&value)?,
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

/// Parse the random generator policy of the assignment solves.
///
/// Input: `"shared"` (the default policy) or `{"per-assignment": {"seed": int}}`.
/// Output: `AssignmentStreams::Shared` or `AssignmentStreams::PerAssignment { seed }`.
/// With `per-assignment`, requested entry `k` solves with its own stream `item_stream(seed, k)`, so a
/// solve that draws does not change the draws of a later solve. It is a random-stream option: seeded
/// results of drawing methods (differential evolution, custom optimizers, component group searches)
/// differ from those of the shared stream.
fn assignment_streams(value: &Bound<'_, PyAny>) -> PyResult<AssignmentStreams> {
    if value.extract::<String>().is_ok_and(|name| name == "shared") {
        return Ok(AssignmentStreams::Shared);
    }
    let invalid = || PyValueError::new_err("assignment_streams needs shared or per-assignment");
    let dictionary = value.cast::<PyDict>().map_err(|_| invalid())?;
    if dictionary.len() != 1 {
        return Err(invalid());
    }
    let policy = dictionary.get_item("per-assignment")?.ok_or_else(invalid)?;
    let policy = policy.cast::<PyDict>()?;
    let mut seed = None;
    for (key, value) in policy {
        match key.extract::<String>()?.as_str() {
            "seed" => seed = Some(checked_extract::<u64>(&value)?),
            name => {
                return Err(PyValueError::new_err(format!(
                    "unknown per-assignment option: {name}"
                )));
            }
        }
    }
    Ok(AssignmentStreams::PerAssignment {
        seed: seed.ok_or_else(|| PyValueError::new_err("per-assignment needs seed"))?,
    })
}

/// Read optional variant-score weights: None keeps unit weights, otherwise a real vector.
///
/// The native operation checks that every weight is positive and finite and that the count matches
/// the regions or product variants of the call, before any model callback runs.
fn variant_weights(value: &Bound<'_, PyAny>) -> PyResult<Option<Array1<f64>>> {
    if value.is_none() {
        Ok(None)
    } else {
        Ok(Some(value.extract::<RealArray1>()?.0))
    }
}

/// Call one variant-score callback and copy one real value per scored row.
///
/// Input: owned region-score rows of one kind, one row per design and one column per scored region, and
/// the expanded positive weights of those regions. `variant_good` rows mark an inactive score as NaN;
/// `variant_bad` rows hold nonnegative violations. Output: one finite value per row, of either sign.
/// The value only ranks rows; region membership alone decides feasibility. The first Python exception is
/// kept in `errors` and raised after the native call returns.
fn variant_score_value(
    py: Python<'_>,
    callback: &Bound<'_, PyAny>,
    errors: &RefCell<Option<PyErr>>,
    scores: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
) -> Result<Array1<f64>> {
    match callback
        .call1((
            scores.to_owned().into_pyarray(py),
            weights.to_owned().into_pyarray(py),
        ))
        .and_then(|value| Ok(value.extract::<RealArray1>()?.0))
    {
        Ok(values) => Ok(values),
        Err(error) => callback_failure(errors, error),
    }
}

/// Parse the two documented ranking names without historical aliases.
fn ranking(value: &Bound<'_, PyAny>) -> PyResult<SampleRanking> {
    match designopt_core::choice!(
        value.extract::<String>()?.as_str(),
        ["worst-case", "cumulative"]
    ) {
        Some("worst-case") => Ok(SampleRanking::WorstCase),
        Some("cumulative") => Ok(SampleRanking::Cumulative),
        _ => Err(PyValueError::new_err(
            "ranking must be worst-case or cumulative",
        )),
    }
}

/// Read a configured callback or options dictionary, treating Python None as unavailable.
fn setting<'py>(
    dictionary: Option<&Bound<'py, PyDict>>,
    name: &str,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    Ok(dictionary
        .map(|dictionary| dictionary.get_item(name))
        .transpose()?
        .flatten()
        .filter(|value| !value.is_none()))
}

/// Flatten a real scalar or residual array without accepting complex values or Boolean scalars.
///
/// The output lists the values in logical (row-major) order. A row-major extracted copy
/// already stores them in that order, so its buffer becomes the vector without a second copy.
fn flat_residuals(value: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    let array = value.extract::<super::RealArray<ndarray::IxDyn>>()?.0;
    if array.is_standard_layout() {
        let length = array.len();
        let (values, offset) = array.into_raw_vec_and_offset();
        let start = offset.unwrap_or(0);
        if start == 0 && values.len() == length {
            return Ok(values);
        }
        return Ok(values[start..start + length].to_vec());
    }
    Ok(array.iter().copied().collect())
}

/// Reuse one immutable Python assignment object while consecutive callback calls share an assignment.
///
/// A continuous solve evaluates one assignment many times. AssignmentScheme is a frozen Python
/// class, so a callback cannot change the shared object. A different native assignment builds a
/// new object. The callbacks therefore receive equal values as before, and consecutive calls with
/// the same assignment receive the same object.
struct AssignmentObjects<'py> {
    last: RefCell<Option<Bound<'py, PyAssignmentScheme>>>,
}
impl<'py> AssignmentObjects<'py> {
    /// Start without a cached object.
    fn new() -> Self {
        Self {
            last: RefCell::new(None),
        }
    }
    /// Return the cached object when it holds `assignment`; otherwise build and cache a new one.
    fn get(
        &self,
        py: Python<'py>,
        assignment: &AssignmentScheme,
    ) -> PyResult<Bound<'py, PyAssignmentScheme>> {
        if let Some(object) = &*self.last.borrow()
            && object.get().inner == *assignment
        {
            return Ok(object.clone());
        }
        let object = Bound::new(
            py,
            PyAssignmentScheme {
                inner: assignment.clone(),
            },
        )?;
        *self.last.borrow_mut() = Some(object.clone());
        Ok(object)
    }
}

/// Map the address of each native region to the position of its Python object.
///
/// The map replaces a linear search per selected region in each subset callback.
/// When one region appears twice, the first position wins, as in a linear search.
fn region_positions(all: &[&dyn CandidateRegion]) -> HashMap<*const (), usize> {
    let mut positions = HashMap::with_capacity(all.len());
    for (index, region) in all.iter().enumerate() {
        positions
            .entry(std::ptr::from_ref::<dyn CandidateRegion>(*region).cast::<()>())
            .or_insert(index);
    }
    positions
}

/// Copy inequality-only physical residuals. Equalities belong to the complete-family callback.
fn constraint_value(
    py: Python<'_>,
    callback: &Bound<'_, PyAny>,
    keywords: Option<&Bound<'_, PyDict>>,
    errors: &RefCell<Option<PyErr>>,
    point: ArrayView1<'_, f64>,
) -> Result<Vec<f64>> {
    let result = callback
        .call((point.to_owned().into_pyarray(py),), keywords)
        .and_then(|value| {
            if value.is_instance_of::<PyTuple>() {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "constraint must return inequalities; return equalities from family_constraint",
                ));
            }
            flat_residuals(&value)
        });
    result.map_err(|error| {
        let _ = callback_failure::<()>(errors, error);
        designopt_core::DesignOptError::Evaluation("Python physical constraint failed".into())
    })
}

/// Flatten each complete-family channel separately. Equalities retain their raw signed values.
/// The callback receives the shared immutable assignment object of `assignments`.
fn family_constraint_value<'py>(
    py: Python<'py>,
    callback: &Bound<'py, PyAny>,
    keywords: Option<&Bound<'py, PyDict>>,
    errors: &RefCell<Option<PyErr>>,
    point: ArrayView1<'_, f64>,
    assignment: &AssignmentScheme,
    assignments: &AssignmentObjects<'py>,
) -> Result<FamilyConstraints> {
    let result = assignments
        .get(py, assignment)
        .and_then(|assignment| {
            callback.call((point.to_owned().into_pyarray(py), assignment), keywords)
        })
        .and_then(|value| {
            if value.is_instance_of::<PyTuple>() {
                let tuple = value.cast::<PyTuple>()?;
                if tuple.len() != 2 {
                    return Err(PyValueError::new_err(
                        "family constraint tuple requires inequality and equality channels",
                    ));
                }
                Ok(FamilyConstraints {
                    inequalities: flat_residuals(&tuple.get_item(0)?)?,
                    equalities: flat_residuals(&tuple.get_item(1)?)?,
                })
            } else {
                Ok(FamilyConstraints {
                    inequalities: flat_residuals(&value)?,
                    equalities: Vec::new(),
                })
            }
        });
    match result {
        Ok(value) => Ok(value),
        Err(error) => callback_failure(errors, error),
    }
}

/// Preserve a Python cancellation error and stop before the next numerical request.
fn cancellation_value(callback: &Bound<'_, PyAny>, errors: &RefCell<Option<PyErr>>) -> bool {
    match callback
        .call0()
        .and_then(|value| checked_extract::<bool>(&value))
    {
        Ok(stopped) => stopped,
        Err(error) => {
            let _ = callback_failure::<()>(errors, error);
            true
        }
    }
}

/// Copy the exact selected Python region objects into a new list for a subset callback.
/// `positions` comes from `region_positions` over every region of the call.
fn selected_objects<'py>(
    py: Python<'py>,
    selected: &[&dyn CandidateRegion],
    positions: &HashMap<*const (), usize>,
    objects: &[Bound<'py, PyAny>],
) -> PyResult<Bound<'py, PyList>> {
    let output = PyList::empty(py);
    for region in selected {
        let index = positions
            .get(&std::ptr::from_ref::<dyn CandidateRegion>(*region).cast::<()>())
            .ok_or_else(|| PyValueError::new_err("subset callback received an unknown region"))?;
        output.append(&objects[*index])?;
    }
    Ok(output)
}

/// Copy a configured finder answer. Native code independently verifies every claimed witness.
fn finder_value(
    py: Python<'_>,
    callback: &Bound<'_, PyAny>,
    selected: &[&dyn CandidateRegion],
    positions: &HashMap<*const (), usize>,
    objects: &[Bound<'_, PyAny>],
    errors: &RefCell<Option<PyErr>>,
) -> Result<CommonDesignResult> {
    let answer = (|| -> PyResult<CommonDesignResult> {
        let value = callback.call1((selected_objects(py, selected, positions, objects)?,))?;
        let dictionary = value.cast::<PyDict>()?;
        let outcome = match dictionary
            .get_item("outcome")?
            .ok_or_else(|| PyValueError::new_err("finder answer requires outcome"))?
            .extract::<String>()?
            .as_str()
        {
            "feasible" => SearchOutcome::Feasible,
            "certified-infeasible" => SearchOutcome::CertifiedInfeasible,
            "search-miss" => SearchOutcome::SearchMiss,
            _ => return Err(PyValueError::new_err("invalid finder outcome")),
        };
        let design = setting(Some(dictionary), "design")?
            .map(|value| value.extract::<RealArray1>().map(|array| array.0))
            .transpose()?;
        let score = setting(Some(dictionary), "score")?
            .map(|value| checked_extract::<f64>(&value))
            .transpose()?;
        let evaluations = setting(Some(dictionary), "evaluations")?
            .map(|value| checked_extract::<usize>(&value))
            .transpose()?
            .unwrap_or(0);
        Ok(CommonDesignResult {
            outcome,
            design,
            score,
            bounds: None,
            termination: FamilyTermination::Complete,
            diagnostics: FamilyDiagnostics {
                scored_rows: evaluations,
                ..Default::default()
            },
            search: None,
            adapter_output: None,
            evidence: None,
            reason: CommonDesignReason::ConfiguredFinder,
            linear_program: None,
        })
    })();
    match answer {
        Ok(value) => Ok(value),
        Err(error) => callback_failure(errors, error),
    }
}

/// Copy common-design evidence and expose immutable native bounds.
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

/// Copy conclusive subset answers without exposing mutable memo state.
fn subsets_to_python<'py>(
    py: Python<'py>,
    values: &[SubsetResult],
) -> PyResult<Bound<'py, PyList>> {
    let output = PyList::empty(py);
    for value in values {
        let item = PyDict::new(py);
        item.set_item("members", &value.members)?;
        item.set_item("result", common_to_python(py, &value.result)?)?;
        output.append(item)?;
    }
    Ok(output)
}

/// Copy canonical group labels, witnesses, completion, and subset evidence together.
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
    output.set_item("complete", value.complete())?;
    output.set_item(
        "bounds",
        value
            .bounds
            .iter()
            .map(|bounds| {
                bounds.as_ref().map(|inner| PyDesignBox {
                    inner: inner.clone(),
                })
            })
            .collect::<Vec<_>>(),
    )?;
    output.set_item(
        "subset_results",
        subsets_to_python(py, &value.subset_results)?,
    )?;
    let history = value
        .history
        .as_ref()
        .map(|records| -> PyResult<_> {
            let output = PyList::empty(py);
            for record in records {
                output.append(common_to_python(py, record)?)?;
            }
            Ok(output)
        })
        .transpose()?;
    output.set_item("history", history)?;
    Ok(output)
}

/// Return the box that contains every admissible shared design, or None when no shared design exists.
/// The box intersects the declared bounds and every available membership box. A nonempty box is an
/// outer envelope for nonconvex regions, not a witness of a shared design.
#[pyfunction(name = "common_bounds", signature = (regions))]
fn py_common_bounds(regions: &Bound<'_, PyAny>) -> PyResult<Option<PyDesignBox>> {
    let owned = region_values(regions)?;
    let refs = owned
        .iter()
        .map(|region| region as &dyn CandidateRegion)
        .collect::<Vec<_>>();
    Ok(common_bounds(&refs)
        .map_err(native_error)?
        .map(|inner| PyDesignBox { inner }))
}

/// Find a shared design with authoritative membership, one tolerance, and independent final verification.
///
/// `variant_good(scores, weights)` and `variant_bad(scores, weights)` optionally replace the built-in
/// rules of the variant score. Each returns one finite value per row; the value ranks designs only.
#[pyfunction(name = "find_common_design", signature = (regions, *, options=None, seed=0, constraint=None, constraint_options=None, cancellation=None, optimizer=None, variant_good=None, variant_bad=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Keep independent Python keyword controls explicit."
)]
fn py_find_common_design<'py>(
    py: Python<'py>,
    regions: &Bound<'py, PyAny>,
    options: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with = checked_extract)] seed: u64,
    constraint: Option<Bound<'py, PyAny>>,
    constraint_options: Option<&Bound<'py, PyDict>>,
    cancellation: Option<Bound<'py, PyAny>>,
    optimizer: Option<Bound<'py, PyAny>>,
    variant_good: Option<Bound<'py, PyAny>>,
    variant_bad: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let owned = region_values(regions)?;
    let refs = owned
        .iter()
        .map(|region| region as &dyn CandidateRegion)
        .collect::<Vec<_>>();
    let objects = regions.try_iter()?.collect::<PyResult<Vec<_>>>()?;
    let positions = region_positions(&refs);
    let errors = RefCell::new(None);
    let score_callback = setting(options, "score_function")?;
    let guidance_callback = setting(options, "membership_residual_function")?;
    let guidance_options = setting(options, "membership_residual_options")?
        .map(|value| value.cast_into::<PyDict>())
        .transpose()?;
    let optimizer_options = setting(options, "score_optimizer_options")?
        .map(|value| value.cast_into::<PyDict>())
        .transpose()?;
    let mut optimizer = optimizer
        .or(setting(options, "score_optimizer")?)
        .map(|callback| PythonOptimizer {
            py,
            callback,
            errors: &errors,
            callback_options: optimizer_options,
        });
    let mut physical = |point: ArrayView1<'_, f64>| {
        constraint_value(
            py,
            constraint.as_ref().expect("physical callback exists"),
            constraint_options,
            &errors,
            point,
        )
    };
    let mut score = |points: ndarray::ArrayView2<'_, f64>| match score_callback
        .as_ref()
        .expect("score callback exists")
        .call1((points.to_owned().into_pyarray(py),))
        .and_then(|value| flat_residuals(&value))
    {
        Ok(values) => Ok(Array1::from_vec(values)),
        Err(error) => callback_failure(&errors, error),
    };
    let mut guidance = |point: ArrayView1<'_, f64>, selected: &[&dyn CandidateRegion]| {
        let result = (|| -> PyResult<Vec<f64>> {
            let selected = selected_objects(py, selected, &positions, &objects)?;
            let value = guidance_callback
                .as_ref()
                .expect("guidance callback exists")
                .call(
                    (
                        point
                            .insert_axis(ndarray::Axis(0))
                            .to_owned()
                            .into_pyarray(py),
                        selected,
                    ),
                    guidance_options.as_ref(),
                )?;
            flat_residuals(&value)
        })();
        match result {
            Ok(values) => Ok(values),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let mut cancel =
        || cancellation_value(cancellation.as_ref().expect("cancellation exists"), &errors);
    let mut good = |scores: ArrayView2<'_, f64>, weights: ArrayView1<'_, f64>| {
        variant_score_value(
            py,
            variant_good.as_ref().expect("good scorer exists"),
            &errors,
            scores,
            weights,
        )
    };
    let mut bad = |scores: ArrayView2<'_, f64>, weights: ArrayView1<'_, f64>| {
        variant_score_value(
            py,
            variant_bad.as_ref().expect("bad scorer exists"),
            &errors,
            scores,
            weights,
        )
    };
    let mut execution = CommonDesignExecution {
        constraint: constraint
            .as_ref()
            .map(|_| &mut physical as &mut VariantConstraint<'_>),
        score: score_callback
            .as_ref()
            .map(|_| &mut score as &mut CommonScore<'_>),
        membership_residual: guidance_callback
            .as_ref()
            .map(|_| &mut guidance as &mut MembershipResidual<'_>),
        optimizer: optimizer
            .as_mut()
            .map(|value| value as &mut dyn FamilyContinuousOptimizer),
        variant_scorers: VariantScorers {
            variant_good: variant_good
                .as_ref()
                .map(|_| &mut good as &mut dyn designopt_core::DeficitScore),
            variant_bad: variant_bad
                .as_ref()
                .map(|_| &mut bad as &mut dyn designopt_core::DeficitScore),
        },
    };
    let result = find_common_design_with_execution(
        &refs,
        &common_options(options)?,
        &mut ChaCha8Rng::seed_from_u64(seed),
        &mut execution,
        cancellation
            .as_ref()
            .map(|_| &mut cancel as &mut dyn FnMut() -> bool),
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    common_to_python(py, &finish_native(result, &owned)?)
}

/// Canonical names of `grouping method`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const GROUPING_METHOD_NAMES: &[&str] = &[
    "clique-auto",
    "clique-repeat-search",
    "clique-depth-level",
    "clique-pure-backtracking",
];

/// Group regions with clique search or physically filtered random coverage. Removed score-grouping policies are not accepted.
///
/// `variant_good` and `variant_bad` replace built-in variant-score rules of the clique searches.
#[pyfunction(signature = (regions, *, method="clique-auto", common_options=None, options=None, seed=0, constraint=None, constraint_options=None, cancellation=None, finder=None, sampler=None, variant_good=None, variant_bad=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Keep independent Python keyword controls explicit."
)]
fn group_regions<'py>(
    py: Python<'py>,
    regions: &Bound<'py, PyAny>,
    method: &str,
    common_options: Option<&Bound<'py, PyDict>>,
    options: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with = checked_extract)] seed: u64,
    constraint: Option<Bound<'py, PyAny>>,
    constraint_options: Option<&Bound<'py, PyDict>>,
    cancellation: Option<Bound<'py, PyAny>>,
    finder: Option<Bound<'py, PyAny>>,
    sampler: Option<Bound<'py, PyAny>>,
    variant_good: Option<Bound<'py, PyAny>>,
    variant_bad: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let method = designopt_core::choice!(
        method,
        [
            "random",
            "clique-auto",
            "clique-repeat-search",
            "clique-depth-level",
            "clique-pure-backtracking"
        ]
    )
    .unwrap_or(method);
    let owned = region_values(regions)?;
    let refs = owned
        .iter()
        .map(|region| region as &dyn CandidateRegion)
        .collect::<Vec<_>>();
    let objects = regions.try_iter()?.collect::<PyResult<Vec<_>>>()?;
    let positions = region_positions(&refs);
    let errors = RefCell::new(None);
    let mut physical = |point: ArrayView1<'_, f64>| {
        constraint_value(
            py,
            constraint.as_ref().expect("physical callback exists"),
            constraint_options,
            &errors,
            point,
        )
    };
    let mut cancel =
        || cancellation_value(cancellation.as_ref().expect("cancellation exists"), &errors);
    let mut configured_finder = |selected: &[&dyn CandidateRegion]| {
        finder_value(
            py,
            finder.as_ref().expect("finder exists"),
            selected,
            &positions,
            &objects,
            &errors,
        )
    };
    let score_callback = setting(common_options, "score_function")?;
    let guidance_callback = setting(common_options, "membership_residual_function")?;
    let guidance_options = setting(common_options, "membership_residual_options")?
        .map(|value| value.cast_into::<PyDict>())
        .transpose()?;
    let optimizer_options = setting(common_options, "score_optimizer_options")?
        .map(|value| value.cast_into::<PyDict>())
        .transpose()?;
    let mut optimizer =
        setting(common_options, "score_optimizer")?.map(|callback| PythonOptimizer {
            py,
            callback,
            errors: &errors,
            callback_options: optimizer_options,
        });
    let mut score = |points: ndarray::ArrayView2<'_, f64>| match score_callback
        .as_ref()
        .expect("score exists")
        .call1((points.to_owned().into_pyarray(py),))
        .and_then(|value| flat_residuals(&value))
    {
        Ok(values) => Ok(Array1::from_vec(values)),
        Err(error) => callback_failure(&errors, error),
    };
    let mut guidance = |point: ArrayView1<'_, f64>, selected: &[&dyn CandidateRegion]| {
        let result = selected_objects(py, selected, &positions, &objects)
            .and_then(|selected| {
                guidance_callback.as_ref().expect("guidance exists").call(
                    (
                        point
                            .insert_axis(ndarray::Axis(0))
                            .to_owned()
                            .into_pyarray(py),
                        selected,
                    ),
                    guidance_options.as_ref(),
                )
            })
            .and_then(|value| flat_residuals(&value));
        match result {
            Ok(values) => Ok(values),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let mut custom_sampler = |bounds: &DesignBox, count: usize, rng: &mut dyn rand::RngCore| {
        let result = (|| -> PyResult<Array2<f64>> {
            let value = sampler.as_ref().expect("sampler exists").call1((
                bounds.lower().to_owned().into_pyarray(py),
                bounds.upper().to_owned().into_pyarray(py),
                count,
                rng.next_u64(),
            ))?;
            let samples = value.extract::<RealArray2>()?.0;
            if samples.dim() != (count, bounds.dimension()) {
                return Err(PyValueError::new_err(
                    "sampler must return number_samples rows of the requested width",
                ));
            }
            Ok(samples)
        })();
        match result {
            Ok(values) => Ok(values),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let mut good = |scores: ArrayView2<'_, f64>, weights: ArrayView1<'_, f64>| {
        variant_score_value(
            py,
            variant_good.as_ref().expect("good scorer exists"),
            &errors,
            scores,
            weights,
        )
    };
    let mut bad = |scores: ArrayView2<'_, f64>, weights: ArrayView1<'_, f64>| {
        variant_score_value(
            py,
            variant_bad.as_ref().expect("bad scorer exists"),
            &errors,
            scores,
            weights,
        )
    };
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let result = if method == "random" {
        if common_options.is_some()
            || finder.is_some()
            || variant_good.is_some()
            || variant_bad.is_some()
        {
            return Err(PyValueError::new_err(
                "random grouping accepts physical/ranking/sampler controls, not common-design controls",
            ));
        }
        random_compatible_groups(
            &refs,
            &random_options(options)?,
            &mut rng,
            &mut RandomGroupingExecution {
                constraint: constraint
                    .as_ref()
                    .map(|_| &mut physical as &mut VariantConstraint<'_>),
                sampler: sampler
                    .as_ref()
                    .map(|_| &mut custom_sampler as &mut GroupingSampler<'_>),
            },
            cancellation
                .as_ref()
                .map(|_| &mut cancel as &mut dyn FnMut() -> bool),
        )
    } else {
        if sampler.is_some() {
            return Err(PyValueError::new_err(
                "sampler applies only to random grouping",
            ));
        }
        let method = match designopt_core::choice!(method, GROUPING_METHOD_NAMES) {
            Some("clique-auto") => CliqueSelectionMethod::Auto,
            Some("clique-repeat-search") => CliqueSelectionMethod::RepeatSearch,
            Some("clique-depth-level") => CliqueSelectionMethod::DepthLevel,
            Some("clique-pure-backtracking") => CliqueSelectionMethod::PureBacktracking,
            _ => {
                return Err(PyValueError::new_err(
                    designopt_core::choice_names::unknown_choice(
                        "grouping method",
                        method,
                        GROUPING_METHOD_NAMES,
                    ),
                ));
            }
        };
        let mut execution = GroupingExecution {
            common: CommonDesignExecution {
                constraint: constraint
                    .as_ref()
                    .map(|_| &mut physical as &mut VariantConstraint<'_>),
                score: score_callback
                    .as_ref()
                    .map(|_| &mut score as &mut CommonScore<'_>),
                membership_residual: guidance_callback
                    .as_ref()
                    .map(|_| &mut guidance as &mut MembershipResidual<'_>),
                optimizer: optimizer
                    .as_mut()
                    .map(|value| value as &mut dyn FamilyContinuousOptimizer),
                variant_scorers: VariantScorers {
                    variant_good: variant_good
                        .as_ref()
                        .map(|_| &mut good as &mut dyn designopt_core::DeficitScore),
                    variant_bad: variant_bad
                        .as_ref()
                        .map(|_| &mut bad as &mut dyn designopt_core::DeficitScore),
                },
            },
            finder: finder
                .as_ref()
                .map(|_| &mut configured_finder as &mut CommonDesignFinder<'_>),
        };
        clique_compatible_groups(
            &refs,
            method,
            &self::common_options(common_options)?,
            &grouping_options(options)?,
            &mut rng,
            &mut execution,
            cancellation
                .as_ref()
                .map(|_| &mut cancel as &mut dyn FnMut() -> bool),
        )
    };
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    grouping_to_python(py, &finish_native(result, &owned)?)
}

/// Validate cardinality-frontier commonality patterns and expose unresolved/next-row evidence.
///
/// `variant_good` and `variant_bad` replace built-in variant-score rules of the subset searches.
#[pyfunction(name = "validate_component_commonality", signature = (regions, patterns=None, *, common_options=None, options=None, seed=0, constraint=None, constraint_options=None, cancellation=None, finder=None, variant_good=None, variant_bad=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Keep independent Python keyword controls explicit."
)]
fn py_component_commonality<'py>(
    py: Python<'py>,
    regions: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = checked_extract)] patterns: Option<Vec<Vec<bool>>>,
    common_options: Option<&Bound<'py, PyDict>>,
    options: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with = checked_extract)] seed: u64,
    constraint: Option<Bound<'py, PyAny>>,
    constraint_options: Option<&Bound<'py, PyDict>>,
    cancellation: Option<Bound<'py, PyAny>>,
    finder: Option<Bound<'py, PyAny>>,
    variant_good: Option<Bound<'py, PyAny>>,
    variant_bad: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let owned = region_values(regions)?;
    let refs = owned
        .iter()
        .map(|region| region as &dyn CandidateRegion)
        .collect::<Vec<_>>();
    let objects = regions.try_iter()?.collect::<PyResult<Vec<_>>>()?;
    let positions = region_positions(&refs);
    let errors = RefCell::new(None);
    let mut physical = |point: ArrayView1<'_, f64>| {
        constraint_value(
            py,
            constraint.as_ref().expect("constraint exists"),
            constraint_options,
            &errors,
            point,
        )
    };
    let mut cancel =
        || cancellation_value(cancellation.as_ref().expect("cancellation exists"), &errors);
    let mut configured_finder = |selected: &[&dyn CandidateRegion]| {
        finder_value(
            py,
            finder.as_ref().expect("finder exists"),
            selected,
            &positions,
            &objects,
            &errors,
        )
    };
    let score_callback = setting(common_options, "score_function")?;
    let mut score = |points: ndarray::ArrayView2<'_, f64>| match score_callback
        .as_ref()
        .expect("score exists")
        .call1((points.to_owned().into_pyarray(py),))
        .and_then(|value| flat_residuals(&value))
    {
        Ok(values) => Ok(Array1::from_vec(values)),
        Err(error) => callback_failure(&errors, error),
    };
    let optimizer_options = setting(common_options, "score_optimizer_options")?
        .map(|value| value.cast_into::<PyDict>())
        .transpose()?;
    let mut optimizer =
        setting(common_options, "score_optimizer")?.map(|callback| PythonOptimizer {
            py,
            callback,
            errors: &errors,
            callback_options: optimizer_options,
        });
    let guidance_callback = setting(common_options, "membership_residual_function")?;
    let guidance_options = setting(common_options, "membership_residual_options")?
        .map(|value| value.cast_into::<PyDict>())
        .transpose()?;
    let mut guidance = |point: ArrayView1<'_, f64>, selected: &[&dyn CandidateRegion]| {
        let result = selected_objects(py, selected, &positions, &objects)
            .and_then(|selected| {
                guidance_callback.as_ref().expect("guidance exists").call(
                    (
                        point
                            .insert_axis(ndarray::Axis(0))
                            .to_owned()
                            .into_pyarray(py),
                        selected,
                    ),
                    guidance_options.as_ref(),
                )
            })
            .and_then(|value| flat_residuals(&value));
        match result {
            Ok(values) => Ok(values),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let mut good = |scores: ArrayView2<'_, f64>, weights: ArrayView1<'_, f64>| {
        variant_score_value(
            py,
            variant_good.as_ref().expect("good scorer exists"),
            &errors,
            scores,
            weights,
        )
    };
    let mut bad = |scores: ArrayView2<'_, f64>, weights: ArrayView1<'_, f64>| {
        variant_score_value(
            py,
            variant_bad.as_ref().expect("bad scorer exists"),
            &errors,
            scores,
            weights,
        )
    };
    let mut execution = GroupingExecution {
        common: CommonDesignExecution {
            constraint: constraint
                .as_ref()
                .map(|_| &mut physical as &mut VariantConstraint<'_>),
            score: score_callback
                .as_ref()
                .map(|_| &mut score as &mut CommonScore<'_>),
            membership_residual: guidance_callback
                .as_ref()
                .map(|_| &mut guidance as &mut MembershipResidual<'_>),
            optimizer: optimizer
                .as_mut()
                .map(|value| value as &mut dyn FamilyContinuousOptimizer),
            variant_scorers: VariantScorers {
                variant_good: variant_good
                    .as_ref()
                    .map(|_| &mut good as &mut dyn designopt_core::DeficitScore),
                variant_bad: variant_bad
                    .as_ref()
                    .map(|_| &mut bad as &mut dyn designopt_core::DeficitScore),
            },
        },
        finder: finder
            .as_ref()
            .map(|_| &mut configured_finder as &mut CommonDesignFinder<'_>),
    };
    let result = validate_component_commonality(
        &refs,
        patterns.as_deref(),
        &self::common_options(common_options)?,
        &grouping_options(options)?,
        &mut ChaCha8Rng::seed_from_u64(seed),
        &mut execution,
        cancellation
            .as_ref()
            .map(|_| &mut cancel as &mut dyn FnMut() -> bool),
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    let result = finish_native(result, &owned)?;
    let output = to_python(py, &result)?
        .into_bound(py)
        .cast_into::<PyDict>()?;
    output.set_item(
        "subset_results",
        subsets_to_python(py, &result.subset_results)?,
    )?;
    let entries = PyList::empty(py);
    for entry in &result.entries {
        let item = PyDict::new(py);
        item.set_item("pattern", &entry.pattern)?;
        item.set_item("evidence", common_to_python(py, &entry.evidence)?)?;
        entries.append(item)?;
    }
    output.set_item("entries", entries)?;
    Ok(output)
}

/// Copy a qualified assignment and its immutable geometry/evidence.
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

/// Optimize packed family costs with separate group inequalities and whole-family residuals.
/// High-level defaults use native local constrained solves. Global search remains explicit.
///
/// metaheuristic is the caller outer assignment search, and supplying it selects
/// options["assignment_search"] = "custom" when the options omit assignment_search:
/// metaheuristic(lower_bounds, upper_bounds, **metaheuristic_options) returns a report dictionary or a
/// generator that yields integer label vectors, receives the native cost of each through send (+inf without a
/// verified design), and returns {"assignment_values": labels, "output": text}. A metaheuristic with another
/// explicit search, or the custom search without one, raises ValueError before model work.
#[pyfunction(name = "optimize_product_family", signature = (cost, *, boxes=None, coordinates=None, regions=None, assignments=None, options=None, seed=0, constraint=None, constraint_options=None, family_constraint=None, family_constraint_options=None, cancellation=None, prepared_assignments=None, optimizer=None, optimizer_options=None, common_optimizer=None, finder=None, variant_good=None, variant_bad=None, metaheuristic=None, metaheuristic_options=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Keep independent Python keyword controls explicit."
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
    constraint_options: Option<&Bound<'py, PyDict>>,
    family_constraint: Option<Bound<'py, PyAny>>,
    family_constraint_options: Option<&Bound<'py, PyDict>>,
    cancellation: Option<Bound<'py, PyAny>>,
    prepared_assignments: Option<&Bound<'py, PyAny>>,
    optimizer: Option<Bound<'py, PyAny>>,
    optimizer_options: Option<&Bound<'py, PyDict>>,
    common_optimizer: Option<Bound<'py, PyAny>>,
    finder: Option<Bound<'py, PyAny>>,
    variant_good: Option<Bound<'py, PyAny>>,
    variant_bad: Option<Bound<'py, PyAny>>,
    metaheuristic: Option<Bound<'py, PyAny>>,
    metaheuristic_options: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut results = family_search(
        py,
        cost,
        boxes,
        coordinates,
        regions,
        assignments,
        options,
        FamilyRuns::Single(seed),
        constraint,
        constraint_options,
        family_constraint,
        family_constraint_options,
        cancellation,
        prepared_assignments,
        optimizer,
        optimizer_options,
        common_optimizer,
        finder,
        VariantCallbacks {
            good: variant_good,
            bad: variant_bad,
        },
        metaheuristic,
        metaheuristic_options,
    )?;
    Ok(results.remove(0))
}

/// Run several genetic family searches that share solved assignments, one per seed, in seed order.
///
/// Inputs follow `optimize_product_family` without `assignments`, `optimizer`, `optimizer_options`, and
/// `common_optimizer`; `seeds` gives one generator per run. A Python optimizer receives a seed drawn from
/// the native generator on every call, so it is never repeatable, and the native call would reject it
/// (`FamilyContinuousOptimizer::is_repeatable`). A `score_optimizer` in `options["common_design"]` is
/// rejected for the same reason when the group score search runs.
/// Output: one family result per run. A later run reuses the answers of earlier runs, so it reports
/// fewer solves and more cache hits, and a shorter elapsed time, than an independent run with its seed.
#[pyfunction(name = "optimize_product_family_runs", signature = (cost, *, seeds, boxes=None, coordinates=None, regions=None, options=None, constraint=None, constraint_options=None, family_constraint=None, family_constraint_options=None, cancellation=None, prepared_assignments=None, finder=None, variant_good=None, variant_bad=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Keep independent Python keyword controls explicit."
)]
fn py_optimize_family_runs<'py>(
    py: Python<'py>,
    cost: Bound<'py, PyAny>,
    #[pyo3(from_py_with = checked_extract)] seeds: Vec<u64>,
    boxes: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = checked_extract)] coordinates: Option<Vec<usize>>,
    regions: Option<&Bound<'py, PyAny>>,
    options: Option<&Bound<'py, PyDict>>,
    constraint: Option<Bound<'py, PyAny>>,
    constraint_options: Option<&Bound<'py, PyDict>>,
    family_constraint: Option<Bound<'py, PyAny>>,
    family_constraint_options: Option<&Bound<'py, PyDict>>,
    cancellation: Option<Bound<'py, PyAny>>,
    prepared_assignments: Option<&Bound<'py, PyAny>>,
    finder: Option<Bound<'py, PyAny>>,
    variant_good: Option<Bound<'py, PyAny>>,
    variant_bad: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyList>> {
    let results = family_search(
        py,
        cost,
        boxes,
        coordinates,
        regions,
        None,
        options,
        FamilyRuns::Shared(seeds),
        constraint,
        constraint_options,
        family_constraint,
        family_constraint_options,
        cancellation,
        prepared_assignments,
        None,
        None,
        None,
        finder,
        VariantCallbacks {
            good: variant_good,
            bad: variant_bad,
        },
        None,
        None,
    )?;
    PyList::new(py, results)
}

/// Optional Python callbacks that replace the built-in variant-score rules of a family call.
struct VariantCallbacks<'py> {
    /// Ranks satisfying region-score rows, or None for the built-in good rule.
    good: Option<Bound<'py, PyAny>>,
    /// Ranks violating region-score rows, or None for the built-in bad rule.
    bad: Option<Bound<'py, PyAny>>,
}

/// Generators of one family call: one seeded run, or several seeded runs that share solved assignments.
enum FamilyRuns {
    Single(u64),
    Shared(Vec<u64>),
}

/// Prepare the Python callbacks of a family call, run it, and convert each result.
/// Inputs follow `optimize_product_family`. Output: one result dictionary per run.
#[allow(
    clippy::too_many_arguments,
    reason = "Keep independent Python keyword controls explicit."
)]
fn family_search<'py>(
    py: Python<'py>,
    cost: Bound<'py, PyAny>,
    boxes: Option<&Bound<'py, PyAny>>,
    coordinates: Option<Vec<usize>>,
    regions: Option<&Bound<'py, PyAny>>,
    assignments: Option<&Bound<'py, PyAny>>,
    options: Option<&Bound<'py, PyDict>>,
    runs: FamilyRuns,
    constraint: Option<Bound<'py, PyAny>>,
    constraint_options: Option<&Bound<'py, PyDict>>,
    family_constraint: Option<Bound<'py, PyAny>>,
    family_constraint_options: Option<&Bound<'py, PyDict>>,
    cancellation: Option<Bound<'py, PyAny>>,
    prepared_assignments: Option<&Bound<'py, PyAny>>,
    optimizer: Option<Bound<'py, PyAny>>,
    optimizer_options: Option<&Bound<'py, PyDict>>,
    common_optimizer: Option<Bound<'py, PyAny>>,
    finder: Option<Bound<'py, PyAny>>,
    variant: VariantCallbacks<'py>,
    metaheuristic: Option<Bound<'py, PyAny>>,
    metaheuristic_options: Option<&Bound<'py, PyDict>>,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    if boxes.is_some() == regions.is_some() {
        return Err(PyValueError::new_err(
            "supply exactly one of boxes or regions",
        ));
    }
    if regions.is_some() && coordinates.is_some() {
        return Err(PyValueError::new_err("coordinates applies only to boxes"));
    }
    let boxes = boxes.map(box_values).transpose()?;
    let owned = regions.map(region_values).transpose()?;
    let coordinates = coordinates.unwrap_or_else(|| {
        boxes
            .as_ref()
            .and_then(|boxes| boxes.first())
            .map_or_else(Vec::new, |bounds| (0..bounds.dimension()).collect())
    });
    let refs = owned.as_ref().map_or_else(Vec::new, |regions| {
        regions
            .iter()
            .map(|region| region as &dyn CandidateRegion)
            .collect::<Vec<_>>()
    });
    let objects = regions
        .map(|regions| regions.try_iter()?.collect::<PyResult<Vec<_>>>())
        .transpose()?
        .unwrap_or_default();
    let positions = region_positions(&refs);
    // The cost and complete-family callbacks share the immutable object of the current assignment.
    let assignment_objects = AssignmentObjects::new();
    let geometry = if let Some(boxes) = &boxes {
        FamilyGeometry::Boxes {
            boxes,
            coordinates: &coordinates,
        }
    } else {
        FamilyGeometry::Components { regions: &refs }
    };
    let assignments = assignments.map(assignment_values).transpose()?;
    let errors = RefCell::new(None);
    let nested = setting(options, "common_design")?
        .map(|value| value.cast_into::<PyDict>())
        .transpose()?;
    let score_callback = setting(nested.as_ref(), "score_function")?;
    let guidance_callback = setting(nested.as_ref(), "membership_residual_function")?;
    let guidance_options = setting(nested.as_ref(), "membership_residual_options")?
        .map(|value| value.cast_into::<PyDict>())
        .transpose()?;
    let common_optimizer_options = setting(nested.as_ref(), "score_optimizer_options")?
        .map(|value| value.cast_into::<PyDict>())
        .transpose()?;
    let mut optimizer = optimizer.map(|callback| PythonOptimizer {
        py,
        callback,
        errors: &errors,
        callback_options: optimizer_options.cloned(),
    });
    let mut metaheuristic = metaheuristic.map(|callback| PythonMetaheuristic {
        py,
        callback,
        errors: &errors,
        callback_options: metaheuristic_options.cloned(),
    });
    let mut common_optimizer = common_optimizer
        .or(setting(nested.as_ref(), "score_optimizer")?)
        .map(|callback| PythonOptimizer {
            py,
            callback,
            errors: &errors,
            callback_options: common_optimizer_options,
        });
    let mut objective =
        |point: ArrayView1<'_, f64>, assignment: &AssignmentScheme| match assignment_objects
            .get(py, assignment)
            .and_then(|assignment| cost.call1((point.to_owned().into_pyarray(py), assignment)))
            .and_then(|value| checked_extract::<f64>(&value))
        {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(&errors, error),
        };
    let mut physical = |point: ArrayView1<'_, f64>| {
        constraint_value(
            py,
            constraint.as_ref().expect("physical constraint exists"),
            constraint_options,
            &errors,
            point,
        )
    };
    let mut complete = |point: ArrayView1<'_, f64>, assignment: &AssignmentScheme| {
        family_constraint_value(
            py,
            family_constraint
                .as_ref()
                .expect("family constraint exists"),
            family_constraint_options,
            &errors,
            point,
            assignment,
            &assignment_objects,
        )
    };
    let mut score = |points: ndarray::ArrayView2<'_, f64>| match score_callback
        .as_ref()
        .expect("score exists")
        .call1((points.to_owned().into_pyarray(py),))
        .and_then(|value| flat_residuals(&value))
    {
        Ok(values) => Ok(Array1::from_vec(values)),
        Err(error) => callback_failure(&errors, error),
    };
    let mut guidance = |point: ArrayView1<'_, f64>, selected: &[&dyn CandidateRegion]| {
        let result = selected_objects(py, selected, &positions, &objects)
            .and_then(|selected| {
                guidance_callback.as_ref().expect("guidance exists").call(
                    (
                        point
                            .insert_axis(ndarray::Axis(0))
                            .to_owned()
                            .into_pyarray(py),
                        selected,
                    ),
                    guidance_options.as_ref(),
                )
            })
            .and_then(|value| flat_residuals(&value));
        match result {
            Ok(values) => Ok(values),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let mut configured_finder = |selected: &[&dyn CandidateRegion]| {
        finder_value(
            py,
            finder.as_ref().expect("finder exists"),
            selected,
            &positions,
            &objects,
            &errors,
        )
    };
    let mut cancel =
        || cancellation_value(cancellation.as_ref().expect("cancellation exists"), &errors);
    let mut good = |scores: ArrayView2<'_, f64>, weights: ArrayView1<'_, f64>| {
        variant_score_value(
            py,
            variant.good.as_ref().expect("good scorer exists"),
            &errors,
            scores,
            weights,
        )
    };
    let mut bad = |scores: ArrayView2<'_, f64>, weights: ArrayView1<'_, f64>| {
        variant_score_value(
            py,
            variant.bad.as_ref().expect("bad scorer exists"),
            &errors,
            scores,
            weights,
        )
    };
    let mut execution = FamilyExecution {
        prepared_assignments: self::prepared_assignments(prepared_assignments)?,
        optimizer: optimizer
            .as_mut()
            .map(|value| value as &mut dyn FamilyContinuousOptimizer),
        family_constraint: family_constraint
            .as_ref()
            .map(|_| &mut complete as &mut CompleteFamilyConstraint<'_>),
        common: GroupingExecution {
            common: CommonDesignExecution {
                constraint: None,
                score: score_callback
                    .as_ref()
                    .map(|_| &mut score as &mut CommonScore<'_>),
                membership_residual: guidance_callback
                    .as_ref()
                    .map(|_| &mut guidance as &mut MembershipResidual<'_>),
                optimizer: common_optimizer
                    .as_mut()
                    .map(|value| value as &mut dyn FamilyContinuousOptimizer),
                variant_scorers: VariantScorers {
                    variant_good: variant
                        .good
                        .as_ref()
                        .map(|_| &mut good as &mut dyn designopt_core::DeficitScore),
                    variant_bad: variant
                        .bad
                        .as_ref()
                        .map(|_| &mut bad as &mut dyn designopt_core::DeficitScore),
                },
            },
            finder: finder
                .as_ref()
                .map(|_| &mut configured_finder as &mut CommonDesignFinder<'_>),
        },
        metaheuristic: metaheuristic
            .as_mut()
            .map(|value| value as &mut dyn AssignmentMetaheuristic),
    };
    let mut family_options = family_options(options)?;
    // A metaheuristic selects the custom search, as in DesignOptPy. Another explicit search would leave
    // it unused, and the custom search has no proposals without one.
    let explicit_search = match options {
        Some(dictionary) => dictionary.contains("assignment_search")?,
        None => false,
    };
    let custom = matches!(
        family_options.assignment_search,
        FamilyAssignmentSearch::Custom
    );
    match (execution.metaheuristic.is_some(), explicit_search, custom) {
        (true, false, _) => family_options.assignment_search = FamilyAssignmentSearch::Custom,
        (true, true, false) => {
            return Err(PyValueError::new_err(
                "metaheuristic needs assignment_search custom",
            ));
        }
        (false, _, true) => {
            return Err(PyValueError::new_err(
                "assignment_search custom needs a metaheuristic",
            ));
        }
        _ => {}
    }
    let variant_constraint = constraint
        .as_ref()
        .map(|_| &mut physical as &mut VariantConstraint<'_>);
    let cancellation_callback = cancellation
        .as_ref()
        .map(|_| &mut cancel as &mut dyn FnMut() -> bool);
    let results = match runs {
        FamilyRuns::Single(seed) => optimize_product_family_with_execution(
            geometry,
            assignments.as_deref(),
            &family_options,
            &mut ChaCha8Rng::seed_from_u64(seed),
            &mut objective,
            variant_constraint,
            cancellation_callback,
            &mut execution,
        )
        .map(|result| vec![result]),
        FamilyRuns::Shared(seeds) => {
            let mut generators: Vec<ChaCha8Rng> =
                seeds.into_iter().map(ChaCha8Rng::seed_from_u64).collect();
            optimize_product_family_runs(
                geometry,
                &family_options,
                &mut generators,
                &mut objective,
                variant_constraint,
                cancellation_callback,
                &mut execution,
                None,
            )
        }
    };
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    finish_native(results, owned.as_deref().unwrap_or(&[]))?
        .iter()
        .map(|result| family_result_to_python(py, result))
        .collect()
}

/// Convert one family result, with Python assignment objects in the candidates and the summaries.
fn family_result_to_python<'py>(
    py: Python<'py>,
    result: &FamilyOptimizationResult,
) -> PyResult<Bound<'py, PyDict>> {
    let output = to_python(py, result)?
        .into_bound(py)
        .cast_into::<PyDict>()?;
    output.set_item(
        "best",
        result
            .best
            .as_ref()
            .map(|value| candidate_to_python(py, value))
            .transpose()?,
    )?;
    let candidates = result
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
    output.set_item(
        "subset_results",
        subsets_to_python(py, &result.subset_results)?,
    )?;
    let answers = PyList::empty(py);
    for answer in &result.assignment_results {
        let item = to_python(py, answer)?
            .into_bound(py)
            .cast_into::<PyDict>()?;
        item.set_item(
            "assignment",
            PyAssignmentScheme {
                inner: answer.assignment.clone(),
            },
        )?;
        answers.append(item)?;
    }
    output.set_item("assignment_results", answers)?;
    output.set_item(
        "selected_assignment",
        result
            .selected_assignment
            .as_ref()
            .map(|inner| PyAssignmentScheme {
                inner: inner.clone(),
            }),
    )?;
    Ok(output)
}

/// Enumerate every set partition of `n_variants` products under an optional budget of entered search states.
///
/// Input: a nonnegative variant count, the order `"by-groups"` or `"restricted-growth"`, and
/// `evaluation_budget` (None means no limit). Output: `schemes` (the assignments found, a prefix when the
/// budget stops the search), `complete`, `stop_reason` (`"completed"` or `"evaluation-budget"`), and the
/// exact `visited_states`, the unit of `restricted_assignment_schemes`.
#[pyfunction(name = "enumerate_assignment_schemes", signature = (n_variants, *, order="by-groups", evaluation_budget=None))]
fn py_enumerate_assignments(
    py: Python<'_>,
    #[pyo3(from_py_with = checked_extract)] n_variants: usize,
    order: &str,
    #[pyo3(from_py_with = checked_extract)] evaluation_budget: Option<usize>,
) -> PyResult<Py<PyAny>> {
    to_python(
        py,
        &enumerate_assignment_schemes(n_variants, assignment_order(order)?, evaluation_budget)
            .map_err(native_error)?,
    )
}

/// Enumerate restricted component assignments under one shared admitted-state budget.
#[pyfunction(name = "restricted_assignment_schemes", signature = (n_variants, patterns_by_component, *, order="by-groups", evaluation_budget=None))]
fn py_restricted_assignments(
    py: Python<'_>,
    #[pyo3(from_py_with = checked_extract)] n_variants: Vec<usize>,
    #[pyo3(from_py_with = checked_extract)] patterns_by_component: Vec<Vec<Vec<bool>>>,
    order: &str,
    #[pyo3(from_py_with = checked_extract)] evaluation_budget: Option<usize>,
) -> PyResult<Py<PyAny>> {
    to_python(
        py,
        &restricted_assignment_schemes(
            &n_variants,
            &patterns_by_component,
            assignment_order(order)?,
            evaluation_budget,
        )
        .map_err(native_error)?,
    )
}

/// Register maintained family interfaces. Removed persistent-cache and score-grouping interfaces are absent.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyAssignmentScheme>()?;
    module.add_class::<PyAssignmentIterator>()?;
    module.add_function(wrap_pyfunction!(iter_assignment_schemes, module)?)?;
    module.add_function(wrap_pyfunction!(assignment_schemes, module)?)?;
    module.add_function(wrap_pyfunction!(py_restricted_assignments, module)?)?;
    module.add_function(wrap_pyfunction!(py_enumerate_assignments, module)?)?;
    module.add_function(wrap_pyfunction!(py_optimize_family_runs, module)?)?;
    module.add_function(wrap_pyfunction!(py_group_intervals, module)?)?;
    module.add_function(wrap_pyfunction!(py_group_boxes, module)?)?;
    module.add_function(wrap_pyfunction!(py_common_bounds, module)?)?;
    module.add_function(wrap_pyfunction!(py_find_common_design, module)?)?;
    module.add_function(wrap_pyfunction!(group_regions, module)?)?;
    module.add_function(wrap_pyfunction!(py_component_commonality, module)?)?;
    module.add_function(wrap_pyfunction!(py_optimize_family, module)?)?;
    Ok(())
}
