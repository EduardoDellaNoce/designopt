//! Component solution spaces: layouts, component regions, sampling, trimming, and optimization.

use super::component_strategies::{PythonWholeTrimmer, cut_rank, pass_rank};
use super::dynamic_regions::{finish_native, take_region_error};
use super::evaluators::PythonEvaluator;
use super::regions::{
    PyCandidateRegion, geometry_options, measure_options, sampling_options, to_python,
    to_python_except,
};
use super::scalars::checked_extract;
use super::{
    BooleanArray1, PyDesignBox, PyDesignEvaluation, RealArray1, RealArray2, callback_failure,
    native_error,
};
use designopt_core::Result;
use designopt_regions::{
    CornerSearch, CornerTrimmingOptions, PlanarTrimmingOptions, ReferenceDesigns, Region,
};
use designopt_sso::component_strategies::{
    ComponentCutDiagnostic, ComponentCutRanker, ComponentPassDiagnostic, ComponentPassRanker,
    ComponentRankingStrategies, ComponentTrimmingStrategies, ComponentWholeTrimmer,
};
use designopt_sso::components::*;
use designopt_sso::{
    BoxSampler, GrowthAdaptation, LeannessPolicy, RandomProvenance, RequirementSpace,
    TrimmingOrderMode, TrimmingPasses,
};
use numpy::IntoPyArray;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::cell::RefCell;

/// Copy a sequence of region objects into native regions.
pub(super) fn region_values(regions: &Bound<'_, PyAny>) -> PyResult<Vec<Region>> {
    regions
        .try_iter()?
        .map(|value| {
            Ok(value?
                .extract::<PyRef<'_, PyCandidateRegion>>()?
                .inner
                .clone())
        })
        .collect()
}

/// Wrap native regions as Python region objects, in component order.
pub(super) fn regions_to_python<'py>(
    py: Python<'py>,
    regions: &[Region],
) -> PyResult<Bound<'py, PyList>> {
    let output = PyList::empty(py);
    for region in regions {
        output.append(PyCandidateRegion {
            inner: region.clone(),
        })?;
    }
    Ok(output)
}

/// An ordered partition of the design coordinates into components, with zero-based indices.
#[pyclass(name = "ComponentLayout", frozen, module = "designoptrs")]
#[derive(Clone)]
pub(super) struct PyComponentLayout {
    pub(super) inner: ComponentLayout,
}
#[pymethods]
impl PyComponentLayout {
    /// Create a layout from nonempty, disjoint index lists; each list keeps its coordinate order.
    ///
    /// With `require_complete=True` (the default) the components must cover every coordinate of `dimension`
    /// exactly once. `require_complete=False` accepts a partial layout; the component workflows that need a
    /// complete partition reject it before any work. Invalid indices raise `ValueError`.
    #[new]
    #[pyo3(signature = (indices, dimension, require_complete=true))]
    fn new(
        #[pyo3(from_py_with = checked_extract)] indices: Vec<Vec<usize>>,
        #[pyo3(from_py_with = checked_extract)] dimension: usize,
        #[pyo3(from_py_with = checked_extract)] require_complete: bool,
    ) -> PyResult<Self> {
        let inner = if require_complete {
            ComponentLayout::new(indices, dimension)
        } else {
            ComponentLayout::new_partial(indices, dimension)
        };
        Ok(Self {
            inner: inner.map_err(native_error)?,
        })
    }
    /// Return whether the layout must cover every coordinate exactly once.
    #[getter]
    fn require_complete(&self) -> bool {
        self.inner.require_complete()
    }
    /// Return a copy of the index lists.
    #[getter]
    fn indices(&self) -> Vec<Vec<usize>> {
        self.inner.indices().to_vec()
    }
    /// Return the number of coordinates of a complete design.
    #[getter]
    fn dimension(&self) -> usize {
        self.inner.dimension()
    }
    /// Return the number of components.
    #[getter]
    fn n_components(&self) -> usize {
        self.inner.n_components()
    }
    /// Return the coordinates of a full-design box that belong to one component, in the component order.
    fn project_box(
        &self,
        bounds: &PyDesignBox,
        #[pyo3(from_py_with = checked_extract)] component: usize,
    ) -> PyResult<PyDesignBox> {
        Ok(PyDesignBox {
            inner: self
                .inner
                .project_box(&bounds.inner, component)
                .map_err(native_error)?,
        })
    }
}

/// Parse a count schedule: None, one count, or a list whose last count repeats.
fn count_schedule(value: &Bound<'_, PyAny>) -> PyResult<Option<ComponentCountSchedule>> {
    if value.is_none() {
        return Ok(None);
    }
    if let Ok(dictionary) = value.cast::<PyDict>() {
        if dictionary.len() != 1 {
            return Err(PyValueError::new_err(
                "a count schedule needs exactly fixed or values",
            ));
        }
        if let Some(value) = dictionary.get_item("fixed")? {
            return Ok(Some(ComponentCountSchedule::Fixed(checked_extract(
                &value,
            )?)));
        }
        if let Some(value) = dictionary.get_item("values")? {
            return Ok(Some(ComponentCountSchedule::Values(checked_extract(
                &value,
            )?)));
        }
        return Err(PyValueError::new_err(
            "a count schedule needs fixed or values",
        ));
    }
    let numpy = PyModule::import(value.py(), "numpy")?;
    let dimensions: usize = numpy
        .call_method1("asarray", (value,))?
        .getattr("ndim")?
        .extract()?;
    if dimensions == 0 {
        Ok(Some(ComponentCountSchedule::Fixed(checked_extract(value)?)))
    } else {
        Ok(Some(ComponentCountSchedule::Values(checked_extract(
            value,
        )?)))
    }
}

/// The names of `reference_designs`, matched under the rule of `designopt_core::choice_names`.
const REFERENCE_DESIGNS_NAMES: &[&str] = &["all", "keep", "boundary", "center"];

/// Read `PlanarTrimmingOptions` overrides; an omitted key keeps the native default.
pub(super) fn planar_options(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<PlanarTrimmingOptions> {
    let mut options = PlanarTrimmingOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match name.as_str() {
                "reference_designs" => {
                    options.reference_designs = match designopt_core::choice!(
                        value.extract::<String>()?.as_str(),
                        REFERENCE_DESIGNS_NAMES
                    ) {
                        Some("all") => ReferenceDesigns::All,
                        Some("keep") => ReferenceDesigns::Keep,
                        Some("boundary") => ReferenceDesigns::Boundary,
                        Some("center") => ReferenceDesigns::Center,
                        _ => {
                            return Err(PyValueError::new_err(
                                designopt_core::choice_names::unknown_choice(
                                    "reference_designs",
                                    &value.to_string(),
                                    REFERENCE_DESIGNS_NAMES,
                                ),
                            ));
                        }
                    }
                }
                "trimming_slack" => options.trimming_slack = checked_extract(&value)?,
                "consider_only_keep_in_slack" => {
                    options.consider_only_keep_in_slack = checked_extract(&value)?
                }
                "normalize_variables" => options.normalize_variables = checked_extract(&value)?,
                "tolerance" => options.tolerance = checked_extract(&value)?,
                "maximum_candidates" => options.maximum_candidates = checked_extract(&value)?,
                "workers" => {
                    let count: usize = checked_extract(&value)?;
                    options.workers = designopt_core::parallel::WorkerCount::new(count)
                        .ok_or_else(|| {
                            PyValueError::new_err("planar_options workers must be positive")
                        })?;
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown planar_options option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// The names of `corners_to_test`, matched under the rule of `designopt_core::choice_names`.
const CORNERS_TO_TEST_NAMES: &[&str] = &["all", "away"];

/// Read `CornerTrimmingOptions` overrides; an omitted key keeps the native default.
pub(super) fn corner_options(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<CornerTrimmingOptions> {
    let mut options = CornerTrimmingOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match name.as_str() {
                "corners_to_test" => {
                    options.corners_to_test = match designopt_core::choice!(
                        value.extract::<String>()?.as_str(),
                        CORNERS_TO_TEST_NAMES
                    ) {
                        Some("all") => CornerSearch::All,
                        Some("away") => CornerSearch::Away,
                        _ => {
                            return Err(PyValueError::new_err(
                                designopt_core::choice_names::unknown_choice(
                                    "corners_to_test",
                                    &value.to_string(),
                                    CORNERS_TO_TEST_NAMES,
                                ),
                            ));
                        }
                    }
                }
                "trimming_slack" => options.trimming_slack = checked_extract(&value)?,
                "consider_only_keep_in_slack" => {
                    options.consider_only_keep_in_slack = checked_extract(&value)?
                }
                "normalize_variables" => options.normalize_variables = checked_extract(&value)?,
                "maximum_candidates" => options.maximum_candidates = checked_extract(&value)?,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown corner_options option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// The names of `ranking`, matched under the rule of `designopt_core::choice_names`.
const RANKING_NAMES: &[&str] = &["sample-counts", "viable-then-measure"];

/// Read `ComponentTrimmingOptions` overrides; an omitted key keeps the native default.
pub(super) fn trimming_options(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<ComponentTrimmingOptions> {
    let mut options = ComponentTrimmingOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match name.as_str() {
                "ranking" => {
                    options.ranking = match designopt_core::choice!(
                        value.extract::<String>()?.as_str(),
                        RANKING_NAMES
                    ) {
                        Some("sample-counts") => ComponentCutRanking::SampleCounts,
                        Some("viable-then-measure") => ComponentCutRanking::ViableThenMeasure,
                        _ => {
                            return Err(PyValueError::new_err(
                                designopt_core::choice_names::unknown_choice(
                                    "ranking",
                                    &value.to_string(),
                                    RANKING_NAMES,
                                ),
                            ));
                        }
                    }
                }
                "passes" => {
                    let choice = value.extract::<String>()?;
                    options.passes = TrimmingPasses::from_name(&choice).ok_or_else(|| {
                        PyValueError::new_err(designopt_core::choice_names::unknown_choice(
                            "passes",
                            &choice,
                            &TrimmingPasses::ALL.map(TrimmingPasses::as_str),
                        ))
                    })?;
                }
                "order" => {
                    let choice = value.extract::<String>()?;
                    options.order = TrimmingOrderMode::from_name(&choice).ok_or_else(|| {
                        PyValueError::new_err(designopt_core::choice_names::unknown_choice(
                            "order",
                            &choice,
                            &TrimmingOrderMode::ALL.map(TrimmingOrderMode::as_str),
                        ))
                    })?;
                }
                "maximum_passes" => options.maximum_passes = checked_extract(&value)?,
                "planar" => options.planar = planar_options(Some(value.cast::<PyDict>()?))?,
                "corner" => options.corner = corner_options(Some(value.cast::<PyDict>()?))?,
                "geometry_work" => {
                    options.geometry_work = geometry_options(Some(value.cast::<PyDict>()?))?
                }
                "measure" => options.measure = measure_options(Some(value.cast::<PyDict>()?))?,
                "retain_diagnostics" => options.retain_diagnostics = checked_extract(&value)?,
                "defer_leanness_updates" => {
                    options.defer_leanness_updates = checked_extract(&value)?
                }
                "leanness_order" => {
                    let choice = value.extract::<String>()?;
                    options.leanness_order =
                        TrimmingOrderMode::from_name(&choice).ok_or_else(|| {
                            PyValueError::new_err(designopt_core::choice_names::unknown_choice(
                                "leanness_order",
                                &choice,
                                &TrimmingOrderMode::ALL.map(TrimmingOrderMode::as_str),
                            ))
                        })?;
                }
                "workers" => {
                    let count: usize = checked_extract(&value)?;
                    options.workers = designopt_core::parallel::WorkerCount::new(count)
                        .ok_or_else(|| {
                            PyValueError::new_err("trimming_options workers must be positive")
                        })?;
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown trimming_options option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// The names of `shape_exploration` and `shape_consolidation`, matched under the rule of
/// `designopt_core::choice_names`.
const SHAPE_TYPE_NAMES: &[&str] = &["simple", "advanced"];

/// Read `ComponentSsoOptions` overrides.
///
/// An omitted key keeps the native default, and an unknown key raises `ValueError`.
///
/// A component run keeps no physical score, so the dictionary has no physical scoring keys.
pub(super) fn sso_options(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<ComponentSsoOptions> {
    let mut options = ComponentSsoOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match name.as_str() {
                "sample_schedule" => options.sample_schedule = count_schedule(&value)?,
                "exploration_samples" => options.exploration_samples = count_schedule(&value)?,
                "consolidation_samples" => options.consolidation_samples = count_schedule(&value)?,
                "minimum_padding_schedule" => {
                    options.minimum_padding_schedule = count_schedule(&value)?
                }
                "maximum_padding_schedule" => {
                    options.maximum_padding_schedule = count_schedule(&value)?
                }
                "maximum_exploration_evaluations" => {
                    options.maximum_exploration_evaluations = checked_extract(&value)?
                }
                "maximum_consolidation_evaluations" => {
                    options.maximum_consolidation_evaluations = checked_extract(&value)?
                }
                "fixed_exploration_iterations" => {
                    options.fixed_exploration_iterations = checked_extract(&value)?
                }
                "fixed_consolidation_iterations" => {
                    options.fixed_consolidation_iterations = checked_extract(&value)?
                }
                "consolidation_purity" => options.consolidation_purity = checked_extract(&value)?,
                "exploration_purity" => options.exploration_purity = checked_extract(&value)?,
                "exploration_geometry_tolerance" => {
                    options.exploration_geometry_tolerance = checked_extract(&value)?
                }
                "save_geometry_change" => options.save_geometry_change = checked_extract(&value)?,
                "do_not_adapt_on_full_purity" => {
                    options.do_not_adapt_on_full_purity = checked_extract(&value)?
                }
                "minimum_purity_for_adaptation" => {
                    options.minimum_purity_for_adaptation = checked_extract(&value)?
                }
                "maximum_purity_for_adaptation" => {
                    options.maximum_purity_for_adaptation = checked_extract(&value)?
                }
                "minimum_growth_factor" => options.minimum_growth_factor = checked_extract(&value)?,
                "maximum_growth_factor" => options.maximum_growth_factor = checked_extract(&value)?,
                "growth_adaptation" => {
                    let choice = value.extract::<String>()?;
                    options.growth_adaptation =
                        GrowthAdaptation::from_name(&choice).ok_or_else(|| {
                            PyValueError::new_err(designopt_core::choice_names::unknown_choice(
                                "growth_adaptation",
                                &choice,
                                &GrowthAdaptation::ALL.map(GrowthAdaptation::as_str),
                            ))
                        })?;
                }
                "minimum_growth_exponent" => {
                    options.minimum_growth_exponent = checked_extract(&value)?
                }
                "apply_leanness" => {
                    let choice = value.extract::<String>()?;
                    options.apply_leanness =
                        LeannessPolicy::from_name(&choice).ok_or_else(|| {
                            PyValueError::new_err(designopt_core::choice_names::unknown_choice(
                                "apply_leanness",
                                &choice,
                                &LeannessPolicy::ALL.map(LeannessPolicy::as_str),
                            ))
                        })?;
                }
                "use_padding" => options.use_padding = checked_extract(&value)?,
                "minimum_padding" => options.minimum_padding = checked_extract(&value)?,
                "maximum_padding" => options.maximum_padding = checked_extract(&value)?,
                "shape_exploration" => {
                    options.shape_exploration = if value.is_none() {
                        None
                    } else {
                        Some(
                            match designopt_core::choice!(
                                value.extract::<String>()?.as_str(),
                                SHAPE_TYPE_NAMES
                            ) {
                                Some("simple") => ComponentShapeType::Simple,
                                Some("advanced") => ComponentShapeType::Advanced,
                                _ => {
                                    return Err(PyValueError::new_err(
                                        designopt_core::choice_names::unknown_choice(
                                            "shape_exploration",
                                            &value.to_string(),
                                            SHAPE_TYPE_NAMES,
                                        ),
                                    ));
                                }
                            },
                        )
                    }
                }
                "shape_consolidation" => {
                    options.shape_consolidation = if value.is_none() {
                        None
                    } else {
                        Some(
                            match designopt_core::choice!(
                                value.extract::<String>()?.as_str(),
                                SHAPE_TYPE_NAMES
                            ) {
                                Some("simple") => ComponentShapeType::Simple,
                                Some("advanced") => ComponentShapeType::Advanced,
                                _ => {
                                    return Err(PyValueError::new_err(
                                        designopt_core::choice_names::unknown_choice(
                                            "shape_consolidation",
                                            &value.to_string(),
                                            SHAPE_TYPE_NAMES,
                                        ),
                                    ));
                                }
                            },
                        )
                    }
                }
                "shape_samples_useful_exploration" => {
                    options.shape_samples_useful_exploration = checked_extract(&value)?
                }
                "shape_samples_useful_consolidation" => {
                    options.shape_samples_useful_consolidation = checked_extract(&value)?
                }
                "reuse_previous_samples" => {
                    options.reuse_previous_samples = checked_extract(&value)?
                }
                "maximum_reused_samples" => {
                    options.maximum_reused_samples = checked_extract(&value)?
                }
                "retain_padding_samples" => {
                    options.retain_padding_samples = checked_extract(&value)?
                }
                "retain_shape_samples" => options.retain_shape_samples = checked_extract(&value)?,
                "retain_trimming_samples" => {
                    options.retain_trimming_samples = checked_extract(&value)?
                }
                "requirement_space" => {
                    let choice = value.extract::<String>()?;
                    options.requirement_space =
                        RequirementSpace::from_name(&choice).ok_or_else(|| {
                            PyValueError::new_err(designopt_core::choice_names::unknown_choice(
                                "requirement_space",
                                &choice,
                                &RequirementSpace::ALL.map(RequirementSpace::as_str),
                            ))
                        })?;
                }
                "number_samples" => options.number_samples = checked_extract(&value)?,
                "maximum_iterations" => options.maximum_iterations = checked_extract(&value)?,
                "maximum_exploration_iterations" => {
                    options.maximum_exploration_iterations = checked_extract(&value)?
                }
                "maximum_consolidation_iterations" => {
                    options.maximum_consolidation_iterations = checked_extract(&value)?
                }
                "maximum_function_evaluations" => {
                    options.maximum_function_evaluations = checked_extract(&value)?
                }
                "growth_rate" => options.growth_rate = checked_extract(&value)?,
                "adaptive_growth" => options.adaptive_growth = checked_extract(&value)?,
                "minimum_growth_rate" => options.minimum_growth_rate = checked_extract(&value)?,
                "maximum_growth_rate" => options.maximum_growth_rate = checked_extract(&value)?,
                "target_accepted_fraction" => {
                    options.target_accepted_fraction = checked_extract(&value)?
                }
                "minimum_purity_reset" => options.minimum_purity_reset = checked_extract(&value)?,
                "performance_scoring" => {
                    options.performance_scoring =
                        super::sso::scoring_from_python(value.cast::<PyDict>()?)?
                }
                "performance_weights" => {
                    options.performance_weights = if value.is_none() {
                        None
                    } else {
                        super::scalar_or_vector(
                            Some(value.extract::<super::RealArrayDyn>()?),
                            "performance_weights",
                        )?
                    }
                }
                "sampling" => options.sampling = sampling_options(Some(value.cast::<PyDict>()?))?,
                "trimming" => options.trimming = trimming_options(Some(value.cast::<PyDict>()?))?,
                "retain_iterations" => options.retain_iterations = checked_extract(&value)?,
                "retain_samples" => options.retain_samples = checked_extract(&value)?,
                "retain_evaluations" => options.retain_evaluations = checked_extract(&value)?,
                "retain_regions" => options.retain_regions = checked_extract(&value)?,
                "retain_trimming" => options.retain_trimming = checked_extract(&value)?,
                "save_evaluation_metadata" => {
                    options.save_evaluation_metadata = checked_extract(&value)?
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown sso_options option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Copy a trimming result to a dict, with the regions as Python region objects.
///
/// Each converter below serializes the native record once; the region fields are None placeholders in that
/// serialization (`to_python_except`), so the keys keep the native field order. The key
/// `all_requested_exclusions_removed` is True when `residual_exclusion_indices` is empty.
pub(super) fn trim_to_python<'py>(
    py: Python<'py>,
    result: &ComponentTrimResult,
) -> PyResult<Bound<'py, PyDict>> {
    let record = to_python_except(py, result, &["candidate_regions"])?
        .into_bound(py)
        .cast_into::<PyDict>()?;
    record.set_item(
        "candidate_regions",
        regions_to_python(py, &result.candidate_regions)?,
    )?;
    record.set_item(
        "all_requested_exclusions_removed",
        result.all_requested_exclusions_removed(),
    )?;
    Ok(record)
}

/// Copy a leanness result to a dict, with the selected regions as Python region objects.
fn lean_to_python<'py>(
    py: Python<'py>,
    result: &ComponentLeannessResult,
) -> PyResult<Bound<'py, PyDict>> {
    let record = to_python_except(py, result, &["candidate_regions"])?
        .into_bound(py)
        .cast_into::<PyDict>()?;
    record.set_item(
        "candidate_regions",
        regions_to_python(py, &result.candidate_regions)?,
    )?;
    Ok(record)
}

/// Copy one iteration record: counts and timings, with None for each disabled optional record.
///
/// `all_requested_exclusions_removed` is True or False after a trim and None when trimming did not run.
fn iteration_to_python<'py>(
    py: Python<'py>,
    result: &ComponentIterationRecord,
) -> PyResult<Bound<'py, PyDict>> {
    let record = to_python_except(
        py,
        result,
        &[
            "regions_before",
            "regions_after",
            "evaluation",
            "trimming",
            "leanness",
        ],
    )?
    .into_bound(py)
    .cast_into::<PyDict>()?;
    record.set_item(
        "regions_before",
        result
            .regions_before
            .as_ref()
            .map(|value| regions_to_python(py, value))
            .transpose()?,
    )?;
    record.set_item(
        "regions_after",
        result
            .regions_after
            .as_ref()
            .map(|value| regions_to_python(py, value))
            .transpose()?,
    )?;
    record.set_item(
        "evaluation",
        result.evaluation.as_ref().map(|value| PyDesignEvaluation {
            inner: value.clone(),
        }),
    )?;
    record.set_item(
        "evaluation_metadata",
        super::metadata_to_python(py, result.evaluation_metadata.as_ref())?,
    )?;
    record.set_item(
        "all_requested_exclusions_removed",
        result.all_requested_exclusions_removed(),
    )?;
    record.set_item(
        "trimming",
        result
            .trimming
            .as_ref()
            .map(|value| trim_to_python(py, value))
            .transpose()?,
    )?;
    record.set_item(
        "leanness",
        result
            .leanness
            .as_ref()
            .map(|value| lean_to_python(py, value))
            .transpose()?,
    )?;
    Ok(record)
}

/// Copy a component run result: final regions, termination, work counters, and the requested diagnostics.
pub(super) fn result_to_python<'py>(
    py: Python<'py>,
    result: &ComponentOptimizationResult,
) -> PyResult<Bound<'py, PyDict>> {
    let record = to_python_except(
        py,
        result,
        &[
            "candidate_regions",
            "initial_regions",
            "design_space",
            "component_layout",
            "final_leanness",
            "iterations",
        ],
    )?
    .into_bound(py)
    .cast_into::<PyDict>()?;
    record.set_item(
        "candidate_regions",
        regions_to_python(py, &result.candidate_regions)?,
    )?;
    record.set_item(
        "initial_regions",
        regions_to_python(py, &result.initial_regions)?,
    )?;
    record.set_item(
        "design_space",
        PyDesignBox {
            inner: result.design_space.clone(),
        },
    )?;
    record.set_item(
        "component_layout",
        PyComponentLayout {
            inner: result.component_layout.clone(),
        },
    )?;
    record.set_item(
        "final_leanness",
        result
            .final_leanness
            .as_ref()
            .map(|value| lean_to_python(py, value))
            .transpose()?,
    )?;
    let iterations = PyList::empty(py);
    for iteration in &result.iterations {
        iterations.append(iteration_to_python(py, iteration)?)?;
    }
    record.set_item("iterations", iterations)?;
    record.set_item(
        "evaluator_snapshot",
        super::metadata_to_python(py, result.evaluator_snapshot.as_ref())?,
    )?;
    Ok(record)
}

/// Return the default `ComponentSsoOptions` as a dict; optional phase limits stay unresolved (None).
#[pyfunction]
fn component_sso_defaults(py: Python<'_>) -> PyResult<Py<PyAny>> {
    to_python(py, &ComponentSsoOptions::default())
}

/// Return the (exploration, consolidation) iteration counts that the planner resolves from `options`.
///
/// Two explicit phase limits stay as given. Otherwise the total (`maximum_iterations`, default 40) is split
/// evenly, or the explicit phase limit is subtracted from it. Evaluation caps do not change the counts.
/// Raises `ValueError` for invalid options.
#[pyfunction(signature = (*, options=None))]
fn component_phase_iterations(options: Option<&Bound<'_, PyDict>>) -> PyResult<(usize, usize)> {
    sso_options(options)?
        .phase_iterations()
        .map_err(native_error)
}

/// The region kind names, matched under the rule of `designopt_core::choice_names`.
const REGION_KIND_NAMES: &[&str] = &["bounding-box", "convex-hull", "planar", "corner-removal"];

/// Read one region kind per component. None selects bounding boxes for every component.
fn region_kinds(kinds: Option<Vec<String>>, count: usize) -> PyResult<Vec<ComponentRegionKind>> {
    kinds
        .unwrap_or_else(|| vec!["bounding-box".into(); count])
        .iter()
        .map(
            |kind| match designopt_core::choice!(kind, REGION_KIND_NAMES) {
                Some("bounding-box") => Ok(ComponentRegionKind::BoundingBox),
                Some("convex-hull") => Ok(ComponentRegionKind::ConvexHull),
                Some("planar") => Ok(ComponentRegionKind::Planar),
                Some("corner-removal") => Ok(ComponentRegionKind::CornerRemoval),
                _ => Err(PyValueError::new_err(
                    designopt_core::choice_names::unknown_choice(
                        "region kind",
                        kind,
                        REGION_KIND_NAMES,
                    ),
                )),
            },
        )
        .collect()
}

/// Create one region per component from a finite seed box inside a finite domain box.
///
/// `kinds` holds one region kind per component ("bounding-box", "convex-hull", "planar", or
/// "corner-removal"); None selects "bounding-box" for every component. `layout` must be complete.
#[pyfunction(name = "initialize_component_regions", signature = (initial, domain, layout, kinds=None, *, geometry_work=None))]
fn py_initialize<'py>(
    py: Python<'py>,
    initial: &PyDesignBox,
    domain: &PyDesignBox,
    layout: &PyComponentLayout,
    #[pyo3(from_py_with = checked_extract)] kinds: Option<Vec<String>>,
    geometry_work: Option<&Bound<'_, PyDict>>,
) -> PyResult<Bound<'py, PyList>> {
    let kinds = region_kinds(kinds, layout.inner.n_components())?;
    regions_to_python(
        py,
        &initialize_component_regions(
            &initial.inner,
            &domain.inner,
            &layout.inner,
            &kinds,
            &geometry_options(geometry_work)?,
        )
        .map_err(native_error)?,
    )
}

/// Find a component solution space: grow, sample, evaluate, and trim a Cartesian product of component regions.
///
/// Parameters:
/// - `evaluator(samples)` receives a float64 array with one design per row and returns a `DesignEvaluation`.
///   A `NativeEvaluator` runs without a Python call, with the same results and errors.
/// - `initial_regions` holds one region per component of `layout`, inside the finite `domain` box.
/// - `options` holds `ComponentSsoOptions` keys (see `component_sso_defaults`); `seed` (default 0) seeds the
///   native random stream.
/// - `progress(record)` receives each iteration record and returns a bool; True requests a normal stop.
/// - `trimmer`, `cut_ranker`, `component_ranker`, and `pass_ranker` replace parts of the trimming, as in
///   `trim_components_with_strategies`. The native code validates containment and membership.
/// - `ordering(scores)` and `leanness_ordering(scores)` receive the scores of the selected rows and return a
///   list of removal orders: each is a permutation of zero-based indices into those rows. An empty list
///   requests no trimming pass.
/// - `geometry_change(previous_regions, current_regions)` returns the geometry change as a float.
/// - `evaluator_snapshot(evaluator)` is called once before the first batch, also when no batch runs; its
///   return value is the result key `evaluator_snapshot`, by identity.
///
/// Returns the counts, the termination, the geometry status, the final regions, and the optional
/// diagnostics. Sampled designs cannot certify that the designs between them are good. The first exception
/// of a callback propagates unchanged.
#[pyfunction(name = "optimize_components", signature = (evaluator, initial_regions, domain, layout, *, options=None, seed=0, progress=None, trimmer=None, cut_ranker=None, component_ranker=None, pass_ranker=None, ordering=None, leanness_ordering=None, geometry_change=None, evaluator_snapshot=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Python keywords expose distinct model, geometry, and callback controls."
)]
fn py_optimize_components<'py>(
    py: Python<'py>,
    evaluator: Bound<'py, PyAny>,
    initial_regions: &Bound<'py, PyAny>,
    domain: &PyDesignBox,
    layout: &PyComponentLayout,
    options: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with = checked_extract)] seed: u64,
    progress: Option<Bound<'py, PyAny>>,
    trimmer: Option<Bound<'py, PyAny>>,
    cut_ranker: Option<Bound<'py, PyAny>>,
    component_ranker: Option<Bound<'py, PyAny>>,
    pass_ranker: Option<Bound<'py, PyAny>>,
    ordering: Option<Bound<'py, PyAny>>,
    leanness_ordering: Option<Bound<'py, PyAny>>,
    geometry_change: Option<Bound<'py, PyAny>>,
    evaluator_snapshot: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let start = ComponentStart::Regions(region_values(initial_regions)?);
    run_components(
        py,
        evaluator,
        start,
        domain,
        layout,
        options,
        seed,
        ComponentHooks {
            progress,
            trimmer,
            cut_ranker,
            component_ranker,
            pass_ranker,
            ordering,
            leanness_ordering,
            geometry_change,
            evaluator_snapshot,
        },
    )
}

/// Run `optimize_components` from a finite seed box `initial` and one region kind per component.
///
/// `kinds` is that of `initialize_component_regions`. The seed defines no earlier solution space, so the
/// first accepted batch makes no geometry comparison and cannot converge. The other parameters are those of
/// `optimize_components`.
#[pyfunction(name = "optimize_components_from_box", signature = (evaluator, initial, domain, layout, *, kinds=None, options=None, seed=0, progress=None, trimmer=None, cut_ranker=None, component_ranker=None, pass_ranker=None, ordering=None, leanness_ordering=None, geometry_change=None, evaluator_snapshot=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Python keywords expose distinct model, geometry, and callback controls."
)]
fn py_optimize_components_from_box<'py>(
    py: Python<'py>,
    evaluator: Bound<'py, PyAny>,
    initial: &PyDesignBox,
    domain: &PyDesignBox,
    layout: &PyComponentLayout,
    #[pyo3(from_py_with = checked_extract)] kinds: Option<Vec<String>>,
    options: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with = checked_extract)] seed: u64,
    progress: Option<Bound<'py, PyAny>>,
    trimmer: Option<Bound<'py, PyAny>>,
    cut_ranker: Option<Bound<'py, PyAny>>,
    component_ranker: Option<Bound<'py, PyAny>>,
    pass_ranker: Option<Bound<'py, PyAny>>,
    ordering: Option<Bound<'py, PyAny>>,
    leanness_ordering: Option<Bound<'py, PyAny>>,
    geometry_change: Option<Bound<'py, PyAny>>,
    evaluator_snapshot: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let start = ComponentStart::SeedBox {
        initial: initial.inner.clone(),
        kinds: region_kinds(kinds, layout.inner.n_components())?,
    };
    run_components(
        py,
        evaluator,
        start,
        domain,
        layout,
        options,
        seed,
        ComponentHooks {
            progress,
            trimmer,
            cut_ranker,
            component_ranker,
            pass_ranker,
            ordering,
            leanness_ordering,
            geometry_change,
            evaluator_snapshot,
        },
    )
}

/// The start of a component run: prepared regions, or a numeric seed box with one region kind per component.
enum ComponentStart {
    Regions(Vec<designopt_regions::Region>),
    SeedBox {
        initial: designopt_core::DesignBox,
        kinds: Vec<ComponentRegionKind>,
    },
}

/// Optional Python callbacks of one component run. `None` selects the native built-in choice.
struct ComponentHooks<'py> {
    progress: Option<Bound<'py, PyAny>>,
    trimmer: Option<Bound<'py, PyAny>>,
    cut_ranker: Option<Bound<'py, PyAny>>,
    component_ranker: Option<Bound<'py, PyAny>>,
    pass_ranker: Option<Bound<'py, PyAny>>,
    ordering: Option<Bound<'py, PyAny>>,
    leanness_ordering: Option<Bound<'py, PyAny>>,
    geometry_change: Option<Bound<'py, PyAny>>,
    /// Called once as `evaluator_snapshot(evaluator)` before the first batch.
    evaluator_snapshot: Option<Bound<'py, PyAny>>,
}

/// Run a component optimization from one start, with the optional Python hooks.
#[allow(
    clippy::too_many_arguments,
    reason = "The evaluator, the start, the domain, the layout, the options, the seed, and the hooks are independent."
)]
fn run_components<'py>(
    py: Python<'py>,
    evaluator: Bound<'py, PyAny>,
    start: ComponentStart,
    domain: &PyDesignBox,
    layout: &PyComponentLayout,
    options: Option<&Bound<'py, PyDict>>,
    seed: u64,
    hooks: ComponentHooks<'py>,
) -> PyResult<Bound<'py, PyDict>> {
    let ComponentHooks {
        progress,
        trimmer,
        cut_ranker,
        component_ranker,
        pass_ranker,
        ordering,
        leanness_ordering,
        geometry_change,
        evaluator_snapshot,
    } = hooks;
    let options = sso_options(options)?;
    let errors = RefCell::new(None);
    let returned_regions = RefCell::new(Vec::new());
    // A NativeEvaluator runs natively; any other callable is called through Python.
    let mut evaluator =
        PythonEvaluator::new(py, evaluator, &errors)?.with_snapshot(evaluator_snapshot)?;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut observed = |record: &ComponentIterationRecord| {
        let result = iteration_to_python(py, record)
            .and_then(|value| {
                progress
                    .as_ref()
                    .expect("supplied progress callback")
                    .call1((value,))
            })
            .and_then(|value| checked_extract::<bool>(&value));
        match result {
            Ok(stop) => stop,
            Err(error) => {
                let _: Result<()> = callback_failure(&errors, error);
                true
            }
        }
    };
    let mut whole = trimmer.map(|callback| PythonWholeTrimmer {
        callback,
        errors: &errors,
        returned_regions: &returned_regions,
    });
    let mut cut = |value: &mut ComponentCutDiagnostic<'_>| {
        cut_rank(
            cut_ranker.as_ref().expect("supplied cut ranker"),
            value,
            &errors,
        )
    };
    let mut component = |value: &mut ComponentCutDiagnostic<'_>| {
        cut_rank(
            component_ranker
                .as_ref()
                .expect("supplied component ranker"),
            value,
            &errors,
        )
    };
    let mut pass = |value: &mut ComponentPassDiagnostic<'_>| {
        pass_rank(
            pass_ranker.as_ref().expect("supplied pass ranker"),
            value,
            &errors,
        )
    };
    let mut order = |scores: ndarray::ArrayView1<'_, f64>| {
        let result = ordering
            .as_ref()
            .expect("supplied ordering callback")
            .call1((scores.to_owned().into_pyarray(py),))
            .and_then(|value| checked_extract::<Vec<Vec<usize>>>(&value));
        match result {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let mut leanness_order = |scores: ndarray::ArrayView1<'_, f64>| {
        let result = leanness_ordering
            .as_ref()
            .expect("supplied leanness ordering callback")
            .call1((scores.to_owned().into_pyarray(py),))
            .and_then(|value| checked_extract::<Vec<Vec<usize>>>(&value));
        match result {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let mut geometry = |previous: &[designopt_regions::Region],
                        current: &[designopt_regions::Region]| {
        let result = regions_to_python(py, previous)
            .and_then(|old| {
                geometry_change
                    .as_ref()
                    .expect("supplied geometry-change callback")
                    .call1((old, regions_to_python(py, current)?))
            })
            .and_then(|value| checked_extract::<f64>(&value));
        match result {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let mut callbacks = ComponentSsoCallbacks {
        progress: progress
            .as_ref()
            .map(|_| &mut observed as &mut ComponentProgress<'_>),
        ordering: ordering
            .as_ref()
            .map(|_| &mut order as &mut dyn designopt_sso::BoxOrdering),
        leanness_ordering: leanness_ordering
            .as_ref()
            .map(|_| &mut leanness_order as &mut dyn designopt_sso::BoxOrdering),
        geometry_change: geometry_change
            .as_ref()
            .map(|_| &mut geometry as &mut ComponentGeometryChange<'_>),
        trimming: ComponentTrimmingStrategies {
            trimmer: whole
                .as_mut()
                .map(|value| value as &mut dyn ComponentWholeTrimmer),
            rankings: ComponentRankingStrategies {
                cut: cut_ranker
                    .as_ref()
                    .map(|_| &mut cut as &mut ComponentCutRanker<'_>),
                component: component_ranker
                    .as_ref()
                    .map(|_| &mut component as &mut ComponentCutRanker<'_>),
                pass: pass_ranker
                    .as_ref()
                    .map(|_| &mut pass as &mut ComponentPassRanker<'_>),
            },
        },
        ..ComponentSsoCallbacks::default()
    };
    let result = match &start {
        ComponentStart::Regions(regions) => optimize_components_with_callbacks(
            &mut evaluator,
            regions,
            &domain.inner,
            &layout.inner,
            &options,
            &mut rng,
            &mut callbacks,
        ),
        ComponentStart::SeedBox { initial, kinds } => optimize_components_from_box(
            &mut evaluator,
            initial,
            &domain.inner,
            &layout.inner,
            kinds,
            &options,
            &mut rng,
            &mut callbacks,
        ),
    };
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    if let Some(error) = take_region_error(returned_regions.borrow().iter()) {
        return Err(error);
    }
    let start_regions: &[designopt_regions::Region] = match &start {
        ComponentStart::Regions(regions) => regions,
        ComponentStart::SeedBox { .. } => &[],
    };
    let mut result = finish_native(result, start_regions)?;
    result.random_provenance = Some(RandomProvenance {
        algorithm: "ChaCha8Rng (rand_chacha 0.9)".into(),
        seed,
    });
    result_to_python(py, &result)
}

/// Trim component regions so that they exclude unwanted evaluated designs.
///
/// `samples` holds finite full designs, one per row. `acceptable`, `useful` (Boolean), and `scores` (float)
/// hold one entry per row. `options` holds `ComponentTrimmingOptions` keys; `seed` (default 0) seeds the
/// native random stream. Returns the trimmed regions, the rows that remain excluded, whether the search is
/// complete, the geometry status, and the optional cut records.
#[pyfunction(name = "trim_components", signature = (regions, layout, samples, acceptable, useful, scores, *, options=None, seed=0))]
#[allow(
    clippy::too_many_arguments,
    reason = "The aligned numerical evidence has distinct documented meanings."
)]
fn py_trim_components<'py>(
    py: Python<'py>,
    regions: &Bound<'py, PyAny>,
    layout: &PyComponentLayout,
    samples: RealArray2,
    acceptable: BooleanArray1,
    useful: BooleanArray1,
    scores: RealArray1,
    options: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with = checked_extract)] seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let owned_regions = region_values(regions)?;
    trim_to_python(
        py,
        &finish_native(
            trim_components(
                &owned_regions,
                &layout.inner,
                samples.as_array(),
                acceptable.0.view(),
                useful.0.view(),
                scores.as_array(),
                &trimming_options(options)?,
                &mut ChaCha8Rng::seed_from_u64(seed),
            ),
            &owned_regions,
        )?,
    )
}

/// Sample full designs whose component coordinates lie in each component region, one component at a time.
///
/// Each component samples its own region independently. When a work cap stops the sampling, the result holds
/// the partial rows and the proposal and filler counts. A dynamic region provider can have a distribution
/// that is not uniform or not independent.
///
/// `sample_design_space=True` proposes in each region's outer bounds instead of its sampling box.
/// `maximum_evaluations_per_component` (positive or None) caps the membership rows of one component.
/// `require_complete_component_partition=False` accepts a partial layout; the uncovered columns are NaN.
/// `sampler(bounds, count, seed)` (default None: uniform proposals) is a custom base sampler: it returns
/// `(count, box width)` finite rows inside the proposal box of one component, for every proposal and padding
/// filler. Rejection keeps the sampler distribution restricted to the region, so only a uniform sampler gives
/// uniform samples.
#[pyfunction(name = "sample_individual_feasible", signature = (regions, layout, count, *, options=None, seed=0, sample_design_space=false, maximum_evaluations_per_component=None, require_complete_component_partition=true, sampler=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Keep independent Python keyword controls explicit."
)]
fn py_sample_components(
    py: Python<'_>,
    regions: &Bound<'_, PyAny>,
    layout: &PyComponentLayout,
    #[pyo3(from_py_with = checked_extract)] count: usize,
    options: Option<&Bound<'_, PyDict>>,
    #[pyo3(from_py_with = checked_extract)] seed: u64,
    #[pyo3(from_py_with = checked_extract)] sample_design_space: bool,
    #[pyo3(from_py_with = checked_extract)] maximum_evaluations_per_component: Option<usize>,
    #[pyo3(from_py_with = checked_extract)] require_complete_component_partition: bool,
    sampler: Option<Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let owned_regions = region_values(regions)?;
    let individual = IndividualSamplingOptions {
        sample_design_space,
        maximum_evaluations_per_component,
        require_complete_component_partition,
    };
    let options = sampling_options(options)?;
    let errors = RefCell::new(None);
    let mut sampler = base_sampler(sampler, &errors)?;
    let result = sample_individual_feasible_with(
        &owned_regions,
        &layout.inner,
        count,
        &mut ChaCha8Rng::seed_from_u64(seed),
        &options,
        &individual,
        sampler.as_mut().map(|value| value as &mut dyn BoxSampler),
    );
    drop(sampler);
    if let Some(error) = errors.into_inner() {
        return Err(error);
    }
    to_python(py, &finish_native(result, &owned_regions)?)
}

/// Adapt an optional Python base sampler `(bounds, count, seed) -> rows`; None selects uniform proposals.
///
/// The adapter keeps the first Python exception in `errors`. A value that is not callable raises `TypeError`.
fn base_sampler<'a, 'py>(
    sampler: Option<Bound<'py, PyAny>>,
    errors: &'a RefCell<Option<PyErr>>,
) -> PyResult<Option<super::sso::PythonSampler<'a, 'py>>> {
    sampler
        .map(|callback| {
            if !callback.is_callable() {
                return Err(PyTypeError::new_err("sampler must be callable or None"));
            }
            Ok(super::sso::PythonSampler { callback, errors })
        })
        .transpose()
}

/// Rejection-sample complete designs that lie inside every component region at once.
///
/// Each proposed design draws every component in its proposal box, and the design is kept only when every
/// component region accepts it. The designs are joint uniform draws in the product, at the cost of the product
/// of the component acceptance rates. Each proposed design counts one membership test per component.
/// `options["maximum_refill_batch_size"]` caps each refill. A work limit returns no partial rows.
/// `sample_design_space=True` proposes in each region's outer bounds instead of its sampling box.
/// `sampler(bounds, count, seed)` (default None: uniform proposals) is a custom base sampler of the complete
/// proposal designs in the combined proposal box; it returns `(count, dimension)` finite rows inside that box.
#[pyfunction(name = "sample_all_feasible", signature = (regions, layout, count, *, options=None, sample_design_space=false, seed=0, sampler=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Keep independent Python keyword controls explicit."
)]
fn py_sample_all_feasible(
    py: Python<'_>,
    regions: &Bound<'_, PyAny>,
    layout: &PyComponentLayout,
    #[pyo3(from_py_with = checked_extract)] count: usize,
    options: Option<&Bound<'_, PyDict>>,
    #[pyo3(from_py_with = checked_extract)] sample_design_space: bool,
    #[pyo3(from_py_with = checked_extract)] seed: u64,
    sampler: Option<Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let owned_regions = region_values(regions)?;
    let options = sampling_options(options)?;
    let errors = RefCell::new(None);
    let mut sampler = base_sampler(sampler, &errors)?;
    let result = sample_all_feasible_with(
        &owned_regions,
        &layout.inner,
        count,
        &mut ChaCha8Rng::seed_from_u64(seed),
        &options,
        &JointSamplingOptions {
            sample_design_space,
        },
        sampler.as_mut().map(|value| value as &mut dyn BoxSampler),
    );
    drop(sampler);
    if let Some(error) = errors.into_inner() {
        return Err(error);
    }
    to_python(py, &finish_native(result, &owned_regions)?)
}

/// Build auxiliary full-design rows that trace the shape of each component region, without a model call.
///
/// `shape_type` "simple" fills the other coordinates uniformly; "advanced" (default) inserts the shape of each
/// component into designs that lie inside the regions of the other components. The rows need not lie in the
/// product of the regions, and they are not evaluated.
#[pyfunction(name = "sample_component_shapes", signature = (regions, layout, *, shape_type="advanced", options=None, seed=0))]
fn py_sample_shapes(
    py: Python<'_>,
    regions: &Bound<'_, PyAny>,
    layout: &PyComponentLayout,
    shape_type: &str,
    options: Option<&Bound<'_, PyDict>>,
    #[pyo3(from_py_with = checked_extract)] seed: u64,
) -> PyResult<Py<PyAny>> {
    let kind = match designopt_core::choice!(shape_type, ["simple", "advanced"]) {
        Some("simple") => ComponentShapeType::Simple,
        Some("advanced") => ComponentShapeType::Advanced,
        _ => {
            return Err(PyValueError::new_err(
                "shape_type must be simple or advanced",
            ));
        }
    };
    let owned_regions = region_values(regions)?;
    to_python(
        py,
        &finish_native(
            sample_component_shapes(
                &owned_regions,
                &layout.inner,
                kind,
                &mut ChaCha8Rng::seed_from_u64(seed),
                &sampling_options(options)?,
            ),
            &owned_regions,
        )?,
    )
}

/// Register the component bindings.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyComponentLayout>()?;
    module.add_function(wrap_pyfunction!(component_sso_defaults, module)?)?;
    module.add_function(wrap_pyfunction!(component_phase_iterations, module)?)?;
    module.add_function(wrap_pyfunction!(py_initialize, module)?)?;
    module.add_function(wrap_pyfunction!(py_optimize_components, module)?)?;
    module.add_function(wrap_pyfunction!(py_optimize_components_from_box, module)?)?;
    module.add_function(wrap_pyfunction!(py_trim_components, module)?)?;
    module.add_function(wrap_pyfunction!(py_sample_components, module)?)?;
    module.add_function(wrap_pyfunction!(py_sample_all_feasible, module)?)?;
    module.add_function(wrap_pyfunction!(py_sample_shapes, module)?)?;
    module.add_function(wrap_pyfunction!(py_make_components_lean, module)?)?;
    Ok(())
}

/// Trim component regions to remove the evaluated rows that are not useful.
///
/// Every evaluated row that is both acceptable and useful at the start stays inside.
///
/// `is_auxiliary` marks shape and padding rows; they are neither kept nor removed on purpose. The other
/// parameters are those of `trim_components`. Returns the cuts and the rows that remain.
#[pyfunction(name = "make_components_lean", signature = (regions, layout, samples, acceptable, useful, scores, is_auxiliary, *, options=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Aligned evaluated and auxiliary evidence have independent mathematical meanings."
)]
fn py_make_components_lean<'py>(
    py: Python<'py>,
    regions: &Bound<'py, PyAny>,
    layout: &PyComponentLayout,
    samples: RealArray2,
    acceptable: BooleanArray1,
    useful: BooleanArray1,
    scores: RealArray1,
    is_auxiliary: BooleanArray1,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let data = ComponentTrimData {
        samples: samples.0,
        acceptable: acceptable.0,
        useful: useful.0,
        score: scores.0,
        is_auxiliary: is_auxiliary.0,
    };
    let owned_regions = region_values(regions)?;
    lean_to_python(
        py,
        &finish_native(
            make_components_lean(
                &owned_regions,
                &layout.inner,
                &data,
                &trimming_options(options)?,
            ),
            &owned_regions,
        )?,
    )
}
