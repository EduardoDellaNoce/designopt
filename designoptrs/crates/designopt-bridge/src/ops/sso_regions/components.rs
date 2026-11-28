//! Native components options and operation handlers.

use super::component_strategies::{HostWholeTrimmer, cut_rank, pass_rank};
use super::dynamic_regions::scoped;
use super::evaluators::Evaluator;
use super::regions::{geometry_options, measure_options, sampling_options};
use super::regions::{region_values, regions_value};
use super::shared::*;
use super::sso::HostSampler;
use crate::ops::evidence::{array_value, to_value, to_value_replacing};
use crate::*;
use designopt_regions::{
    CornerSearch, CornerTrimmingOptions, PlanarTrimmingOptions, ReferenceDesigns,
};
use designopt_sso::component_strategies::*;
use designopt_sso::components::*;
use designopt_sso::{BoxOrdering, BoxSampler, RandomProvenance};
use designopt_sso::{
    GrowthAdaptation, LeannessPolicy, RequirementSpace, TrimmingOrderMode, TrimmingPasses,
};
use ndarray::{Array1, ArrayView1};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Parse an optional fixed or repeat-last count schedule without numeric-to-integer coercion.
fn count_schedule(value: &Value) -> BridgeResult<Option<ComponentCountSchedule>> {
    if matches!(value, Value::None) {
        return Ok(None);
    }
    if let Value::Record(entries) = value {
        if entries.len() != 1 {
            return Err(BridgeError::invalid(
                "a count schedule needs exactly fixed or values",
            ));
        }
        if let Some(value) = value.field("fixed")? {
            return Ok(Some(ComponentCountSchedule::Fixed(read(value)?)));
        }
        if let Some(value) = value.field("values")? {
            return Ok(Some(ComponentCountSchedule::Values(read(value)?)));
        }
        return Err(BridgeError::invalid(
            "a count schedule needs fixed or values",
        ));
    }
    Ok(Some(if matches!(value, Value::Int(_) | Value::UInt(_)) {
        ComponentCountSchedule::Fixed(read(value)?)
    } else {
        ComponentCountSchedule::Values(read(value)?)
    }))
}

/// Canonical names of `reference_designs`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const REFERENCE_DESIGNS_NAMES: &[&str] = &["all", "keep", "boundary", "center"];

/// Read planar_options inputs with strict typed values and unchanged native defaults.
pub(super) fn planar_options(dictionary: Option<&Value>) -> BridgeResult<PlanarTrimmingOptions> {
    let mut options = PlanarTrimmingOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary.as_record()? {
            let name = key.clone();
            match name.as_str() {
                "reference_designs" => {
                    options.reference_designs =
                        match designopt_core::choice!(value.as_text()?, REFERENCE_DESIGNS_NAMES) {
                            Some("all") => ReferenceDesigns::All,
                            Some("keep") => ReferenceDesigns::Keep,
                            Some("boundary") => ReferenceDesigns::Boundary,
                            Some("center") => ReferenceDesigns::Center,
                            _ => {
                                return Err(BridgeError::invalid(
                                    designopt_core::choice_names::unknown_choice(
                                        "reference_designs",
                                        value.as_text()?,
                                        REFERENCE_DESIGNS_NAMES,
                                    ),
                                ));
                            }
                        }
                }
                "trimming_slack" => options.trimming_slack = read(value)?,
                "consider_only_keep_in_slack" => options.consider_only_keep_in_slack = read(value)?,
                "normalize_variables" => options.normalize_variables = read(value)?,
                "tolerance" => options.tolerance = read(value)?,
                "maximum_candidates" => options.maximum_candidates = read(value)?,
                "workers" => {
                    options.workers = designopt_core::parallel::WorkerCount::new(read(value)?)
                        .ok_or_else(|| {
                            BridgeError::invalid("planar_options workers must be positive")
                        })?
                }
                _ => {
                    return Err(BridgeError::invalid(format!(
                        "unknown planar_options option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Canonical names of `corners_to_test`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const CORNERS_TO_TEST_NAMES: &[&str] = &["all", "away"];

/// Read corner_options inputs with strict typed values and unchanged native defaults.
pub(super) fn corner_options(dictionary: Option<&Value>) -> BridgeResult<CornerTrimmingOptions> {
    let mut options = CornerTrimmingOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary.as_record()? {
            let name = key.clone();
            match name.as_str() {
                "corners_to_test" => {
                    options.corners_to_test =
                        match designopt_core::choice!(value.as_text()?, CORNERS_TO_TEST_NAMES) {
                            Some("all") => CornerSearch::All,
                            Some("away") => CornerSearch::Away,
                            _ => {
                                return Err(BridgeError::invalid(
                                    designopt_core::choice_names::unknown_choice(
                                        "corners_to_test",
                                        value.as_text()?,
                                        CORNERS_TO_TEST_NAMES,
                                    ),
                                ));
                            }
                        }
                }
                "trimming_slack" => options.trimming_slack = read(value)?,
                "consider_only_keep_in_slack" => options.consider_only_keep_in_slack = read(value)?,
                "normalize_variables" => options.normalize_variables = read(value)?,
                "maximum_candidates" => options.maximum_candidates = read(value)?,
                _ => {
                    return Err(BridgeError::invalid(format!(
                        "unknown corner_options option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Canonical names of `ranking`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const RANKING_NAMES: &[&str] = &["sample-counts", "viable-then-measure"];

/// Read trimming_options inputs with strict typed values and unchanged native defaults.
pub(super) fn trimming_options(
    dictionary: Option<&Value>,
) -> BridgeResult<ComponentTrimmingOptions> {
    let mut options = ComponentTrimmingOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary.as_record()? {
            let name = key.clone();
            match name.as_str() {
                "ranking" => {
                    options.ranking = match designopt_core::choice!(value.as_text()?, RANKING_NAMES)
                    {
                        Some("sample-counts") => ComponentCutRanking::SampleCounts,
                        Some("viable-then-measure") => ComponentCutRanking::ViableThenMeasure,
                        _ => {
                            return Err(BridgeError::invalid(
                                designopt_core::choice_names::unknown_choice(
                                    "ranking",
                                    value.as_text()?,
                                    RANKING_NAMES,
                                ),
                            ));
                        }
                    }
                }
                "passes" => {
                    let choice = value.as_text()?;
                    options.passes = TrimmingPasses::from_name(choice).ok_or_else(|| {
                        BridgeError::invalid(format!(
                            "passes must be one of {}; got '{choice}'",
                            designopt_core::choice_names::choice_list(&[
                                "single", "full", "reduced"
                            ])
                        ))
                    })?;
                }
                "order" => {
                    let choice = value.as_text()?;
                    options.order = TrimmingOrderMode::from_name(choice).ok_or_else(|| {
                        BridgeError::invalid(format!(
                            "order must be one of {}; got '{choice}'",
                            designopt_core::choice_names::choice_list(&[
                                "score-ascending",
                                "score-descending",
                                "score-ascending-then-descending",
                                "random"
                            ])
                        ))
                    })?;
                }
                "leanness_order" => {
                    let choice = value.as_text()?;
                    options.leanness_order =
                        TrimmingOrderMode::from_name(choice).ok_or_else(|| {
                            BridgeError::invalid(designopt_core::choice_names::unknown_choice(
                                "leanness_order",
                                choice,
                                &TrimmingOrderMode::ALL.map(TrimmingOrderMode::as_str),
                            ))
                        })?;
                }
                "defer_leanness_updates" => options.defer_leanness_updates = read(value)?,
                "maximum_passes" => options.maximum_passes = read(value)?,
                "planar" => options.planar = planar_options(Some(value))?,
                "corner" => options.corner = corner_options(Some(value))?,
                "geometry_work" => options.geometry_work = geometry_options(Some(value))?,
                "measure" => options.measure = measure_options(Some(value))?,
                "retain_diagnostics" => options.retain_diagnostics = read(value)?,
                "workers" => {
                    options.workers = designopt_core::parallel::WorkerCount::new(read(value)?)
                        .ok_or_else(|| {
                            BridgeError::invalid("trimming_options workers must be positive")
                        })?
                }
                _ => {
                    return Err(BridgeError::invalid(format!(
                        "unknown trimming_options option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Canonical names of `shape_exploration` and `shape_consolidation`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const SHAPE_TYPE_NAMES: &[&str] = &["simple", "advanced"];

/// Read sso_options inputs with strict typed values and unchanged native defaults.
/// A component run keeps no physical score, so the record has no physical scoring keys. An unknown key is an input error.
pub(super) fn sso_options(dictionary: Option<&Value>) -> BridgeResult<ComponentSsoOptions> {
    let mut options = ComponentSsoOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary.as_record()? {
            let name = key.clone();
            match name.as_str() {
                "sample_schedule" => options.sample_schedule = count_schedule(value)?,
                "exploration_samples" => options.exploration_samples = count_schedule(value)?,
                "consolidation_samples" => options.consolidation_samples = count_schedule(value)?,
                "minimum_padding_schedule" => {
                    options.minimum_padding_schedule = count_schedule(value)?
                }
                "maximum_padding_schedule" => {
                    options.maximum_padding_schedule = count_schedule(value)?
                }
                "maximum_exploration_evaluations" => {
                    options.maximum_exploration_evaluations = read(value)?
                }
                "maximum_consolidation_evaluations" => {
                    options.maximum_consolidation_evaluations = read(value)?
                }
                "fixed_exploration_iterations" => {
                    options.fixed_exploration_iterations = read(value)?
                }
                "fixed_consolidation_iterations" => {
                    options.fixed_consolidation_iterations = read(value)?
                }
                "consolidation_purity" => options.consolidation_purity = read(value)?,
                "exploration_purity" => options.exploration_purity = read(value)?,
                "exploration_geometry_tolerance" => {
                    options.exploration_geometry_tolerance = read(value)?
                }
                "save_geometry_change" => options.save_geometry_change = read(value)?,
                "do_not_adapt_on_full_purity" => options.do_not_adapt_on_full_purity = read(value)?,
                "minimum_purity_for_adaptation" => {
                    options.minimum_purity_for_adaptation = read(value)?
                }
                "maximum_purity_for_adaptation" => {
                    options.maximum_purity_for_adaptation = read(value)?
                }
                "minimum_growth_factor" => options.minimum_growth_factor = read(value)?,
                "maximum_growth_factor" => options.maximum_growth_factor = read(value)?,
                "minimum_growth_exponent" => options.minimum_growth_exponent = read(value)?,
                "save_evaluation_metadata" => options.save_evaluation_metadata = read(value)?,
                "growth_adaptation" => {
                    let choice = value.as_text()?;
                    options.growth_adaptation =
                        GrowthAdaptation::from_name(choice).ok_or_else(|| {
                            BridgeError::invalid(designopt_core::choice_names::unknown_choice(
                                "growth_adaptation",
                                choice,
                                &GrowthAdaptation::ALL.map(GrowthAdaptation::as_str),
                            ))
                        })?;
                }
                "apply_leanness" => {
                    let choice = value.as_text()?;
                    options.apply_leanness =
                        LeannessPolicy::from_name(choice).ok_or_else(|| {
                            BridgeError::invalid(designopt_core::choice_names::unknown_choice(
                                "apply_leanness",
                                choice,
                                &LeannessPolicy::ALL.map(LeannessPolicy::as_str),
                            ))
                        })?;
                }
                "use_padding" => options.use_padding = read(value)?,
                "minimum_padding" => options.minimum_padding = read(value)?,
                "maximum_padding" => options.maximum_padding = read(value)?,
                "shape_exploration" => {
                    options.shape_exploration = if matches!(value, Value::None) {
                        None
                    } else {
                        Some(
                            match designopt_core::choice!(value.as_text()?, SHAPE_TYPE_NAMES) {
                                Some("simple") => ComponentShapeType::Simple,
                                Some("advanced") => ComponentShapeType::Advanced,
                                _ => {
                                    return Err(BridgeError::invalid(
                                        designopt_core::choice_names::unknown_choice(
                                            "shape_exploration",
                                            value.as_text()?,
                                            SHAPE_TYPE_NAMES,
                                        ),
                                    ));
                                }
                            },
                        )
                    }
                }
                "shape_consolidation" => {
                    options.shape_consolidation = if matches!(value, Value::None) {
                        None
                    } else {
                        Some(
                            match designopt_core::choice!(value.as_text()?, SHAPE_TYPE_NAMES) {
                                Some("simple") => ComponentShapeType::Simple,
                                Some("advanced") => ComponentShapeType::Advanced,
                                _ => {
                                    return Err(BridgeError::invalid(
                                        designopt_core::choice_names::unknown_choice(
                                            "shape_consolidation",
                                            value.as_text()?,
                                            SHAPE_TYPE_NAMES,
                                        ),
                                    ));
                                }
                            },
                        )
                    }
                }
                "shape_samples_useful_exploration" => {
                    options.shape_samples_useful_exploration = read(value)?
                }
                "shape_samples_useful_consolidation" => {
                    options.shape_samples_useful_consolidation = read(value)?
                }
                "reuse_previous_samples" => options.reuse_previous_samples = read(value)?,
                "maximum_reused_samples" => options.maximum_reused_samples = read(value)?,
                "retain_padding_samples" => options.retain_padding_samples = read(value)?,
                "retain_shape_samples" => options.retain_shape_samples = read(value)?,
                "retain_trimming_samples" => options.retain_trimming_samples = read(value)?,
                "requirement_space" => {
                    let choice = value.as_text()?;
                    options.requirement_space =
                        RequirementSpace::from_name(choice).ok_or_else(|| {
                            BridgeError::invalid(designopt_core::choice_names::unknown_choice(
                                "requirement_space",
                                choice,
                                &RequirementSpace::ALL.map(RequirementSpace::as_str),
                            ))
                        })?;
                }
                "number_samples" => options.number_samples = read(value)?,
                "maximum_iterations" => options.maximum_iterations = read(value)?,
                "maximum_exploration_iterations" => {
                    options.maximum_exploration_iterations = read(value)?
                }
                "maximum_consolidation_iterations" => {
                    options.maximum_consolidation_iterations = read(value)?
                }
                "maximum_function_evaluations" => {
                    options.maximum_function_evaluations = read(value)?
                }
                "growth_rate" => options.growth_rate = read(value)?,
                "adaptive_growth" => options.adaptive_growth = read(value)?,
                "minimum_growth_rate" => options.minimum_growth_rate = read(value)?,
                "maximum_growth_rate" => options.maximum_growth_rate = read(value)?,
                "target_accepted_fraction" => options.target_accepted_fraction = read(value)?,
                "minimum_purity_reset" => options.minimum_purity_reset = read(value)?,
                "performance_scoring" => {
                    options.performance_scoring = super::sso::scoring_from_value(value)?
                }
                "performance_weights" => {
                    options.performance_weights = if matches!(value, Value::None) {
                        None
                    } else {
                        scalar_vector(value)?
                    }
                }
                "sampling" => options.sampling = sampling_options(Some(value))?,
                "trimming" => options.trimming = trimming_options(Some(value))?,
                "retain_iterations" => options.retain_iterations = read(value)?,
                "retain_samples" => options.retain_samples = read(value)?,
                "retain_evaluations" => options.retain_evaluations = read(value)?,
                "retain_regions" => options.retain_regions = read(value)?,
                "retain_trimming" => options.retain_trimming = read(value)?,
                _ => {
                    return Err(BridgeError::invalid(format!(
                        "unknown sso_options option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Own a canonical native component layout with zero-based full-design coordinates.
pub(super) fn layout_value(layout: &ComponentLayout) -> Value {
    Value::Object(ObjectCell::new("ComponentLayout", layout.clone()))
}
/// Read checked canonical layout state. Native construction already validated a complete disjoint partition.
pub(super) fn layout(value: &Value) -> BridgeResult<ComponentLayout> {
    cloned(value)
}
/// Preserve all native trimming evidence, including timings and applied_box_components from Wave 1.
/// Each replaced field is serialized once: as a typed conversion, not first through serde.
/// The record also has `all_requested_exclusions_removed`: true when `residual_exclusion_indices` is
/// empty. Serde does not write the native method, so the bridge adds the key.
pub(super) fn trim_value(result: &ComponentTrimResult) -> BridgeResult<Value> {
    let mut value = to_value_replacing(result, &["candidate_regions"])?;
    set(
        &mut value,
        "candidate_regions",
        regions_value(&result.candidate_regions),
    )?;
    set(
        &mut value,
        "all_requested_exclusions_removed",
        Value::Bool(result.all_requested_exclusions_removed()),
    )?;
    Ok(value)
}
/// Preserve all native leanness evidence and reusable selected region geometry.
fn lean_value(result: &ComponentLeannessResult) -> BridgeResult<Value> {
    let mut value = to_value_replacing(result, &["candidate_regions"])?;
    set(
        &mut value,
        "candidate_regions",
        regions_value(&result.candidate_regions),
    )?;
    Ok(value)
}
/// Copy actual iteration work and timings. Disabled optional evidence remains None.
/// Each replaced field is serialized once: as a typed conversion, not first through serde.
/// The record also has `all_requested_exclusions_removed`: true when `residual_exclusion_indices` is
/// empty, false when a row remains, and None when trimming did not run. Serde does not write the
/// native method, so the bridge adds the key.
fn iteration_value(result: &ComponentIterationRecord) -> BridgeResult<Value> {
    let mut value = to_value_replacing(
        result,
        &[
            "regions_before",
            "regions_after",
            "evaluation",
            "trimming",
            "leanness",
        ],
    )?;
    set(
        &mut value,
        "regions_before",
        result
            .regions_before
            .as_ref()
            .map(|value| regions_value(value))
            .unwrap_or(Value::None),
    )?;
    set(
        &mut value,
        "regions_after",
        result
            .regions_after
            .as_ref()
            .map(|value| regions_value(value))
            .unwrap_or(Value::None),
    )?;
    set(
        &mut value,
        "evaluation",
        result
            .evaluation
            .as_ref()
            .map(evaluation_value)
            .unwrap_or(Value::None),
    )?;
    set(
        &mut value,
        "trimming",
        result
            .trimming
            .as_ref()
            .map(trim_value)
            .transpose()?
            .unwrap_or(Value::None),
    )?;
    set(
        &mut value,
        "leanness",
        result
            .leanness
            .as_ref()
            .map(lean_value)
            .transpose()?
            .unwrap_or(Value::None),
    )?;
    // Serde skips the shared metadata, so the bridge adds the key.
    set(
        &mut value,
        "evaluation_metadata",
        crate::ops::metadata::to_host(result.evaluation_metadata.as_ref())?,
    )?;
    set(
        &mut value,
        "all_requested_exclusions_removed",
        result
            .all_requested_exclusions_removed()
            .map_or(Value::None, Value::Bool),
    )?;
    Ok(value)
}
/// Copy complete native component results without changing optional measures or result signals.
/// Each replaced field is serialized once: as a typed conversion, not first through serde.
pub(super) fn result_value(result: &ComponentOptimizationResult) -> BridgeResult<Value> {
    let mut value = to_value_replacing(
        result,
        &[
            "candidate_regions",
            "initial_regions",
            "design_space",
            "component_layout",
            "final_leanness",
            "iterations",
        ],
    )?;
    set(
        &mut value,
        "candidate_regions",
        regions_value(&result.candidate_regions),
    )?;
    set(
        &mut value,
        "initial_regions",
        regions_value(&result.initial_regions),
    )?;
    set(&mut value, "design_space", box_value(&result.design_space))?;
    set(
        &mut value,
        "component_layout",
        layout_value(&result.component_layout),
    )?;
    set(
        &mut value,
        "final_leanness",
        result
            .final_leanness
            .as_ref()
            .map(lean_value)
            .transpose()?
            .unwrap_or(Value::None),
    )?;
    set(
        &mut value,
        "iterations",
        Value::List(
            result
                .iterations
                .iter()
                .map(iteration_value)
                .collect::<BridgeResult<_>>()?,
        ),
    )?;
    set(
        &mut value,
        "evaluator_snapshot",
        crate::ops::metadata::to_host(result.evaluator_snapshot.as_ref())?,
    )?;
    Ok(value)
}
/// Validate a nonempty complete disjoint coordinate partition and retain local coordinate order.
///
/// With `require_complete` false (default true), the components may leave design variables uncovered; such a
/// partial layout serves the individual sampler only.
fn layout_new(args: &Args, _context: &mut CallContext) -> BridgeResult<Value> {
    let indices = read(args.required("indices")?)?;
    let dimension = args.usize("dimension")?;
    Ok(layout_value(&if default(args, "require_complete", true)? {
        ComponentLayout::new(indices, dimension)?
    } else {
        ComponentLayout::new_partial(indices, dimension)?
    }))
}
/// Return whether the layout must cover every design variable.
fn layout_require_complete(object: &ObjectRef, _context: &mut CallContext) -> BridgeResult<Value> {
    object.with::<ComponentLayout, _>(|value| to_value(&value.require_complete()))
}
/// Return copied ordered full-design coordinate lists.
fn layout_indices(object: &ObjectRef, _context: &mut CallContext) -> BridgeResult<Value> {
    object.with::<ComponentLayout, _>(|value| to_value(value.indices()))
}
/// Return the native positive full-design dimension.
fn layout_dimension(object: &ObjectRef, _context: &mut CallContext) -> BridgeResult<Value> {
    object.with::<ComponentLayout, _>(|value| to_value(&value.dimension()))
}
/// Return the native component count.
fn layout_count(object: &ObjectRef, _context: &mut CallContext) -> BridgeResult<Value> {
    object.with::<ComponentLayout, _>(|value| to_value(&value.n_components()))
}
/// Project a matching native box into one component's ordered local coordinates.
fn project_box(object: &ObjectRef, args: &Args, _context: &mut CallContext) -> BridgeResult<Value> {
    let bounds = design_box(args.required("bounds")?)?;
    object.with::<ComponentLayout, _>(|value| {
        Ok(box_value(
            &value.project_box(&bounds, args.usize("component")?)?,
        ))
    })
}
/// Return native component defaults without resolving optional phase budgets.
fn defaults(_args: &Args, _context: &mut CallContext) -> BridgeResult<Value> {
    to_value(&ComponentSsoOptions::default())
}
/// Resolve phase iteration counts through the native planner, schedules, and evaluation budgets.
fn phase_iterations(args: &Args, _context: &mut CallContext) -> BridgeResult<Value> {
    to_value(&sso_options(args.optional("options"))?.phase_iterations()?)
}
/// Canonical names of `region kind`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const REGION_KIND_NAMES: &[&str] = &["bounding-box", "convex-hull", "planar", "corner-removal"];

/// Read one region kind per component. An omitted list selects bounding boxes for every component.
fn region_kinds(value: Option<&Value>, count: usize) -> BridgeResult<Vec<ComponentRegionKind>> {
    let names = value
        .map(read::<Vec<String>>)
        .transpose()?
        .unwrap_or_else(|| vec!["bounding-box".into(); count]);
    names
        .iter()
        .map(
            |name| match designopt_core::choice!(name, REGION_KIND_NAMES) {
                Some("bounding-box") => Ok(ComponentRegionKind::BoundingBox),
                Some("convex-hull") => Ok(ComponentRegionKind::ConvexHull),
                Some("planar") => Ok(ComponentRegionKind::Planar),
                Some("corner-removal") => Ok(ComponentRegionKind::CornerRemoval),
                _ => Err(BridgeError::invalid(
                    designopt_core::choice_names::unknown_choice(
                        "region kind",
                        name,
                        REGION_KIND_NAMES,
                    ),
                )),
            },
        )
        .collect()
}
/// Initialize concrete native component geometry from a contained seed box.
fn initialize(args: &Args, _context: &mut CallContext) -> BridgeResult<Value> {
    let initial = design_box(args.required("initial")?)?;
    let domain = design_box(args.required("domain")?)?;
    let layout = layout(args.required("layout")?)?;
    let kinds = region_kinds(args.optional("kinds"), layout.n_components())?;
    Ok(regions_value(&initialize_component_regions(
        &initial,
        &domain,
        &layout,
        &kinds,
        &geometry_options(args.optional("geometry_work"))?,
    )?))
}
/// Activate copied frozen regions for this operation before entering native provider work.
pub(super) fn prepared_regions(
    value: &Value,
    context: &CallContext,
) -> BridgeResult<PreparedRegions> {
    let regions = region_values(value)?;
    let mut activation = Activation::default();
    for region in &regions {
        activation.append(scoped(region, context));
    }
    Ok(PreparedRegions {
        regions,
        _activation: activation,
    })
}
/// Frozen region copies with operation-scoped observational callback state.
pub(super) struct PreparedRegions {
    regions: Vec<designopt_regions::Region>,
    _activation: Activation,
}
impl std::ops::Deref for PreparedRegions {
    type Target = [designopt_regions::Region];
    /// Borrow copied native geometry while its callback latch guards remain active.
    fn deref(&self) -> &Self::Target {
        &self.regions
    }
}
/// Trim native component geometry against aligned finite full-design evidence.
fn trim(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let regions = prepared_regions(args.required("regions")?, context)?;
    let layout = layout(args.required("layout")?)?;
    let samples = matrix(args.required("samples")?)?;
    let acceptable: Array1<bool> = read(args.required("acceptable")?)?;
    let useful: Array1<bool> = read(args.required("useful")?)?;
    let scores = vector(args.required("scores")?)?;
    trim_value(&trim_components(
        &regions,
        &layout,
        samples.view(),
        acceptable.view(),
        useful.view(),
        scores.view(),
        &trimming_options(args.optional("options"))?,
        &mut ChaCha8Rng::seed_from_u64(default(args, "seed", 0u64)?),
    )?)
}
/// Draw region-feasible full-design rows through native sampling and declared custom providers.
fn sample(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let regions = prepared_regions(args.required("regions")?, context)?;
    let layout = layout(args.required("layout")?)?;
    let individual = IndividualSamplingOptions {
        sample_design_space: default(args, "sample_design_space", false)?,
        maximum_evaluations_per_component: default(
            args,
            "maximum_evaluations_per_component",
            None,
        )?,
        require_complete_component_partition: default(
            args,
            "require_complete_component_partition",
            true,
        )?,
    };
    let mut sampler = HostSampler::optional(args.optional("sampler"), context)?;
    let result = sample_individual_feasible_with(
        &regions,
        &layout,
        args.usize("count")?,
        &mut ChaCha8Rng::seed_from_u64(default(args, "seed", 0u64)?),
        &sampling_options(args.optional("options"))?,
        &individual,
        sampler.as_mut().map(|value| value as &mut dyn BoxSampler),
    );
    context.failure_latch.check()?;
    to_value(&result?)
}
/// Draw full designs from the product of the component proposals and keep rows that every region accepts.
fn sample_joint(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let regions = prepared_regions(args.required("regions")?, context)?;
    let layout = layout(args.required("layout")?)?;
    let mut sampler = HostSampler::optional(args.optional("sampler"), context)?;
    let result = sample_all_feasible_with(
        &regions,
        &layout,
        args.usize("count")?,
        &mut ChaCha8Rng::seed_from_u64(default(args, "seed", 0u64)?),
        &sampling_options(args.optional("options"))?,
        &JointSamplingOptions {
            sample_design_space: default(args, "sample_design_space", false)?,
        },
        sampler.as_mut().map(|value| value as &mut dyn BoxSampler),
    );
    context.failure_latch.check()?;
    to_value(&result?)
}
/// Assemble auxiliary boundary-evidence rows through native simple or advanced complement sampling.
fn shapes(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let regions = prepared_regions(args.required("regions")?, context)?;
    let layout = layout(args.required("layout")?)?;
    let kind = match args
        .optional("shape_type")
        .map(Value::as_text)
        .transpose()?
        .unwrap_or("advanced")
    {
        "simple" => ComponentShapeType::Simple,
        "advanced" => ComponentShapeType::Advanced,
        _ => {
            return Err(BridgeError::invalid(
                "shape_type must be simple or advanced",
            ));
        }
    };
    to_value(&sample_component_shapes(
        &regions,
        &layout,
        kind,
        &mut ChaCha8Rng::seed_from_u64(default(args, "seed", 0u64)?),
        &sampling_options(args.optional("options"))?,
    )?)
}
/// Remove non-useful evaluated evidence while native code protects initially joint acceptable/useful rows.
fn lean(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let regions = prepared_regions(args.required("regions")?, context)?;
    let layout = layout(args.required("layout")?)?;
    let data = ComponentTrimData {
        samples: matrix(args.required("samples")?)?,
        acceptable: read(args.required("acceptable")?)?,
        useful: read(args.required("useful")?)?,
        score: vector(args.required("scores")?)?,
        is_auxiliary: read(args.required("is_auxiliary")?)?,
    };
    lean_value(&make_components_lean(
        &regions,
        &layout,
        &data,
        &trimming_options(args.optional("options"))?,
    )?)
}
/// The start of a component run: prepared regions, or a numeric seed box with one region kind per component.
enum ComponentStart {
    Regions(PreparedRegions),
    SeedBox {
        initial: designopt_core::DesignBox,
        kinds: Vec<ComponentRegionKind>,
    },
}
/// Optimize a Cartesian product from prepared regions.
fn optimize(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let start = ComponentStart::Regions(prepared_regions(
        args.required("initial_regions")?,
        context,
    )?);
    run_optimization(args, context, start)
}
/// Optimize a Cartesian product from a numeric seed box. The first accepted batch cannot converge.
fn optimize_from_box(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let count = layout(args.required("layout")?)?.n_components();
    let start = ComponentStart::SeedBox {
        initial: design_box(args.required("initial")?)?,
        kinds: region_kinds(args.optional("kinds"), count)?,
    };
    run_optimization(args, context, start)
}
/// Run native growth, sampling, evaluation, and qualified component strategies from one start.
fn run_optimization(
    args: &Args,
    context: &mut CallContext,
    start: ComponentStart,
) -> BridgeResult<Value> {
    let layout = layout(args.required("layout")?)?;
    let domain = design_box(args.required("domain")?)?;
    let options = sso_options(args.optional("options"))?;
    let mut evaluator = Evaluator::new(args.required("evaluator")?, context)?.with_snapshot(
        args.optional("evaluator_snapshot"),
        args.required("evaluator")?,
        context,
    )?;
    let seed = default(args, "seed", 0u64)?;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let latch = context.failure_latch.clone();
    let slot = LatchSlot::default();
    slot.activate(context);
    let progress = args
        .optional("progress")
        .map(|value| value.as_callback().cloned())
        .transpose()?;
    let cut = args
        .optional("cut_ranker")
        .map(|value| value.as_callback().cloned())
        .transpose()?;
    let component = args
        .optional("component_ranker")
        .map(|value| value.as_callback().cloned())
        .transpose()?;
    let pass = args
        .optional("pass_ranker")
        .map(|value| value.as_callback().cloned())
        .transpose()?;
    let ordering = args
        .optional("ordering")
        .map(|value| value.as_callback().cloned())
        .transpose()?;
    let leanness_ordering = args
        .optional("leanness_ordering")
        .map(|value| value.as_callback().cloned())
        .transpose()?;
    let geometry = args
        .optional("geometry_change")
        .map(|value| value.as_callback().cloned())
        .transpose()?;
    let mut whole = args
        .optional("trimmer")
        .map(|value| HostWholeTrimmer::new(value, &slot, context))
        .transpose()?;
    let mut observed = |record: &ComponentIterationRecord| {
        let result = iteration_value(record)
            .and_then(|value| {
                slot.invoke(
                    progress.as_ref().expect("supplied progress callback"),
                    vec![value],
                )
            })
            .and_then(|value| value.as_bool());
        match result {
            Ok(stop) => stop,
            Err(error) => {
                latch.capture(HostFailure::new(error.message));
                true
            }
        }
    };
    let mut cut_callback = |diagnostic: &mut ComponentCutDiagnostic<'_>| {
        cut_rank(
            cut.as_ref().expect("supplied cut ranker"),
            diagnostic,
            &latch,
        )
    };
    let mut component_callback = |diagnostic: &mut ComponentCutDiagnostic<'_>| {
        cut_rank(
            component.as_ref().expect("supplied component ranker"),
            diagnostic,
            &latch,
        )
    };
    let mut pass_callback = |diagnostic: &mut ComponentPassDiagnostic<'_>| {
        pass_rank(
            pass.as_ref().expect("supplied pass ranker"),
            diagnostic,
            &latch,
        )
    };
    let mut order = |scores: ArrayView1<'_, f64>| {
        slot.invoke(
            ordering.as_ref().expect("supplied ordering callback"),
            vec![array_value(&scores)],
        )
        .and_then(|value| read::<Vec<Vec<usize>>>(&value))
        .map_err(native_callback)
    };
    let mut leanness_order = |scores: ArrayView1<'_, f64>| {
        slot.invoke(
            leanness_ordering
                .as_ref()
                .expect("supplied leanness ordering callback"),
            vec![array_value(&scores)],
        )
        .and_then(|value| read::<Vec<Vec<usize>>>(&value))
        .map_err(native_callback)
    };
    let mut geometry_callback =
        |previous: &[designopt_regions::Region], current: &[designopt_regions::Region]| {
            slot.invoke(
                geometry.as_ref().expect("supplied geometry callback"),
                vec![regions_value(previous), regions_value(current)],
            )
            .and_then(|value| value.as_real())
            .map_err(native_callback)
        };
    let mut callbacks = ComponentSsoCallbacks {
        progress: progress
            .as_ref()
            .map(|_| &mut observed as &mut ComponentProgress<'_>),
        ordering: ordering
            .as_ref()
            .map(|_| &mut order as &mut dyn BoxOrdering),
        leanness_ordering: leanness_ordering
            .as_ref()
            .map(|_| &mut leanness_order as &mut dyn BoxOrdering),
        geometry_change: geometry
            .as_ref()
            .map(|_| &mut geometry_callback as &mut ComponentGeometryChange<'_>),
        trimming: ComponentTrimmingStrategies {
            trimmer: whole
                .as_mut()
                .map(|value| value as &mut dyn ComponentWholeTrimmer),
            rankings: ComponentRankingStrategies {
                cut: cut
                    .as_ref()
                    .map(|_| &mut cut_callback as &mut ComponentCutRanker<'_>),
                component: component
                    .as_ref()
                    .map(|_| &mut component_callback as &mut ComponentCutRanker<'_>),
                pass: pass
                    .as_ref()
                    .map(|_| &mut pass_callback as &mut ComponentPassRanker<'_>),
            },
        },
        ..ComponentSsoCallbacks::default()
    };
    let result = match &start {
        ComponentStart::Regions(regions) => optimize_components_with_callbacks(
            &mut evaluator,
            regions,
            &domain,
            &layout,
            &options,
            &mut rng,
            &mut callbacks,
        ),
        ComponentStart::SeedBox { initial, kinds } => optimize_components_from_box(
            &mut evaluator,
            initial,
            &domain,
            &layout,
            kinds,
            &options,
            &mut rng,
            &mut callbacks,
        ),
    };
    latch.check()?;
    let mut result = result?;
    result.random_provenance = Some(RandomProvenance {
        algorithm: "ChaCha8Rng (rand_chacha 0.9)".into(),
        seed,
    });
    result_value(&result)
}
/// Register complete native component geometry, sampling, trimming, and optimization workflows.
pub(super) fn register(registry: &mut Registry) {
    use ParamKind::*;
    registry
        .register_class(const { Class {
            name: "ComponentLayout",
            doc: "Ordered complete disjoint partition of zero-based full-design coordinates.",
            constructor: Some(Operation {
                name: "ComponentLayout",
                family: "sso_regions",
                doc: "Validate nonempty disjoint components. With require_complete (default true) they must cover each coordinate exactly once; false permits uncovered coordinates for the individual sampler.",
                params: &[p("indices", List), p("dimension", UInt), k("require_complete", Bool, "true")],
                run: layout_new,
            }),
            methods: &[Method {
                name: "project_box",
                doc: "Project a matching box into one component's ordered local coordinates.",
                params: &[p("bounds", Object), p("component", UInt)],
                run: project_box,
            }],
            getters: &[
                Getter {
                    name: "indices",
                    doc: "Independent ordered coordinate lists.",
                    get: layout_indices,
                },
                Getter {
                    name: "require_complete",
                    doc: "Whether the layout must cover every design variable.",
                    get: layout_require_complete,
                },
                Getter {
                    name: "dimension",
                    doc: "Positive full-design width.",
                    get: layout_dimension,
                },
                Getter {
                    name: "n_components",
                    doc: "Positive component count.",
                    get: layout_count,
                },
            ],
        } })
        .expect("unique component layout class");
    for operation in const {
        [
            Operation {
                name: "component_sso_defaults",
                family: "sso_regions",
                doc: "Return native component defaults without changing optional phase limits.",
                params: &[],
                run: defaults,
            },
            Operation {
                name: "component_phase_iterations",
                family: "sso_regions",
                doc: "Resolve counts through the native phase planner and actual configured schedules/budgets.",
                params: &[k("options", Optional(&Record), "None")],
                run: phase_iterations,
            },
            Operation {
                name: "initialize_component_regions",
                family: "sso_regions",
                doc: "Initialize native concrete geometry from a contained seed box.",
                params: &[
                    p("initial", Object),
                    p("domain", Object),
                    p("layout", Object),
                    o("kinds", Optional(&List), "None"),
                    k("geometry_work", Optional(&Record), "None"),
                ],
                run: initialize,
            },
            Operation {
                name: "trim_components",
                family: "sso_regions",
                doc: "Trim native component geometry against finite aligned evidence. Return actual work, timings, residuals (residual_exclusions, residual_exclusion_indices, and all_requested_exclusions_removed), and completeness.",
                params: &[
                    p("regions", List),
                    p("layout", Object),
                    p("samples", RealArray),
                    p("acceptable", BoolArray),
                    p("useful", BoolArray),
                    p("scores", RealArray),
                    k("options", Optional(&Record), "None"),
                    k("seed", UInt, "0"),
                ],
                run: trim,
            },
            Operation {
                name: "sample_individual_feasible",
                family: "sso_regions",
                doc: "Draw region-feasible full designs and preserve partial output plus actual local work. options are the region sampling options (maximum_evaluations, maximum_batches, maximum_refill_batch_size, adaptive_batch_size, maximum_padding, retain_history). sample_design_space (default false) proposes from the declared domain instead of the region envelopes; maximum_evaluations_per_component (None: no cap) caps the membership rows of one component; require_complete_component_partition (default true) rejects a partial layout. sampler (default None: uniform proposals) is a host base sampler [box, count, seed] -> (count, box width) real matrix that draws every proposal and padding filler of a component in its proposal box; native code rejects rows with another shape, nonfinite values, or rows outside the box. Rejection keeps the sampler distribution restricted to the region, so only a uniform sampler gives uniform samples.",
                params: &[
                    p("regions", List),
                    p("layout", Object),
                    p("count", UInt),
                    k("options", Optional(&Record), "None"),
                    k("seed", UInt, "0"),
                    k("sample_design_space", Bool, "false"),
                    k("maximum_evaluations_per_component", Optional(&UInt), "None"),
                    k("require_complete_component_partition", Bool, "true"),
                    k("sampler", Optional(&Callback), "None"),
                ],
                run: sample,
            },
            Operation {
                name: "sample_all_feasible",
                family: "sso_regions",
                doc: "Draw full designs from the product of the component proposals and keep the rows that every region accepts, with complete-design rejection and refills of at most maximum_refill_batch_size rows. One unit of work is one component membership test. Needs a complete layout. sample_design_space (default false) proposes from the declared domain. A partial sample reports its termination. sampler (default None: uniform proposals) is a host base sampler [box, count, seed] -> (count, dimension) real matrix that draws the complete proposal designs in the combined proposal box; native code rejects rows with another shape, nonfinite values, or rows outside the box.",
                params: &[
                    p("regions", List),
                    p("layout", Object),
                    p("count", UInt),
                    k("options", Optional(&Record), "None"),
                    k("seed", UInt, "0"),
                    k("sample_design_space", Bool, "false"),
                    k("sampler", Optional(&Callback), "None"),
                ],
                run: sample_joint,
            },
            Operation {
                name: "sample_component_shapes",
                family: "sso_regions",
                doc: "Assemble auxiliary boundary-evidence rows without evaluating a model. These rows need not belong to the full product.",
                params: &[
                    p("regions", List),
                    p("layout", Object),
                    k("shape_type", Text, "advanced"),
                    k("options", Optional(&Record), "None"),
                    k("seed", UInt, "0"),
                ],
                run: shapes,
            },
            Operation {
                name: "make_components_lean",
                family: "sso_regions",
                doc: "Remove non-useful evaluated evidence while preserving native protected rows and actual residual evidence.",
                params: &[
                    p("regions", List),
                    p("layout", Object),
                    p("samples", RealArray),
                    p("acceptable", BoolArray),
                    p("useful", BoolArray),
                    p("scores", RealArray),
                    p("is_auxiliary", BoolArray),
                    k("options", Optional(&Record), "None"),
                ],
                run: lean,
            },
            Operation {
                name: "optimize_components",
                family: "sso_regions",
                doc: "Run native component growth, sampling, evaluation, and trimming. Lazy ranking probes use synchronous callback scope requests. Finite sampled purity never certifies unsampled feasibility. evaluator_snapshot (default None) is called once as evaluator_snapshot(evaluator) before the first batch; its plain value or None is the result key evaluator_snapshot. Each iteration record has evaluation_metadata (DesignEvaluation metadata of its batch) when options.save_evaluation_metadata or retain_evaluations is true, else None. Each iteration record has all_requested_exclusions_removed: True when residual_exclusion_indices is empty, False when a row remains, and None when trimming did not run.",
                params: &[
                    p("evaluator", Any),
                    p("initial_regions", List),
                    p("domain", Object),
                    p("layout", Object),
                    k("options", Optional(&Record), "None"),
                    k("seed", UInt, "0"),
                    k("progress", Optional(&Callback), "None"),
                    k("trimmer", Optional(&Callback), "None"),
                    k("cut_ranker", Optional(&Callback), "None"),
                    k("component_ranker", Optional(&Callback), "None"),
                    k("pass_ranker", Optional(&Callback), "None"),
                    k("ordering", Optional(&Callback), "None"),
                    k("leanness_ordering", Optional(&Callback), "None"),
                    k("geometry_change", Optional(&Callback), "None"),
                    k("evaluator_snapshot", Optional(&Callback), "None"),
                ],
                run: optimize,
            },
            Operation {
                name: "optimize_components_from_box",
                family: "sso_regions",
                doc: "Run optimize_components from a numeric seed box and one region kind per component. The seed defines no earlier solution space, so the first accepted batch cannot converge.",
                params: &[
                    p("evaluator", Any),
                    p("initial", Object),
                    p("domain", Object),
                    p("layout", Object),
                    k("kinds", Optional(&List), "None"),
                    k("options", Optional(&Record), "None"),
                    k("seed", UInt, "0"),
                    k("progress", Optional(&Callback), "None"),
                    k("trimmer", Optional(&Callback), "None"),
                    k("cut_ranker", Optional(&Callback), "None"),
                    k("component_ranker", Optional(&Callback), "None"),
                    k("pass_ranker", Optional(&Callback), "None"),
                    k("ordering", Optional(&Callback), "None"),
                    k("leanness_ordering", Optional(&Callback), "None"),
                    k("geometry_change", Optional(&Callback), "None"),
                    k("evaluator_snapshot", Optional(&Callback), "None"),
                ],
                run: optimize_from_box,
            },
        ]
    } {
        registry
            .register_operation(operation)
            .expect("unique component operation");
    }
}
