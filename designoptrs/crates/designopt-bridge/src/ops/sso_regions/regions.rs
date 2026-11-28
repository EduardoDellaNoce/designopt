//! Native regions options and operation handlers.

use super::shared::*;
use crate::ops::evidence::to_value;
use crate::*;
use designopt_regions::*;
use ndarray::Array1;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Read geometry_options inputs with strict typed values and unchanged native defaults.
pub(super) fn geometry_options(dictionary: Option<&Value>) -> BridgeResult<GeometryWorkPolicy> {
    let mut options = GeometryWorkPolicy::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary.as_record()? {
            match key.as_str() {
                "precision_digits" => options.precision_digits = read(value)?,
                "maximum_combinations" => options.maximum_combinations = read(value)?,
                "planar_vertex_method" => {
                    options.planar_vertex_method =
                        PlanarVertexMethod::parse(value.as_text()?).map_err(region_error)?
                }
                "maximum_facets" => options.maximum_facets = read(value)?,
                "maximum_cells" => options.maximum_cells = read(value)?,
                "maximum_linear_programs" => options.maximum_linear_programs = read(value)?,
                "maximum_linear_program_iterations" => {
                    options.maximum_linear_program_iterations = read(value)?
                }
                "linear_program_tolerance" => options.linear_program_tolerance = read(value)?,
                name => {
                    return Err(BridgeError::invalid(format!(
                        "unknown geometry option: {name}"
                    )));
                }
            }
        }
    }
    options.validate().map_err(region_error)?;
    Ok(options)
}

/// Read sampling_options inputs with strict typed values and unchanged native defaults.
pub(super) fn sampling_options(dictionary: Option<&Value>) -> BridgeResult<RegionSamplingOptions> {
    let mut options = RegionSamplingOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary.as_record()? {
            match key.as_str() {
                "maximum_evaluations" => options.maximum_evaluations = read(value)?,
                "maximum_batches" => options.maximum_batches = read(value)?,
                "maximum_refill_batch_size" => options.maximum_refill_batch_size = read(value)?,
                "adaptive_batch_size" => options.adaptive_batch_size = read(value)?,
                "maximum_padding" => options.maximum_padding = read(value)?,
                "retain_history" => options.retain_history = read(value)?,
                name => {
                    return Err(BridgeError::invalid(format!(
                        "unknown sampling option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Read measure_options inputs with strict typed values and unchanged native defaults.
/// `maximum_membership_rows` caps the Monte Carlo points classified against the region. Default None, no cap.
pub(super) fn measure_options(dictionary: Option<&Value>) -> BridgeResult<MeasureOptions> {
    let mut options = MeasureOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary.as_record()? {
            match key.as_str() {
                "number_samples" => options.number_samples = read(value)?,
                "seed" => options.seed = read(value)?,
                "confidence_level" => options.confidence_level = read(value)?,
                "refresh" => options.refresh = read(value)?,
                "prefer_exact" => options.prefer_exact = read(value)?,
                "maximum_membership_rows" => options.maximum_membership_rows = read(value)?,
                "evaluation_batch_size" => options.evaluation_batch_size = read(value)?,
                name => {
                    return Err(BridgeError::invalid(format!(
                        "unknown measure option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Read scoring_options inputs with strict typed values and unchanged native defaults.
pub(super) fn scoring_options(
    dictionary: Option<&Value>,
    enabled: bool,
) -> BridgeResult<RegionScoringOptions> {
    let mut options = RegionScoringOptions {
        enabled,
        ..Default::default()
    };
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary.as_record()? {
            match key.as_str() {
                "enabled" => options.enabled = read(value)?,
                "weights" => {
                    options.weights = if matches!(value, Value::None) {
                        None
                    } else {
                        Some(scalar_vector(value)?.unwrap())
                    }
                }
                "score_good" => {
                    options.policy.good = match designopt_core::choice!(
                        value.as_text()?,
                        ["geometric-mean", "worst-case"]
                    ) {
                        Some("geometric-mean") => designopt_core::GoodScorePolicy::GeometricMean,
                        Some("worst-case") => designopt_core::GoodScorePolicy::WorstCase,
                        _ => {
                            return Err(BridgeError::invalid(
                                "score_good must be geometric-mean or worst-case",
                            ));
                        }
                    }
                }
                "score_bad" => {
                    options.policy.bad = match designopt_core::choice!(
                        value.as_text()?,
                        ["euclidean-norm", "worst-case"]
                    ) {
                        Some("euclidean-norm") => designopt_core::BadScorePolicy::EuclideanNorm,
                        Some("worst-case") => designopt_core::BadScorePolicy::WorstCase,
                        _ => {
                            return Err(BridgeError::invalid(
                                "score_bad must be euclidean-norm or worst-case",
                            ));
                        }
                    }
                }
                name => {
                    return Err(BridgeError::invalid(format!(
                        "unknown region scoring option: {name}"
                    )));
                }
            }
        }
    }
    if options.weights.as_ref().is_some_and(|weights| {
        weights.is_empty()
            || weights
                .iter()
                .any(|value| !value.is_finite() || *value <= 0.0)
    }) {
        return Err(BridgeError::invalid("weights must be positive and finite"));
    }
    Ok(options)
}

/// Read planar_options inputs with strict typed values and unchanged native defaults.
fn planar_options(dictionary: Option<&Value>) -> BridgeResult<PlanarRegionOptions> {
    let mut options = PlanarRegionOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary.as_record()? {
            match key.as_str() {
                "tolerance" => options.tolerance = read(value)?,
                "shape_definition" => {
                    options.shape_definition =
                        designopt_regions::ShapeDefinition::parse(value.as_text()?)
                            .map_err(region_error)?
                }
                "measure_samples" => options.measure_samples = read(value)?,
                "measure_estimation_factor" => options.measure_estimation_factor = read(value)?,
                "normalize_growth_direction" => options.normalize_growth_direction = read(value)?,
                "check_redundant_trimming_growth" => {
                    options.check_redundant_trimming_growth = read(value)?
                }
                "check_redundant_trimming_update" => {
                    options.check_redundant_trimming_update = read(value)?
                }
                "check_duplicate_points_growth" => {
                    options.check_duplicate_points_growth = read(value)?
                }
                "check_duplicate_points_update" => {
                    options.check_duplicate_points_update = read(value)?
                }
                "check_redundancy_cadence" => options.check_redundancy_cadence = read(value)?,
                "perform_detailed_redundancy_check" => {
                    options.perform_detailed_redundancy_check = read(value)?
                }
                "redundancy_margin" => options.redundancy_margin = read(value)?,
                "redundancy_rule" => {
                    options.redundancy_rule =
                        designopt_regions::PlanarRedundancyRule::parse(value.as_text()?)
                            .map_err(region_error)?
                }
                "witness_source" => {
                    options.witness_source =
                        designopt_regions::PlanarWitnessSource::parse(value.as_text()?)
                            .map_err(region_error)?
                }
                "growth_direction_type" => {
                    options.growth_direction = match designopt_core::choice!(
                        value.as_text()?,
                        ["plane-direction", "away-from-center"]
                    ) {
                        Some("plane-direction") => PlanarGrowthDirection::PlaneDirection,
                        Some("away-from-center") => PlanarGrowthDirection::AwayFromCenter,
                        _ => {
                            return Err(BridgeError::invalid(
                                "growth_direction_type must be plane-direction or away-from-center",
                            ));
                        }
                    }
                }
                name => {
                    return Err(BridgeError::invalid(format!(
                        "unknown planar option: {name}"
                    )));
                }
            }
        }
    }
    options.validate().map_err(region_error)?;
    Ok(options)
}

/// Canonical names of `growth_direction_type`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const GROWTH_DIRECTION_TYPE_NAMES: &[&str] =
    &["proportional", "isotropic", "corner-direction", "diagonal"];

/// Read corner_options inputs with strict typed values and unchanged native defaults.
fn corner_options(dictionary: Option<&Value>) -> BridgeResult<CornerRegionOptions> {
    let mut options = CornerRegionOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary.as_record()? {
            match key.as_str() {
                "measure_samples" => options.measure_samples = read(value)?,
                "measure_estimation_factor" => options.measure_estimation_factor = read(value)?,
                "detach_tolerance" => options.detach_tolerance = read(value)?,
                "shape_definition" => {
                    options.shape_definition =
                        designopt_regions::ShapeDefinition::parse(value.as_text()?)
                            .map_err(region_error)?
                }
                "normalize_growth_direction" => options.normalize_growth_direction = read(value)?,
                "check_redundant_trimming_growth" => {
                    options.check_redundant_trimming_growth = read(value)?
                }
                "check_redundant_trimming_update" => {
                    options.check_redundant_trimming_update = read(value)?
                }
                "check_duplicate_points_growth" => {
                    options.check_duplicate_points_growth = read(value)?
                }
                "check_duplicate_points_update" => {
                    options.check_duplicate_points_update = read(value)?
                }
                "check_redundancy_cadence" => options.check_redundancy_cadence = read(value)?,
                "redundancy_maximum_cells" => options.redundancy_maximum_cells = read(value)?,
                "redundancy_neighbor_count" => options.redundancy_neighbor_count = read(value)?,
                "sampling_box_maximum_points" => options.sampling_box_maximum_points = read(value)?,
                "perform_detailed_redundancy_check" => {
                    options.perform_detailed_redundancy_check = read(value)?
                }
                "growth_direction_type" => {
                    options.growth_direction =
                        match designopt_core::choice!(value.as_text()?, GROWTH_DIRECTION_TYPE_NAMES)
                        {
                            Some("proportional") => CornerGrowthDirection::Proportional,
                            Some("isotropic") => CornerGrowthDirection::Isotropic,
                            Some("corner-direction") => CornerGrowthDirection::CornerDirection,
                            Some("diagonal") => CornerGrowthDirection::Diagonal,
                            _ => {
                                return Err(BridgeError::invalid(
                                    designopt_core::choice_names::unknown_choice(
                                        "growth_direction_type",
                                        value.as_text()?,
                                        GROWTH_DIRECTION_TYPE_NAMES,
                                    ),
                                ));
                            }
                        }
                }
                name => {
                    return Err(BridgeError::invalid(format!(
                        "unknown corner option: {name}"
                    )));
                }
            }
        }
    }
    options.validate().map_err(region_error)?;
    Ok(options)
}

/// Read hull_options inputs with strict typed values and unchanged native defaults.
fn hull_options(dictionary: Option<&Value>) -> BridgeResult<HullRegionOptions> {
    let mut options = HullRegionOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary.as_record()? {
            match key.as_str() {
                "normalize_variables" => options.normalize_variables = read(value)?,
                "normalize_growth_direction" => options.normalize_growth_direction = read(value)?,
                "classification_tolerance" => options.classification_tolerance = read(value)?,
                "fast_trial_membership" => options.fast_trial_membership = read(value)?,
                "keep_defining_rows_only" => options.keep_defining_rows_only = read(value)?,
                "sampling_box_slack" => options.sampling_box_slack = read(value)?,
                "compute_variant_score" => options.scoring.enabled = read(value)?,
                "variant_score_policy" => {
                    options.scoring = scoring_options(Some(value), options.scoring.enabled)?
                }
                name => {
                    return Err(BridgeError::invalid(format!("unknown hull option: {name}")));
                }
            }
        }
    }
    options.validate().map_err(region_error)?;
    Ok(options)
}

/// Read box_options inputs with strict typed values and unchanged native defaults.
/// `keep_defining_rows_only` (default false) keeps only the rows that define the box after each full update.
fn box_options(dictionary: Option<&Value>) -> BridgeResult<BoxRegionOptions> {
    let mut options = BoxRegionOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary.as_record()? {
            match key.as_str() {
                "keep_defining_rows_only" => options.keep_defining_rows_only = read(value)?,
                "sampling_box_slack" => options.sampling_box_slack = read(value)?,
                name => {
                    return Err(BridgeError::invalid(format!("unknown box option: {name}")));
                }
            }
        }
    }
    Ok(options)
}

/// Preserve invalid input, provider failures, and unavailable geometry as separate bridge categories.
pub(super) fn region_error(error: RegionError) -> BridgeError {
    super::error_details::region_error(error)
}
/// Own native region geometry. Native cloning freezes provider snapshots and evidence.
pub(super) fn region_value(region: Region) -> Value {
    Value::Object(ObjectCell::new("CandidateRegion", region))
}
/// Copy checked native region state from a foreign handle.
pub(super) fn region(value: &Value) -> BridgeResult<Region> {
    cloned(value)
}
/// Copy a list of native regions in component order.
pub(super) fn region_values(value: &Value) -> BridgeResult<Vec<Region>> {
    value.as_list()?.iter().map(region).collect()
}
/// Own a copied list of region handles in component order.
pub(super) fn regions_value(regions: &[Region]) -> Value {
    Value::List(regions.iter().cloned().map(region_value).collect())
}
/// Borrow native geometry throughout callbacks and activate the current operation's observational error latch.
fn with_region<R>(
    object: &ObjectRef,
    context: &CallContext,
    run: impl FnOnce(&Region) -> BridgeResult<R>,
) -> BridgeResult<R> {
    object.with::<Region, _>(|region| {
        let _activation = super::dynamic_regions::scoped(region, context);
        run(region)
    })
}
/// Read planar cut triples: finite anchor, inward normal, and normalization vector.
/// Native code replaces zero normalization entries by one and retains signed scales.
fn planar_cuts(value: &Value) -> BridgeResult<Vec<PlanarCut>> {
    value
        .as_list()?
        .iter()
        .map(|cut| {
            let fields = cut.as_list()?;
            if fields.len() != 3 {
                return Err(BridgeError::invalid(
                    "planar cut requires anchor, normal, scale",
                ));
            }
            PlanarCut::new(
                vector(&fields[0])?,
                vector(&fields[1])?,
                vector(&fields[2])?,
            )
            .map_err(region_error)
        })
        .collect()
}
/// Read strict corner cut pairs. Equality remains inside each removed open orthant.
fn corner_cuts(value: &Value) -> BridgeResult<Vec<CornerCut>> {
    value
        .as_list()?
        .iter()
        .map(|cut| {
            let fields = cut.as_list()?;
            if fields.len() != 2 {
                return Err(BridgeError::invalid(
                    "corner cut requires anchor and Boolean direction",
                ));
            }
            CornerCut::new(vector(&fields[0])?, read::<Array1<bool>>(&fields[1])?)
                .map_err(region_error)
        })
        .collect()
}
/// Construct native domain or contained box geometry without evidence or corner enumeration.
/// Optional evidence options act at later full updates.
fn box_region(args: &Args, _context: &mut CallContext) -> BridgeResult<Value> {
    let domain = design_box(args.required("domain")?)?;
    let options = box_options(args.optional("options"))?;
    let result = if let Some(value) = args.optional("candidate") {
        BoundingBoxRegion::from_box(domain, design_box(value)?)
    } else {
        BoundingBoxRegion::new(domain)
    };
    Ok(region_value(Region::BoundingBox(
        result
            .map_err(region_error)?
            .with_options(options)
            .map_err(region_error)?,
    )))
}
/// Fit the tight box of rows marked inside. Native validation preserves aligned evidence.
/// Optional evidence options act at later full updates.
fn fit_box(args: &Args, _context: &mut CallContext) -> BridgeResult<Value> {
    let samples = matrix(args.required("samples")?)?;
    let inside: Array1<bool> = read(args.required("inside")?)?;
    let options = box_options(args.optional("options"))?;
    Ok(region_value(Region::BoundingBox(
        BoundingBoxRegion::fit(
            design_box(args.required("domain")?)?,
            samples.view(),
            inside.view(),
        )
        .map_err(region_error)?
        .with_options(options)
        .map_err(region_error)?,
    )))
}
/// Fit full-dimensional native hull geometry with explicit geometry caps and lifecycle options.
fn fit_hull(args: &Args, _context: &mut CallContext) -> BridgeResult<Value> {
    let samples = matrix(args.required("samples")?)?;
    let inside: Array1<bool> = read(args.required("inside")?)?;
    Ok(region_value(Region::ConvexHull(
        ConvexHullRegion::fit_with_options(
            design_box(args.required("domain")?)?,
            samples.view(),
            inside.view(),
            &geometry_options(args.optional("geometry_work"))?,
            hull_options(args.optional("options"))?,
        )
        .map_err(region_error)?,
    )))
}
/// Construct an uninitialized hull or pending box seed. Native code delays corner enumeration.
fn pending_hull(args: &Args, _context: &mut CallContext) -> BridgeResult<Value> {
    let domain = design_box(args.required("domain")?)?;
    let hull = match args.optional("candidate") {
        Some(value) => {
            ConvexHullRegion::from_box(domain, design_box(value)?, &GeometryWorkPolicy::default())
        }
        None => ConvexHullRegion::new(domain),
    }
    .map_err(region_error)?
    .with_options(hull_options(args.optional("options"))?)
    .map_err(region_error)?;
    Ok(region_value(Region::ConvexHull(hull)))
}
/// Intersect a box with inclusive half-spaces and preserve optional independent ranking choices.
fn planar(args: &Args, _context: &mut CallContext) -> BridgeResult<Value> {
    let domain = design_box(args.required("domain")?)?;
    let cuts = planar_cuts(args.required("cuts")?)?;
    let region = match args.optional("candidate") {
        Some(value) => PlanarRegion::from_box(domain, design_box(value)?, cuts),
        None => PlanarRegion::new(domain, cuts),
    }
    .map_err(region_error)?
    .with_options(planar_options(args.optional("options"))?)
    .map_err(region_error)?
    .with_scoring(scoring_options(
        args.optional("scoring"),
        default(args, "variant_score", false)?,
    )?);
    Ok(region_value(Region::Planar(region)))
}
/// Remove strict open orthants and preserve optional independent ranking choices.
fn corner_removal(args: &Args, _context: &mut CallContext) -> BridgeResult<Value> {
    let domain = design_box(args.required("domain")?)?;
    let cuts = corner_cuts(args.required("cuts")?)?;
    let region = match args.optional("candidate") {
        Some(value) => CornerRemovalRegion::from_box(domain, design_box(value)?, cuts),
        None => CornerRemovalRegion::new(domain, cuts),
    }
    .map_err(region_error)?
    .with_options(corner_options(args.optional("options"))?)
    .map_err(region_error)?
    .with_scoring(scoring_options(
        args.optional("scoring"),
        default(args, "variant_score", false)?,
    )?);
    Ok(region_value(Region::CornerRemoval(region)))
}
/// Return copied native region properties without fabricating unavailable evidence.
fn property(object: &ObjectRef, name: &str) -> BridgeResult<Value> {
    object.with::<Region, _>(|region| match name {
        "kind" => Ok(Value::Text(
            match region {
                Region::BoundingBox(_) => "bounding-box",
                Region::ConvexHull(_) => "convex-hull",
                Region::Planar(_) => "planar",
                Region::CornerRemoval(_) => "corner-removal",
                Region::Dynamic(_) => "dynamic",
            }
            .into(),
        )),
        "bounds" => Ok(box_value(region.bounds())),
        "sampling_box" => Ok(box_value(region.sampling_box())),
        "plot_envelope" => Ok(box_value(region.plot_envelope())),
        "membership_box" => Ok(region
            .membership_box()
            .map(box_value)
            .unwrap_or(Value::None)),
        "definition" => region
            .definition()
            .map(to_value)
            .transpose()
            .map(|value| value.unwrap_or(Value::None)),
        "needs_initial_evidence" => Ok(Value::Bool(region.needs_initial_evidence())),
        _ => Err(BridgeError::invalid("unknown native region property")),
    })
}
macro_rules! region_getter {
    ($function:ident, $name:literal) => {
        /// Return copied native region metadata under its checked object borrow.
        fn $function(object: &ObjectRef, _context: &mut CallContext) -> BridgeResult<Value> {
            property(object, $name)
        }
    };
}
region_getter!(kind, "kind");
region_getter!(bounds, "bounds");
region_getter!(sampling_box, "sampling_box");
region_getter!(plot_envelope, "plot_envelope");
region_getter!(membership_box, "membership_box");
region_getter!(definition, "definition");
region_getter!(needs_initial_evidence, "needs_initial_evidence");
/// Classify sample-major finite rows with optional cut-envelope and plane-tolerance controls.
fn classify(object: &ObjectRef, args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let samples = matrix(args.required("samples")?)?;
    let envelope = default(args, "include_bounding_box", true)?;
    let tolerance = args
        .optional("distance_to_plane_tolerance")
        .map(read)
        .transpose()?;
    with_region(object, context, |region| {
        let output = match region {
            Region::Planar(value) => {
                value.classify_with_options(samples.view(), envelope, tolerance)
            }
            Region::CornerRemoval(value) if tolerance.is_none() => {
                value.classify_with_options(samples.view(), envelope)
            }
            _ if !envelope || tolerance.is_some() => {
                return Err(BridgeError::invalid(
                    "query envelope and plane-tolerance controls require cut geometry",
                ));
            }
            _ => region.classify(samples.view()),
        }
        .map_err(region_error)?;
        to_value(&output)
    })
}
/// Return the native inclusive membership mask for finite sample-major query rows.
/// The labels come from the score-free `inside_labels` path. They equal the labels of `classify`;
/// errors that only the score arithmetic raises do not occur.
fn contains(object: &ObjectRef, args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let samples = matrix(args.required("samples")?)?;
    with_region(object, context, |region| {
        to_value(&region.inside_labels(samples.view()).map_err(region_error)?)
    })
}
/// Attach evidence through the native initialization or fixed-envelope rule.
fn with_evidence(
    object: &ObjectRef,
    args: &Args,
    context: &mut CallContext,
) -> BridgeResult<Value> {
    let samples = matrix(args.required("samples")?)?;
    with_region(object, context, |region| {
        Ok(region_value(
            region.with_evidence(samples.view()).map_err(region_error)?,
        ))
    })
}
/// Expand copied native geometry by a nonnegative fraction of declared domain widths.
fn expanded(object: &ObjectRef, args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let policy = geometry_options(args.optional("geometry_work"))?;
    with_region(object, context, |region| {
        Ok(region_value(
            region
                .expanded(args.real("rate")?, &policy)
                .map_err(region_error)?,
        ))
    })
}
/// Return an exact ambient measure or None when exact geometry is unavailable by capability.
fn exact_measure(
    object: &ObjectRef,
    args: &Args,
    context: &mut CallContext,
) -> BridgeResult<Value> {
    let policy = geometry_options(args.optional("geometry_work"))?;
    with_region(object, context, |region| {
        to_value(&region.exact_measure(&policy).map_err(region_error)?)
    })
}
/// Run one comparison of the region `object` with the region handle `other`.
///
/// Inputs: the receiver object, the other region handle, the call context, and `run`, which receives the receiver
/// region first. Output: the result of `run`, or the first argument error.
///
/// Behavior: when both objects are different native regions without a provider, `other` is borrowed, not copied.
/// The comparison then calls no host code, so the nested borrow cannot see callback reentry. A planar or corner
/// `other` also keeps the vertices or faces that the comparison stores, which a copy would drop.
/// A dynamic region on either side keeps the copy of `other`: a provider callback can then use the `other`
/// handle without a `Busy` error. One object passed on both sides keeps the copy too, because a second borrow
/// of one object reports `Busy`. Both paths check `other` before the receiver, so the argument errors are the same.
/// A native panic during a borrowed comparison poisons both objects (see `ObjectCell::with`).
fn with_compared_regions<R>(
    object: &ObjectRef,
    other: &Value,
    context: &CallContext,
    run: impl FnOnce(&Region, &Region) -> BridgeResult<R>,
) -> BridgeResult<R> {
    let other_object = other.as_object()?;
    let native =
        |cell: &ObjectRef| cell.with::<Region, _>(|region| Ok(region.as_dynamic().is_none()));
    if !ObjectRef::ptr_eq(object, other_object) && native(other_object)? && native(object)? {
        return other_object
            .with::<Region, _>(|other| with_region(object, context, |region| run(region, other)));
    }
    let other = region(other)?;
    let _other_call = super::dynamic_regions::scoped(&other, context);
    with_region(object, context, |region| run(region, &other))
}
/// Compare geometry under explicit work caps. Unavailable evidence never becomes a false zero change.
/// The other region is borrowed when no provider takes part (see `with_compared_regions`).
fn geometry_change(
    object: &ObjectRef,
    args: &Args,
    context: &mut CallContext,
) -> BridgeResult<Value> {
    with_compared_regions(object, args.required("other")?, context, |region, other| {
        to_value(
            &geometry_change_evidence(
                region,
                other,
                &geometry_options(args.optional("geometry_work"))?,
            )
            .map_err(region_error)?,
        )
    })
}
/// Check complete native containment using the configured reconstruction and linear-program limits.
/// The container is borrowed when no provider takes part (see `with_compared_regions`).
fn is_subset(object: &ObjectRef, args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    with_compared_regions(
        object,
        args.required("container")?,
        context,
        |region, container| {
            Ok(Value::Bool(
                geometry_is_subset(
                    region,
                    container,
                    &geometry_options(args.optional("geometry_work"))?,
                )
                .map_err(region_error)?,
            ))
        },
    )
}
/// Return fitted hull deficits before aggregate scoring. Other geometry has no facet-deficit contract.
fn facet_deficits(
    object: &ObjectRef,
    args: &Args,
    context: &mut CallContext,
) -> BridgeResult<Value> {
    let samples = matrix(args.required("samples")?)?;
    with_region(object, context, |region| match region {
        Region::ConvexHull(hull) => to_value(
            &hull
                .facet_deficits(
                    samples.view(),
                    args.optional("tolerance").map(read).transpose()?,
                )
                .map_err(region_error)?,
        ),
        _ => Err(BridgeError::invalid(
            "facet_deficits requires hull geometry",
        )),
    })
}
/// Replace cut geometry and evidence. An omitted candidate envelope uses native retained-row inference.
fn generated(object: &ObjectRef, args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let samples = matrix(args.required("samples")?)?;
    let envelope = args.optional("candidate").map(design_box).transpose()?;
    with_region(object, context, |region| {
        Ok(region_value(match region {
            Region::Planar(value) => Region::Planar(
                value
                    .generated(
                        samples.view(),
                        planar_cuts(args.required("cuts")?)?,
                        envelope,
                    )
                    .map_err(region_error)?,
            ),
            Region::CornerRemoval(value) => Region::CornerRemoval(
                value
                    .generated(
                        samples.view(),
                        corner_cuts(args.required("cuts")?)?,
                        envelope,
                    )
                    .map_err(region_error)?,
            ),
            _ => {
                return Err(BridgeError::invalid(
                    "generated requires planar or corner geometry",
                ));
            }
        }))
    })
}
/// Add cuts and refresh native evidence. Trial mode skips detailed redundancy proofs only.
fn updated(object: &ObjectRef, args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let samples = matrix(args.required("samples")?)?;
    geometry_options(args.optional("geometry_work"))?;
    let trial = default(args, "trial", false)?;
    with_region(object, context, |region| {
        Ok(region_value(match region {
            Region::Planar(value) => Region::Planar(
                value
                    .updated(samples.view(), &planar_cuts(args.required("cuts")?)?, trial)
                    .map_err(region_error)?,
            ),
            Region::CornerRemoval(value) => Region::CornerRemoval(
                value
                    .updated(samples.view(), &corner_cuts(args.required("cuts")?)?, trial)
                    .map_err(region_error)?,
            ),
            _ => {
                return Err(BridgeError::invalid(
                    "updated requires planar or corner geometry",
                ));
            }
        }))
    })
}
/// Draw native, rejection, or exact-chord hit-and-run samples. Preserve partial work and termination evidence.
fn sample(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let mut rng = ChaCha8Rng::seed_from_u64(default(args, "seed", 0u64)?);
    let count = args.usize("count")?;
    with_region(args.object("region")?, context, |region| {
        let result = match args
            .optional("method")
            .map(Value::as_text)
            .transpose()?
            .unwrap_or("rejection")
        {
            "native" => designopt_regions::sample_region(
                region,
                count,
                &mut rng,
                &sampling_options(args.optional("options"))?,
            ),
            "rejection" => sample_rejection(
                region,
                count,
                &mut rng,
                &sampling_options(args.optional("options"))?,
            ),
            "hit-and-run" => {
                let mut options = HitAndRunOptions::default();
                if let Some(value) = args.optional("options") {
                    for (key, value) in value.as_record()? {
                        match key.as_str() {
                            "burn_in" => options.burn_in = read(value)?,
                            "thinning" => options.thinning = read(value)?,
                            "maximum_direction_attempts" => {
                                options.maximum_direction_attempts = read(value)?
                            }
                            "maximum_seed_proposals" => {
                                options.maximum_seed_proposals = read(value)?
                            }
                            "initial_point" => options.initial_point = read(value)?,
                            "maximum_proposals" => options.maximum_proposals = read(value)?,
                            "maximum_transitions" => options.maximum_transitions = read(value)?,
                            "retain_history" => options.retain_history = read(value)?,
                            name => {
                                return Err(BridgeError::invalid(format!(
                                    "unknown hit-and-run option: {name}"
                                )));
                            }
                        }
                    }
                }
                sample_hit_and_run(region, count, &mut rng, &options)
            }
            _ => {
                return Err(BridgeError::invalid(
                    "method must be native, rejection, or hit_and_run",
                ));
            }
        }
        .map_err(region_error)?;
        to_value(&result)
    })
}
/// Estimate ambient measure with native exact or Monte Carlo evidence and actual sample counts.
fn estimate(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    with_region(args.object("region")?, context, |region| {
        to_value(
            &estimate_measure(
                region,
                &measure_options(args.optional("options"))?,
                &geometry_options(args.optional("geometry_work"))?,
            )
            .map_err(region_error)?,
        )
    })
}
/// Generate native trimming proposals with their actual masks. Preferred labels do not prove preservation.
fn trimming_candidates(args: &Args, _context: &mut CallContext) -> BridgeResult<Value> {
    let samples = matrix(args.required("samples")?)?;
    let keep: Array1<bool> = read(args.required("keep")?)?;
    let target = args.usize("target")?;
    geometry_options(args.optional("geometry_work"))?;
    let result = match args
        .optional("kind")
        .map(Value::as_text)
        .transpose()?
        .unwrap_or("planar")
    {
        "planar" => planar_trimming_candidates(
            samples.view(),
            target,
            keep.view(),
            &super::components::planar_options(args.optional("options"))?,
        ),
        "corner-removal" => corner_removal_candidates(
            samples.view(),
            target,
            keep.view(),
            &super::components::corner_options(args.optional("options"))?,
        ),
        _ => {
            return Err(BridgeError::invalid(
                "kind must be planar or corner-removal",
            ));
        }
    }
    .map_err(region_error)?;
    to_value(&result)
}

/// Describe the native geometry of a region with the work limits of `geometry`.
///
/// Output: the record {kind, bounds, boundary, complete, status}; `status` is None when the description is
/// complete. A dynamic region has no native description and fails.
fn describe(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let policy = geometry_options(args.optional("geometry"))?;
    with_region(args.object("region")?, context, |region| {
        to_value(&describe_geometry(region, &policy).map_err(region_error)?)
    })
}
/// Return the slice-hull evidence of a planar region at the optional fixed coordinates.
fn convex_hull_evidence(
    object: &ObjectRef,
    args: &Args,
    context: &mut CallContext,
) -> BridgeResult<Value> {
    let defaults = PlanarHullOptions::default();
    let options = PlanarHullOptions {
        tolerance: default(args, "tolerance", defaults.tolerance)?,
        fixed_variables: args.optional("fixed_variables").map(vector).transpose()?,
        maximum_candidates: default(args, "maximum_candidates", defaults.maximum_candidates)?,
    };
    with_region(object, context, |region| match region {
        Region::Planar(planar) => to_value(
            &planar
                .convex_hull_evidence(&options)
                .map_err(region_error)?,
        ),
        _ => Err(BridgeError::invalid(
            "convex_hull_evidence requires planar geometry",
        )),
    })
}
/// Publish real native factories, geometry methods, and sampling operations without a default region constructor.
pub(super) fn register(registry: &mut Registry) {
    use ParamKind::*;
    for operation in const {
        [
            Operation {
                name: "CandidateRegion.box_region",
                family: "sso_regions",
                doc: "Construct a native box region from domain, optional contained candidate, and optional evidence options.",
                params: &[
                    p("domain", Object),
                    o("candidate", Optional(&Object), "None"),
                    k("options", Optional(&Record), "None"),
                ],
                run: box_region,
            },
            Operation {
                name: "CandidateRegion.fit_box",
                family: "sso_regions",
                doc: "Fit the tight native box of finite inside evidence rows, with optional evidence options.",
                params: &[
                    p("domain", Object),
                    p("samples", RealArray),
                    p("inside", BoolArray),
                    k("options", Optional(&Record), "None"),
                ],
                run: fit_box,
            },
            Operation {
                name: "CandidateRegion.fit_hull",
                family: "sso_regions",
                doc: "Fit a full-dimensional native convex hull with checked geometry work.",
                params: &[
                    p("domain", Object),
                    p("samples", RealArray),
                    p("inside", BoolArray),
                    k("geometry_work", Optional(&Record), "None"),
                    k("options", Optional(&Record), "None"),
                ],
                run: fit_hull,
            },
            Operation {
                name: "CandidateRegion.pending_hull",
                family: "sso_regions",
                doc: "Create pending native hull geometry without enumerating corners.",
                params: &[
                    p("domain", Object),
                    k("candidate", Optional(&Object), "None"),
                    k("options", Optional(&Record), "None"),
                ],
                run: pending_hull,
            },
            Operation {
                name: "CandidateRegion.planar",
                family: "sso_regions",
                doc: "Intersect a box with inclusive native half-spaces.",
                params: &[
                    p("domain", Object),
                    p("cuts", List),
                    k("candidate", Optional(&Object), "None"),
                    k("variant_score", Bool, "false"),
                    k("options", Optional(&Record), "None"),
                    k("scoring", Optional(&Record), "None"),
                ],
                run: planar,
            },
            Operation {
                name: "CandidateRegion.corner_removal",
                family: "sso_regions",
                doc: "Remove open native orthants with strict Boolean directions.",
                params: &[
                    p("domain", Object),
                    p("cuts", List),
                    k("candidate", Optional(&Object), "None"),
                    k("variant_score", Bool, "false"),
                    k("options", Optional(&Record), "None"),
                    k("scoring", Optional(&Record), "None"),
                ],
                run: corner_removal,
            },
            Operation {
                name: "sample_region",
                family: "sso_regions",
                doc: "Return feasible samples, actual work, elapsed time, termination, and optional history. Finite hit-and-run chains can remain correlated.",
                params: &[
                    p("region", Object),
                    p("count", UInt),
                    k("method", Text, "rejection"),
                    k("options", Optional(&Record), "None"),
                    k("seed", UInt, "0"),
                ],
                run: sample,
            },
            Operation {
                name: "estimate_region_measure",
                family: "sso_regions",
                doc: "Return native exact or Monte Carlo measure evidence. A zero estimate does not prove emptiness.",
                params: &[
                    p("region", Object),
                    k("options", Optional(&Record), "None"),
                    k("geometry_work", Optional(&Record), "None"),
                ],
                run: estimate,
            },
            Operation {
                name: "describe_geometry",
                family: "sso_regions",
                doc: "Describe native region geometry: kind (box, convex, or corner), bounds, boundary rows, complete, and status (None when complete; else work-limit, arithmetic-unavailable, membership-tolerance, or hull-consistency). geometry holds the work limits. An incomplete description is not a failure; dynamic regions fail.",
                params: &[
                    p("region", Object),
                    k("geometry", Optional(&Record), "None"),
                ],
                run: describe,
            },
            Operation {
                name: "region_trimming_candidates",
                family: "sso_regions",
                doc: "Generate native planar or corner proposals and actual removal masks.",
                params: &[
                    p("samples", RealArray),
                    p("target", UInt),
                    p("keep", BoolArray),
                    k("kind", Text, "planar"),
                    k("options", Optional(&Record), "None"),
                    k("geometry_work", Optional(&Record), "None"),
                ],
                run: trimming_candidates,
            },
        ]
    } {
        registry
            .register_operation(operation)
            .expect("unique region operation");
    }
    registry.register_class(const { Class {
        name: "CandidateRegion", doc: "Immutable native geometry. Factories: CandidateRegion.box_region, fit_box, fit_hull, pending_hull, planar, corner_removal. No public constructor. Rows are samples; membership_box is a certificate, sampling_box is only a proposal envelope.", constructor: Option::None,
        methods: &[
            Method { name: "classify", doc: "Classify finite query rows and return native Boolean membership and real scores.", params: &[p("samples", RealArray), k("include_bounding_box", Bool, "true"), k("distance_to_plane_tolerance", Optional(&Real), "None")], run: classify },
            Method { name: "contains", doc: "Return native inclusive membership labels for finite query rows.", params: &[p("samples", RealArray)], run: contains },
            Method { name: "with_evidence", doc: "Attach evidence through the native initialization or fixed-envelope rule.", params: &[p("samples", RealArray)], run: with_evidence },
            Method { name: "expanded", doc: "Grow by a nonnegative fraction of domain widths.", params: &[p("rate", Real), k("geometry_work", Optional(&Record), "None")], run: expanded },
            Method { name: "exact_measure", doc: "Return exact ambient measure or None when estimation is required.", params: &[k("geometry_work", Optional(&Record), "None")], run: exact_measure },
            Method { name: "geometry_change", doc: "Return native complete or unavailable geometry evidence and actual work.", params: &[p("other", Object), k("geometry_work", Optional(&Record), "None")], run: geometry_change },
            Method { name: "is_subset", doc: "Check complete native containment under explicit work limits.", params: &[p("container", Object), k("geometry_work", Optional(&Record), "None")], run: is_subset },
            Method { name: "facet_deficits", doc: "Return fitted hull deficits with optional query tolerance.", params: &[p("samples", RealArray), k("tolerance", Optional(&Real), "None")], run: facet_deficits },
            Method { name: "generated", doc: "Replace cut geometry and evidence using native envelope rules.", params: &[p("samples", RealArray), p("cuts", List), k("candidate", Optional(&Object), "None")], run: generated },
            Method { name: "convex_hull_evidence", doc: "Planar regions only: return the hull evidence of the slice at fixed_variables (None: the full region): vertices, simplices, measure, complete, and status (complete, undefined, work-limit, or arithmetic-unavailable). tolerance (default 1e-9) and maximum_candidates (default 1000000) bound the work.", params: &[k("tolerance", Real, "1e-9"), k("fixed_variables", Optional(&RealArray), "None"), k("maximum_candidates", Optional(&UInt), "1000000")], run: convex_hull_evidence },
            Method { name: "updated", doc: "Add native cuts and evidence; trial skips detailed redundancy proofs.", params: &[p("samples", RealArray), p("cuts", List), k("trial", Bool, "false"), k("geometry_work", Optional(&Record), "None")], run: updated },
        ],
        getters: &[
            Getter { name: "kind", doc: "Concrete native geometry name.", get: kind },
            Getter { name: "bounds", doc: "Copied finite declared domain metadata.", get: bounds },
            Getter { name: "sampling_box", doc: "Copied proposal box; this is not a membership certificate.", get: sampling_box },
            Getter { name: "plot_envelope", doc: "Copied geometric display envelope metadata. This performs no plotting and supplies no membership certificate.", get: plot_envelope },
            Getter { name: "membership_box", doc: "Certified containing box or None.", get: membership_box },
            Getter { name: "definition", doc: "Retained native evidence or None.", get: definition },
            Getter { name: "needs_initial_evidence", doc: "Whether native geometry needs its first evidence envelope.", get: needs_initial_evidence },
        ],
    } }).expect("unique CandidateRegion class");
}
