//! Full native Latin designs, modified Lloyd relaxation, hit-and-run chains, and filtered box batches.

use super::*;
use designopt_core::*;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Parse every Lloyd geometry, stopping, resource, and retention control. Explicit zero resource limits stay zero.
fn lloyd(value: Option<&Value>) -> BridgeResult<LloydOptions> {
    let mut o = LloydOptions::default();
    for (key, v) in options(
        value,
        "Lloyd",
        &[
            "maximum_iterations",
            "tolerance",
            "maximum_geometry_work",
            "maximum_vertices",
            "geometry_tolerance",
            "minimum_reciprocal_condition",
            "retain_history",
            "history_stride",
            "history_limit",
            "retain_geometry",
            "voronoi_mode",
        ],
    )? {
        match key.as_str() {
            "maximum_iterations" => o.maximum_iterations = v.as_usize()?,
            "tolerance" => o.tolerance = v.as_real()?,
            "maximum_geometry_work" => o.maximum_geometry_work = v.as_usize()?,
            "maximum_vertices" => o.maximum_vertices = v.as_usize()?,
            "geometry_tolerance" => o.geometry_tolerance = v.as_real()?,
            "minimum_reciprocal_condition" => o.minimum_reciprocal_condition = v.as_real()?,
            "retain_history" => o.retain_history = v.as_bool()?,
            "history_stride" => o.history_stride = v.as_usize()?,
            "history_limit" => {
                o.history_limit = if matches!(v, Value::None) {
                    None
                } else {
                    Some(v.as_usize()?)
                }
            }
            "retain_geometry" => o.retain_geometry = v.as_bool()?,
            "voronoi_mode" => {
                o.voronoi_mode =
                    match designopt_core::choice!(v.as_text()?, ["scipy-mean-site", "input-sites"])
                    {
                        Some("scipy-mean-site") => LloydVoronoiMode::ScipyMeanSite,
                        Some("input-sites") => LloydVoronoiMode::InputSites,
                        _ => {
                            return Err(BridgeError::invalid(
                                "voronoi_mode must be scipy_mean_site or input_sites",
                            ));
                        }
                    }
            }
            _ => unreachable!("checked keys"),
        }
    }
    Ok(o)
}

/// Parse all Latin options. Omitted optimization retains native quality-based selection.
fn latin(value: Option<&Value>) -> BridgeResult<LatinHypercubeOptions> {
    let mut o = LatinHypercubeOptions::default();
    for (key, v) in options(
        value,
        "Latin",
        &[
            "scramble",
            "iterations",
            "retain_history",
            "strength",
            "criterion",
            "optimization",
        ],
    )? {
        match key.as_str() {
            "scramble" => o.scramble = v.as_bool()?,
            "iterations" => o.iterations = v.as_usize()?,
            "retain_history" => o.retain_history = v.as_bool()?,
            "strength" => {
                o.strength = match v.as_usize()? {
                    1 => LatinHypercubeStrength::One,
                    2 => LatinHypercubeStrength::Two,
                    _ => return Err(BridgeError::invalid("Latin strength must be 1 or 2")),
                }
            }
            "criterion" => {
                o.criterion =
                    match designopt_core::choice!(v.as_text()?, ["none", "maximin", "correlation"])
                    {
                        Some("none") => LatinHypercubeCriterion::None,
                        Some("maximin") => LatinHypercubeCriterion::Maximin,
                        Some("correlation") => LatinHypercubeCriterion::Correlation,
                        _ => {
                            return Err(BridgeError::invalid(
                                "Latin criterion must be none, maximin, or correlation",
                            ));
                        }
                    }
            }
            "optimization" => {
                o.optimization = match v {
                    Value::None => None,
                    Value::Text(name) => {
                        let name = designopt_core::choice!(name, ["none"]).unwrap_or(name);
                        if name != "none" {
                            return Err(BridgeError::invalid(
                                "Latin optimization string must be none; use a budget dictionary for coordinate descent",
                            ));
                        }
                        Some(LatinOptimization::None)
                    }
                    _ => {
                        if let Some(method) = v.field("method")? {
                            if method.as_text()? != "lloyd" {
                                return Err(BridgeError::invalid(
                                    "optimization method must be lloyd; use a swap-budget dictionary for coordinate descent",
                                ));
                            }
                            for (key, _) in v.as_record()? {
                                if key != "method" && key != "options" {
                                    return Err(BridgeError::invalid(format!(
                                        "unknown Lloyd optimization field: {key}"
                                    )));
                                }
                            }
                            Some(LatinOptimization::Lloyd(lloyd(v.field("options")?)?))
                        } else {
                            let mut maximum_swaps = 10_000;
                            let mut maximum_stall = 100;
                            for (key, value) in Args::options(
                                v,
                                "Latin coordinate-descent",
                                &["maximum_swaps", "maximum_stall"],
                            )? {
                                match key.as_str() {
                                    "maximum_swaps" => maximum_swaps = value.as_usize()?,
                                    "maximum_stall" => maximum_stall = value.as_usize()?,
                                    _ => unreachable!("checked keys"),
                                }
                            }
                            Some(LatinOptimization::CoordinateDescent {
                                maximum_swaps,
                                maximum_stall,
                            })
                        }
                    }
                }
            }
            _ => unreachable!("checked keys"),
        }
    }
    Ok(o)
}

/// Parse native bounded-ray probing policies without changing search effort.
pub(super) fn ray(name: &str, key: &str) -> BridgeResult<RaySearchStrategy> {
    match designopt_core::choice!(name, ["bracketing", "linear", "none"]) {
        Some("bracketing") => Ok(RaySearchStrategy::Bracketing),
        Some("linear") => Ok(RaySearchStrategy::Linear),
        Some("none") => Ok(RaySearchStrategy::None),
        _ => Err(BridgeError::invalid(format!(
            "{key} must be bracketing, linear, or none"
        ))),
    }
}

/// Parse every hit-and-run initialization, shell movement, thinning, work, and retention control.
///
/// Input: an optional options record. Output: `HitAndRunOptions` with native defaults for omitted keys.
/// `line_search_batched_first_search` (default false) evaluates the complete initial probe ladder of
/// each ray in one predicate call. For a deterministic row-independent predicate, the samples do not
/// change; the call count falls, and the evaluated row count can rise.
fn hit(value: Option<&Value>) -> BridgeResult<HitAndRunOptions> {
    let mut o = HitAndRunOptions::default();
    for (key, v) in options(
        value,
        "core hit-and-run",
        &[
            "initial_random_draws",
            "initial_line_scans",
            "initial_line_scan_grid_points",
            "burn_in_steps",
            "max_steps",
            "thinning_steps",
            "ball_walk_probability",
            "ball_walk_initial_radius_factor",
            "ball_walk_minimum_radius_factor",
            "ball_walk_maximum_radius_factor",
            "ball_walk_update_frequency",
            "ball_walk_minimum_acceptance_ratio",
            "ball_walk_maximum_acceptance_ratio",
            "ball_walk_target_acceptance_ratio",
            "ball_walk_radius_update_factor",
            "ball_walk_ensure_in_box",
            "line_search_iterations",
            "line_search_tolerance",
            "line_search_batched_first_search",
            "thinning_normalize_dimensions",
            "retain_history",
            "initial_point",
            "thinning_criterion",
            "line_search_first_search",
            "thinning_distance_metric",
        ],
    )? {
        match key.as_str() {
            "initial_random_draws" => o.initial_random_draws = v.as_usize()?,
            "initial_line_scans" => o.initial_line_scans = v.as_usize()?,
            "initial_line_scan_grid_points" => o.initial_line_scan_grid_points = v.as_usize()?,
            "burn_in_steps" => o.burn_in_steps = v.as_usize()?,
            "max_steps" => {
                o.max_steps = if matches!(v, Value::None) {
                    None
                } else {
                    Some(v.as_usize()?)
                }
            }
            "thinning_steps" => o.thinning_steps = v.as_usize()?,
            "ball_walk_probability" => o.ball_walk_probability = v.as_real()?,
            "ball_walk_initial_radius_factor" => o.ball_walk_initial_radius_factor = v.as_real()?,
            "ball_walk_minimum_radius_factor" => o.ball_walk_minimum_radius_factor = v.as_real()?,
            "ball_walk_maximum_radius_factor" => o.ball_walk_maximum_radius_factor = v.as_real()?,
            "ball_walk_update_frequency" => o.ball_walk_update_frequency = v.as_usize()?,
            "ball_walk_minimum_acceptance_ratio" => {
                o.ball_walk_minimum_acceptance_ratio = v.as_real()?
            }
            "ball_walk_maximum_acceptance_ratio" => {
                o.ball_walk_maximum_acceptance_ratio = v.as_real()?
            }
            "ball_walk_target_acceptance_ratio" => {
                o.ball_walk_target_acceptance_ratio = v.as_real()?
            }
            "ball_walk_radius_update_factor" => o.ball_walk_radius_update_factor = v.as_real()?,
            "ball_walk_ensure_in_box" => o.ball_walk_ensure_in_box = v.as_bool()?,
            "line_search_iterations" => o.line_search_iterations = v.as_usize()?,
            "line_search_tolerance" => {
                o.line_search_tolerance = if matches!(v, Value::None) {
                    None
                } else {
                    Some(v.as_real()?)
                }
            }
            "line_search_batched_first_search" => {
                o.line_search_batched_first_search = v.as_bool()?
            }
            "thinning_normalize_dimensions" => o.thinning_normalize_dimensions = v.as_bool()?,
            "retain_history" => o.retain_history = v.as_bool()?,
            "initial_point" => {
                o.initial_point = if matches!(v, Value::None) {
                    None
                } else {
                    Some(a1(v)?)
                }
            }
            "thinning_criterion" => {
                o.thinning_criterion =
                    match designopt_core::choice!(v.as_text()?, ["last", "max-distance"]) {
                        Some("last") => HitAndRunThinning::Last,
                        Some("max-distance") => HitAndRunThinning::MaxDistance,
                        _ => {
                            return Err(BridgeError::invalid(
                                "thinning_criterion must be last or max_distance",
                            ));
                        }
                    }
            }
            "line_search_first_search" => o.line_search_first_search = ray(v.as_text()?, key)?,
            "thinning_distance_metric" => {
                // A record with source = pooled estimates the statistics from the chain states.
                o.thinning_distance_metric = super::core_regions::source(v)?
            }
            _ => unreachable!("checked keys"),
        }
    }
    Ok(o)
}

/// Register complete native sampling policies. More search work can change sample quality; defaults remain native.
pub(super) fn register(registry: &mut Registry) {
    add_op(
        registry,
        "relax_lloyd_unit",
        "Relax unit rows using native finite Voronoi vertex means. Work caps retain the last complete design and explicit nonconvergence. Preserve all geometry and history controls.",
        const {
            &[
                req("samples", ParamKind::RealArray),
                kw("options", ParamKind::Any, "None"),
            ]
        },
        |a, _| {
            evidence(&designopt_core::relax_lloyd_unit(
                v2(a.required("samples")?)?,
                &lloyd(a.optional("options"))?,
            )?)
        },
    );
    add_op(
        registry,
        "sample_latin_hypercube_with_options",
        "Draw native Latin designs with scrambling, strength, criterion, and coordinate-descent or Lloyd search. Explicit Lloyd can change Latin balance. Preserve actual candidate/swap/geometry work.",
        const {
            &[
                req("bounds", ParamKind::Object),
                req("count", ParamKind::UInt),
                kw("options", ParamKind::Any, "None"),
                kw("seed", ParamKind::UInt, "0"),
            ]
        },
        |a, _| {
            let mut rng = ChaCha8Rng::seed_from_u64(seed(a)?);
            evidence(&designopt_core::sample_latin_hypercube_with_options(
                &native::<DesignBox>(a.required("bounds")?)?,
                a.usize("count")?,
                &mut rng,
                &latin(a.optional("options"))?,
            )?)
        },
    );
    add_op(
        registry,
        "sample_hit_and_run",
        "Sample finite box regions with native bounded rays and adaptive shell moves. Preserve actual predicate counts, initialization failure, and optional history. Rows need not be independent or uniform. The option line_search_batched_first_search (default false) sends the complete initial probe ladders of a move in one criterion call: fewer calls, more evaluated rows.",
        const {
            &[
                req("bounds", ParamKind::Object),
                req("count", ParamKind::UInt),
                req("criterion", ParamKind::Callback),
                kw("options", ParamKind::Any, "None"),
                kw("seed", ParamKind::UInt, "0"),
            ]
        },
        |a, c| {
            let o = hit(a.optional("options"))?;
            let mut rng = ChaCha8Rng::seed_from_u64(seed(a)?);
            let mut callback = |x: ndarray::ArrayView2<'_, f64>| {
                invoke(
                    a.callback("criterion").expect("bound callback"),
                    vec![real(&x)],
                    c,
                    |v| b1(&v),
                )
            };
            evidence(&designopt_core::sample_hit_and_run(
                &native::<DesignBox>(a.required("bounds")?)?,
                a.usize("count")?,
                &mut rng,
                &mut callback,
                &o,
            )?)
        },
    );
    add_op(
        registry,
        "sample_box_region",
        "Draw full-count native proposal batches and keep the accepted prefix. The option adaptive_batch_size (default false) sizes later uniform batches by the rows still missing. Rejection and combined batches can remove Latin balance. Preserve complete-batch work and optional Latin evidence.",
        const {
            &[
                req("bounds", ParamKind::Object),
                req("count", ParamKind::UInt),
                kw("criterion", ParamKind::Any, "None"),
                kw("method", ParamKind::Text, "uniform"),
                kw("latin_options", ParamKind::Any, "None"),
                kw("options", ParamKind::Any, "None"),
                kw("seed", ParamKind::UInt, "0"),
            ]
        },
        |a, c| {
            let method = match designopt_core::choice!(
                text_or(a, "method", "uniform")?,
                ["uniform", "latin-hypercube"]
            ) {
                Some("uniform") => {
                    if a.optional("latin_options").is_some() {
                        return Err(BridgeError::invalid(
                            "latin_options requires method=latin-hypercube",
                        ));
                    }
                    BoxSamplingMethod::Uniform
                }
                Some("latin-hypercube") => {
                    BoxSamplingMethod::LatinHypercube(latin(a.optional("latin_options"))?)
                }
                _ => {
                    return Err(BridgeError::invalid(
                        "method must be uniform or latin-hypercube",
                    ));
                }
            };
            let mut o = BoxRegionSamplingOptions::default();
            for (key, v) in options(
                a.optional("options"),
                "box-region sampling",
                &[
                    "max_iterations",
                    "max_proposals",
                    "adaptive_batch_size",
                    "retain_history",
                ],
            )? {
                match key.as_str() {
                    "max_iterations" => o.max_iterations = v.as_usize()?,
                    "max_proposals" => {
                        o.max_proposals = if matches!(v, Value::None) {
                            None
                        } else {
                            Some(v.as_usize()?)
                        }
                    }
                    "adaptive_batch_size" => o.adaptive_batch_size = v.as_bool()?,
                    "retain_history" => o.retain_history = v.as_bool()?,
                    _ => unreachable!("checked keys"),
                }
            }
            let host = a
                .optional("criterion")
                .map(Value::as_callback)
                .transpose()?;
            let mut callback = |x: ndarray::ArrayView2<'_, f64>| {
                invoke(host.expect("criterion supplied"), vec![real(&x)], c, |v| {
                    b1(&v)
                })
            };
            let criterion = if host.is_some() {
                Some(&mut callback as &mut BoxRegionCriterion<'_>)
            } else {
                None
            };
            let mut rng = ChaCha8Rng::seed_from_u64(seed(a)?);
            evidence(&designopt_core::sample_box_region(
                &native::<DesignBox>(a.required("bounds")?)?,
                a.usize("count")?,
                &mut rng,
                criterion,
                &method,
                &o,
            )?)
        },
    );
}
