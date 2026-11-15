//! Native regional-pool and two-ray sampling. Callback arrays are owned copies.
use super::*;
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
#[path = "surrogate_sampling_results.rs"]
mod results;
pub(super) use super::sampling_options::{line_options, pool_options};
pub(super) use results::{line_diagnostics, pool_diagnostics};

/// Read a native one-output interval target without replacing absent endpoint bounds.
pub(super) fn target(args: &Args) -> BridgeResult<SamplingTarget> {
    Ok(SamplingTarget {
        output: args.usize("output")?,
        lower: args.optional("lower").map(checked_extract).transpose()?,
        upper: args.optional("upper").map(checked_extract).transpose()?,
    })
}

/// Run the selected native two-ray sampler with explicit optional start and direction callbacks.
pub(super) fn sample_line(
    args: &Args,
    context: &mut CallContext,
    exploration: bool,
) -> BridgeResult<Value> {
    let model = model_template(args.object("model")?, context)?;
    let _model_call = model.scoped_latch(&context.failure_latch);
    let bounds = bounds_value(args.required("bounds")?)?;
    let target = target(args)?;
    let options = line_options(args.optional("options"))?;
    let ledger = optional_matrix(args.optional("evaluation_ledger"))?
        .unwrap_or_else(|| Array2::zeros((0, bounds.dimension())));
    let request = CandidateRequest {
        model: &model,
        bounds: &bounds,
        evaluation_ledger: ledger.view(),
        allow_repeated_evaluations: defaulted(args, "allow_repeated_evaluations", false)?,
        requested_count: defaulted(args, "requested_count", 1usize)?,
    };
    let start_selector = callback(args, "start_selector")?;
    let direction_sampler = callback(args, "direction_sampler")?;
    let latch = context.failure_latch.clone();
    let mut select = |available: usize, count: usize, _: &mut dyn RngCore| {
        host_result(
            &latch,
            invoke_host(
                start_selector.as_ref().expect("installed selector"),
                &latch,
                vec![available.to_value(), count.to_value()],
                None,
            )
            .and_then(|v| checked_extract::<Vec<usize>>(&v)),
        )
    };
    let mut directions = |count: usize, dimension: usize, _: &mut dyn RngCore| {
        host_result(
            &latch,
            invoke_host(
                direction_sampler
                    .as_ref()
                    .expect("installed direction sampler"),
                &latch,
                vec![count.to_value(), dimension.to_value()],
                None,
            )
            .and_then(|v| matrix(&v)),
        )
    };
    let mut callbacks = RaySamplingCallbacks {
        start_selector: if start_selector.is_some() {
            Some(&mut select)
        } else {
            None
        },
        direction_sampler: if direction_sampler.is_some() {
            Some(&mut directions)
        } else {
            None
        },
    };
    let count = args
        .optional("ray_count")
        .map(checked_extract)
        .transpose()?;
    let mut rng = ChaCha8Rng::seed_from_u64(defaulted(args, "seed", 0u64)?);
    let result = if exploration {
        designopt_surrogate::sample_exploration_line_search(
            &request,
            &target,
            count,
            &options,
            Some(&mut callbacks),
            &mut rng,
        )?
    } else {
        designopt_surrogate::sample_limit_line_search(
            &request,
            &target,
            count,
            &options,
            Some(&mut callbacks),
            &mut rng,
        )?
    };
    Ok(results::line_result(result)?.into_value())
}

/// Run the selected native regional pool sampler without reducing its proposal count or search policy.
pub(super) fn sample_pool(
    args: &Args,
    context: &mut CallContext,
    exploration: bool,
) -> BridgeResult<Value> {
    let model = model_template(args.object("model")?, context)?;
    let _model_call = model.scoped_latch(&context.failure_latch);
    let bounds = bounds_value(args.required("bounds")?)?;
    let target = target(args)?;
    let options = pool_options(args.optional("options"))?;
    let ledger = optional_matrix(args.optional("evaluation_ledger"))?
        .unwrap_or_else(|| Array2::zeros((0, bounds.dimension())));
    let request = CandidateRequest {
        model: &model,
        bounds: &bounds,
        evaluation_ledger: ledger.view(),
        allow_repeated_evaluations: defaulted(args, "allow_repeated_evaluations", false)?,
        requested_count: defaulted(args, "requested_count", 1usize)?,
    };
    let sampler = callback(args, "sampler")?;
    let latch = context.failure_latch.clone();
    let mut sample = |region: &designopt_core::DesignBox, count: usize, _: &mut dyn RngCore| {
        host_result(
            &latch,
            invoke_host(
                sampler.as_ref().expect("installed sampler"),
                &latch,
                vec![
                    Value::Object(ObjectCell::new("DesignBox", region.clone())),
                    count.to_value(),
                ],
                None,
            )
            .and_then(|v| matrix(&v)),
        )
    };
    let callback = if sampler.is_some() {
        Some(&mut sample as &mut dyn BoxSamplingFunction)
    } else {
        None
    };
    let count = args
        .optional("candidate_count")
        .map(checked_extract)
        .transpose()?;
    let mut rng = ChaCha8Rng::seed_from_u64(defaulted(args, "seed", 0u64)?);
    let result = if exploration {
        designopt_surrogate::sample_exploration_random(
            &request, &target, count, &options, callback, &mut rng,
        )?
    } else {
        designopt_surrogate::sample_limit_random(
            &request, &target, count, &options, callback, &mut rng,
        )?
    };
    Ok(results::pool_result(result)?.into_value())
}
/// Return the dimension-based random-pool count without generating samples.
fn default_candidate_count(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    Ok(designopt_surrogate::default_candidate_count(args.usize("n_dimensions")?)?.into_value())
}
/// Run native limit two-ray sampling.
fn sample_limit_line_search(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    sample_line(args, context, false)
}
/// Run native exploration two-ray sampling.
fn sample_exploration_line_search(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    sample_line(args, context, true)
}
/// Run native limit regional-pool sampling.
fn sample_limit_random(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    sample_pool(args, context, false)
}
/// Run native exploration regional-pool sampling.
fn sample_exploration_random(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    sample_pool(args, context, true)
}

pub(super) const LINE_PARAMS: &[Param] = &[
    required("model", ParamKind::Object),
    required("bounds", ParamKind::Object),
    required("output", ParamKind::UInt),
    optional("ray_count", ParamKind::Optional(&ParamKind::UInt), "None"),
    keyword("lower", ParamKind::Optional(&ParamKind::Real), "None"),
    keyword("upper", ParamKind::Optional(&ParamKind::Real), "None"),
    keyword(
        "evaluation_ledger",
        ParamKind::Optional(&ParamKind::RealArray),
        "None",
    ),
    keyword("allow_repeated_evaluations", ParamKind::Bool, "false"),
    keyword("requested_count", ParamKind::UInt, "1"),
    keyword("options", ParamKind::Optional(&ParamKind::Record), "None"),
    keyword("seed", ParamKind::UInt, "0"),
    keyword(
        "start_selector",
        ParamKind::Optional(&ParamKind::Callback),
        "None",
    ),
    keyword(
        "direction_sampler",
        ParamKind::Optional(&ParamKind::Callback),
        "None",
    ),
];
pub(super) const POOL_PARAMS: &[Param] = &[
    required("model", ParamKind::Object),
    required("bounds", ParamKind::Object),
    required("output", ParamKind::UInt),
    optional(
        "candidate_count",
        ParamKind::Optional(&ParamKind::UInt),
        "None",
    ),
    keyword("lower", ParamKind::Optional(&ParamKind::Real), "None"),
    keyword("upper", ParamKind::Optional(&ParamKind::Real), "None"),
    keyword(
        "evaluation_ledger",
        ParamKind::Optional(&ParamKind::RealArray),
        "None",
    ),
    keyword("allow_repeated_evaluations", ParamKind::Bool, "false"),
    keyword("requested_count", ParamKind::UInt, "1"),
    keyword("options", ParamKind::Optional(&ParamKind::Record), "None"),
    keyword("seed", ParamKind::UInt, "0"),
    keyword("sampler", ParamKind::Optional(&ParamKind::Callback), "None"),
];
/// Register real two-ray and regional-pool handlers with their distinct numerical controls.
pub(super) fn register(registry: &mut Registry) {
    operation(
        registry,
        "default_candidate_count",
        "Dimension-based native random-pool count. Two-ray samplers divide it by 85 (limit) or 84 (exploration) rows per ray, at least one ray.",
        const { &[required("n_dimensions", ParamKind::UInt)] },
        default_candidate_count,
    );
    operation(
        registry,
        "sample_limit_line_search",
        "Native two-ray limit sampler with exact ray diagnostics and optional host collaborators.",
        LINE_PARAMS,
        sample_limit_line_search,
    );
    operation(
        registry,
        "sample_exploration_line_search",
        "Native two-ray exploration sampler with exact ray diagnostics and optional host collaborators.",
        LINE_PARAMS,
        sample_exploration_line_search,
    );
    operation(
        registry,
        "sample_limit_random",
        "Native regional-pool limit sampler with membership and actual predictor work.",
        POOL_PARAMS,
        sample_limit_random,
    );
    operation(
        registry,
        "sample_exploration_random",
        "Native regional-pool exploration sampler with membership and actual predictor work.",
        POOL_PARAMS,
        sample_exploration_random,
    );
}
