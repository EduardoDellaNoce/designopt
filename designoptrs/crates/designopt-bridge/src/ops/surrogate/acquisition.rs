//! Native response limits, acquisition scores, and bounded acquisition optimization.

use super::*;
#[path = "acquisition_results.rs"]
mod results;
pub(super) use results::{optimization_result, selection_result};

/// Read a checked immutable response-limit object.
pub(super) fn limits_value(value: &Value) -> BridgeResult<ResponseLimits> {
    value
        .as_object()?
        .with::<ResponseLimits, _>(|limits| Ok(limits.clone()))
}

/// Parse native coordinate-search controls. Omitted controls retain native defaults.
pub(super) fn optimizer_options(
    value: Option<&Value>,
) -> BridgeResult<AcquisitionOptimizerOptions> {
    let mut options = AcquisitionOptimizerOptions::default();
    if let Some(value) = value {
        for (name, value) in Args::options(
            value,
            "acquisition optimizer",
            &[
                "maximum_iterations",
                "initial_step",
                "step_tolerance",
                "retain_history",
                "refined_starts",
            ],
        )? {
            match name.as_str() {
                "maximum_iterations" => options.maximum_iterations = checked_extract(value)?,
                "initial_step" => options.initial_step = checked_extract(value)?,
                "step_tolerance" => options.step_tolerance = checked_extract(value)?,
                "retain_history" => options.retain_history = checked_extract(value)?,
                "refined_starts" => options.refined_starts = checked_extract(value)?,
                _ => unreachable!(),
            }
        }
    }
    Ok(options)
}

/// Parse the exact scalar optimization direction. Acquisition scores retain their native sign convention.
fn direction(args: &Args) -> BridgeResult<OptimizationDirection> {
    match args
        .get("direction")
        .map(Value::as_text)
        .transpose()?
        .unwrap_or("minimize")
    {
        "minimize" => Ok(OptimizationDirection::Minimize),
        "maximize" => Ok(OptimizationDirection::Maximize),
        _ => Err(BridgeError::invalid(
            "direction must be minimize or maximize",
        )),
    }
}

/// Construct inclusive native output limits. NaN disables an endpoint under the native contract.
fn new(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let limits = ResponseLimits::new(
        vector(args.required("lower")?)?,
        vector(args.required("upper")?)?,
    )?;
    Ok(Value::Object(ObjectCell::new("ResponseLimits", limits)))
}
/// Copy normalized lower endpoints, preserving disabled-bound NaN.
fn lower(object: &ObjectRef, _: &mut CallContext) -> BridgeResult<Value> {
    object.with::<ResponseLimits, _>(|v| Ok(v.lower.to_value()))
}
/// Copy normalized upper endpoints, preserving disabled-bound NaN.
fn upper(object: &ObjectRef, _: &mut CallContext) -> BridgeResult<Value> {
    object.with::<ResponseLimits, _>(|v| Ok(v.upper.to_value()))
}

/// Classify response rows against inclusive native limits.
fn classify_designs(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let measures = matrix(args.required("measures")?)?;
    Ok(designopt_surrogate::classify_designs(
        measures.view(),
        &limits_value(args.required("limits")?)?,
    )?
    .to_value())
}
/// Compute native Gaussian boundary proximity using the supplied uncertainty convention.
fn gaussian_straddle_acquisition(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    Ok(designopt_surrogate::gaussian_straddle_acquisition(
        &prediction_value(args.required("prediction")?)?,
        &limits_value(args.required("limits")?)?,
        defaulted(args, "exploration_factor", 0.0)?,
    )?
    .to_value())
}
/// Compute native expected improvement without changing zero-uncertainty behavior.
fn expected_improvement(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    Ok(designopt_surrogate::expected_improvement(
        &prediction_value(args.required("prediction")?)?,
        args.usize("output")?,
        args.real("best")?,
        defaulted(args, "exploration", 0.0)?,
        direction(args)?,
    )?
    .to_value())
}
/// Compute native probability of strict improvement.
fn probability_of_improvement(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    Ok(designopt_surrogate::probability_of_improvement(
        &prediction_value(args.required("prediction")?)?,
        args.usize("output")?,
        args.real("best")?,
        defaulted(args, "exploration", 0.0)?,
        direction(args)?,
    )?
    .to_value())
}
/// Compute native signed confidence-bound acquisition.
fn confidence_bound(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    Ok(designopt_surrogate::confidence_bound(
        &prediction_value(args.required("prediction")?)?,
        args.usize("output")?,
        defaulted(args, "factor", 1.0)?,
        direction(args)?,
    )?
    .to_value())
}
/// Return the native largest marginal uncertainty for each prediction row.
fn maximum_uncertainty(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    Ok(
        designopt_surrogate::maximum_uncertainty(&prediction_value(args.required("prediction")?)?)?
            .to_value(),
    )
}
/// Maximize one host batch acquisition through the same native bounded coordinate search.
fn optimize_acquisition(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let callback = args.callback("acquisition")?.clone();
    let bounds = bounds_value(args.required("bounds")?)?;
    let starts = matrix(args.required("starts")?)?;
    let options = optimizer_options(args.optional("options"))?;
    let latch = context.failure_latch.clone();
    let result = designopt_surrogate::optimize_acquisition(
        |samples| {
            host_result(
                &latch,
                invoke_host(&callback, &latch, vec![samples.to_value()], None)
                    .and_then(|v| vector(&v)),
            )
        },
        &bounds,
        starts.view(),
        &options,
    )?;
    Ok(optimization_result(&result)?.into_value())
}

/// Register only real native response-limit and acquisition handlers.
pub(super) fn register(registry: &mut Registry) {
    registry
        .register_class(
            const {
                Class {
                    name: "ResponseLimits",
                    doc: "Inclusive output intervals. NaN disables the corresponding bound.",
                    constructor: Some(Operation {
                        name: "ResponseLimits",
                        family: "surrogate",
                        doc: "Validate equally sized output endpoint vectors.",
                        params: &[
                            required("lower", ParamKind::RealArray),
                            required("upper", ParamKind::RealArray),
                        ],
                        run: new,
                    }),
                    methods: &[],
                    getters: &[
                        Getter {
                            name: "lower",
                            doc: "Copied normalized lower endpoints.",
                            get: lower,
                        },
                        Getter {
                            name: "upper",
                            doc: "Copied normalized upper endpoints.",
                            get: upper,
                        },
                    ],
                }
            },
        )
        .expect("unique ResponseLimits class");
    operation(
        registry,
        "classify_designs",
        "Classify response rows against inclusive native limits.",
        const {
            &[
                required("measures", ParamKind::RealArray),
                required("limits", ParamKind::Object),
            ]
        },
        classify_designs,
    );
    operation(
        registry,
        "gaussian_straddle_acquisition",
        "Score Gaussian boundary proximity from available deviations.",
        const {
            &[
                required("prediction", ParamKind::Object),
                required("limits", ParamKind::Object),
                optional("exploration_factor", ParamKind::Real, "0.0"),
            ]
        },
        gaussian_straddle_acquisition,
    );
    const IMPROVEMENT: &[Param] = &[
        required("prediction", ParamKind::Object),
        required("output", ParamKind::UInt),
        required("best", ParamKind::Real),
        keyword("exploration", ParamKind::Real, "0.0"),
        keyword("direction", ParamKind::Text, "minimize"),
    ];
    operation(
        registry,
        "expected_improvement",
        "Expected positive improvement with native deterministic limits.",
        IMPROVEMENT,
        expected_improvement,
    );
    operation(
        registry,
        "probability_of_improvement",
        "Probability of strict improvement with native deterministic limits.",
        IMPROVEMENT,
        probability_of_improvement,
    );
    operation(
        registry,
        "confidence_bound",
        "Signed mean plus uncertainty with a maximized score for either direction.",
        const {
            &[
                required("prediction", ParamKind::Object),
                required("output", ParamKind::UInt),
                keyword("factor", ParamKind::Real, "1.0"),
                keyword("direction", ParamKind::Text, "minimize"),
            ]
        },
        confidence_bound,
    );
    operation(
        registry,
        "maximum_uncertainty",
        "Largest available marginal deviation in each row.",
        const { &[required("prediction", ParamKind::Object)] },
        maximum_uncertainty,
    );
    operation(
        registry,
        "optimize_acquisition",
        "Native bounded coordinate search. Callback(matrix) returns one finite score per row.",
        const {
            &[
                required("acquisition", ParamKind::Callback),
                required("bounds", ParamKind::Object),
                required("starts", ParamKind::RealArray),
                keyword("options", ParamKind::Optional(&ParamKind::Record), "None"),
            ]
        },
        optimize_acquisition,
    );
}
