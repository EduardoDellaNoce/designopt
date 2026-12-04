//! Native multistart optimal acquisition with scoped host optimizer probes.
use super::*;
use designopt_core::choice_names::unknown_choice;
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Canonical names of the `nonconvergence` option.
const NONCONVERGENCE: &[&str] = &["use-candidate", "error"];

#[path = "surrogate_optimal_sampling_results.rs"]
mod results;
pub(super) use results::{diagnostics_result, optimizer_controls, trial_result};

/// Parse all native trial, optimizer, nonconvergence, and retention controls.
pub(super) fn optimal_options(value: Option<&Value>) -> BridgeResult<OptimalSamplingOptions> {
    let mut options = OptimalSamplingOptions::default();
    if let Some(value) = value {
        for (name, value) in Args::options(
            value,
            "optimal-sampling",
            &[
                "trial_count",
                "exploration_factor",
                "optimizer",
                "retain_candidates",
                "nonconvergence",
            ],
        )? {
            match name.as_str() {
                "trial_count" => options.trial_count = checked_extract(value)?,
                "exploration_factor" => options.exploration_factor = checked_extract(value)?,
                "optimizer" => {
                    options.optimizer = super::acquisition::optimizer_options(Some(value))?
                }
                "retain_candidates" => options.retain_candidates = checked_extract(value)?,
                "nonconvergence" => {
                    let given = value.as_text()?;
                    options.nonconvergence = match designopt_core::choice!(given, NONCONVERGENCE) {
                        Some("use-candidate") => SamplingNonconvergence::UseCandidate,
                        Some("error") => SamplingNonconvergence::Error,
                        _ => {
                            return Err(BridgeError::invalid(unknown_choice(
                                "nonconvergence",
                                given,
                                NONCONVERGENCE,
                            )));
                        }
                    }
                }
                _ => unreachable!(),
            }
        }
    }
    Ok(options)
}

/// Parse host trial coordinates and optional evidence without inventing convergence or reported counts.
pub(super) fn trial_value(value: &Value) -> BridgeResult<SamplingOptimizationTrial> {
    let entries = checked_fields(
        value,
        "optimizer report field",
        &[
            "design",
            "objective",
            "converged",
            "termination",
            "reported_query_rows",
            "iterations",
            "status_codes",
            "history",
        ],
    )?;
    let mut result = SamplingOptimizationTrial::coordinates(
        vector(field(value, "design")?)?,
        field(value, "objective")?.as_real()?,
    );
    for (name, value) in entries {
        match name.as_str() {
            "design" | "objective" => {}
            "converged" => result.converged = checked_extract(value)?,
            "termination" => result.termination = checked_extract(value)?,
            "reported_query_rows" => result.reported_query_rows = checked_extract(value)?,
            "iterations" => result.iterations = checked_extract(value)?,
            "status_codes" => result.status_codes = checked_extract(value)?,
            "history" => {
                result.history = if matches!(value, Value::None) {
                    None
                } else {
                    Some(
                        value
                            .as_list()?
                            .iter()
                            .map(|item| {
                                checked_fields(
                                    item,
                                    "optimizer history field",
                                    &[
                                        "iteration",
                                        "design",
                                        "acquisition",
                                        "constraint_residual",
                                        "relative_step",
                                    ],
                                )?;
                                Ok(SamplingOptimizationIteration {
                                    iteration: checked_extract(field(item, "iteration")?)?,
                                    design: vector(field(item, "design")?)?,
                                    acquisition: field(item, "acquisition")?.as_real()?,
                                    constraint_residual: item
                                        .field("constraint_residual")?
                                        .map(checked_extract::<Option<f64>>)
                                        .transpose()?
                                        .flatten(),
                                    relative_step: field(item, "relative_step")?.as_real()?,
                                })
                            })
                            .collect::<BridgeResult<Vec<_>>>()?,
                    )
                }
            }
            _ => unreachable!(),
        }
    }
    Ok(result)
}

/// A borrowed acquisition problem cannot escape its host callback scope.
pub(super) struct SamplingServices<'a, 'b> {
    pub(super) problem: &'a mut SamplingAcquisitionProblem<'b>,
}
impl ScopeServices for SamplingServices<'_, '_> {
    /// Request `acquisition` or `constraint` with a real sample-major matrix. Return native values and count actual native probes.
    fn request(&mut self, service: &str, args: &Value) -> BridgeResult<Value> {
        let samples = matrix(args)?;
        match service {
            "acquisition" => Ok(self
                .problem
                .acquisition
                .evaluate(samples.view())?
                .to_value()),
            "constraint" => Ok(self
                .problem
                .constraint
                .as_mut()
                .ok_or_else(|| BridgeError::invalid("this optimizer problem has no constraint"))?
                .evaluate(samples.view())?
                .to_value()),
            _ => Err(BridgeError::invalid(
                "optimizer query kind must be acquisition or constraint",
            )),
        }
    }
}

/// Invoke the explicit host optimizer inside the borrowed native problem scope.
pub(super) fn host_optimizer(
    callback: &CallbackRef,
    latch: &FailureLatch,
    problem: &mut SamplingAcquisitionProblem<'_>,
) -> designopt_core::Result<SamplingOptimizationTrial> {
    let result = (|| {
        let arguments = vec![
            problem.start.to_value(),
            Value::Object(ObjectCell::new("DesignBox", problem.bounds.clone())),
            results::optimizer_controls(problem.options)?.to_value(),
        ];
        let mut services = SamplingServices { problem };
        trial_value(&invoke_host(
            callback,
            latch,
            arguments,
            Some(&mut services),
        )?)
    })();
    host_result(latch, result)
}

/// Run the selected native multistart acquisition sampler with all independent host collaborators.
fn sample(args: &Args, context: &mut CallContext, exploration: bool) -> BridgeResult<Value> {
    let model = model_template(args.object("model")?, context)?;
    let _model_call = model.scoped_latch(&context.failure_latch);
    let bounds = bounds_value(args.required("bounds")?)?;
    let target = super::surrogate_sampling::target(args)?;
    let options = optimal_options(args.optional("options"))?;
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
    let acquisition = callback(args, "acquisition")?;
    let optimizer = callback(args, "optimizer")?;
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
    let mut score = |prediction: &Prediction, limits: &ResponseLimits, factor: f64| {
        host_result(
            &latch,
            invoke_host(
                acquisition.as_ref().expect("installed acquisition"),
                &latch,
                vec![
                    prediction_object(prediction.clone()),
                    Value::Object(ObjectCell::new("ResponseLimits", limits.clone())),
                    factor.to_value(),
                ],
                None,
            )
            .and_then(|v| vector(&v)),
        )
    };
    let mut optimize = |problem: &mut SamplingAcquisitionProblem<'_>, _: &mut dyn RngCore| {
        host_optimizer(
            optimizer.as_ref().expect("installed optimizer"),
            &latch,
            problem,
        )
    };
    let mut callbacks = OptimalSamplingCallbacks {
        sampler: if sampler.is_some() {
            Some(&mut sample)
        } else {
            None
        },
        acquisition: if acquisition.is_some() {
            Some(&mut score)
        } else {
            None
        },
        optimizer: if optimizer.is_some() {
            Some(&mut optimize)
        } else {
            None
        },
    };
    let mut rng = ChaCha8Rng::seed_from_u64(defaulted(args, "seed", 0u64)?);
    let result = if exploration {
        designopt_surrogate::sample_exploration_optimal_acquisition(
            &request,
            &target,
            &options,
            Some(&mut callbacks),
            &mut rng,
        )?
    } else {
        designopt_surrogate::sample_limit_optimal_acquisition(
            &request,
            &target,
            &options,
            Some(&mut callbacks),
            &mut rng,
        )?
    };
    Ok(results::sampling_result(result)?.into_value())
}
/// Run native limit multistart acquisition sampling.
fn sample_limit_optimal_acquisition(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    sample(args, context, false)
}
/// Run native exploration multistart acquisition sampling.
fn sample_exploration_optimal_acquisition(
    args: &Args,
    context: &mut CallContext,
) -> BridgeResult<Value> {
    sample(args, context, true)
}

pub(super) const OPTIMAL_PARAMS: &[Param] = &[
    required("model", ParamKind::Object),
    required("bounds", ParamKind::Object),
    required("output", ParamKind::UInt),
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
    keyword(
        "acquisition",
        ParamKind::Optional(&ParamKind::Callback),
        "None",
    ),
    keyword(
        "optimizer",
        ParamKind::Optional(&ParamKind::Callback),
        "None",
    ),
];
/// Register the optimal samplers. A host optimizer reads the native probes through scope services.
pub(super) fn register(registry: &mut Registry) {
    operation(
        registry,
        "sample_limit_optimal_acquisition",
        "Native multistart limit sampling. Optimizer scope offers acquisition and constraint matrix probes.",
        OPTIMAL_PARAMS,
        sample_limit_optimal_acquisition,
    );
    operation(
        registry,
        "sample_exploration_optimal_acquisition",
        "Native multistart exploration sampling with independent membership, convergence, and actual work evidence.",
        OPTIMAL_PARAMS,
        sample_exploration_optimal_acquisition,
    );
}
