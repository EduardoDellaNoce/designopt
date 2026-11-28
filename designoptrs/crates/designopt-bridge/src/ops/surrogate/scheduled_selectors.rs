//! Immutable scheduled-selector plans with explicit native algorithm choices.
use super::*;
use rand::RngCore;

#[derive(Clone)]
enum Settings {
    Random {
        count: Option<usize>,
        options: RegionalPoolOptions,
    },
    Line {
        count: Option<usize>,
        options: LineSearchSamplingOptions,
    },
    Optimal {
        options: OptimalSamplingOptions,
    },
}
#[derive(Clone)]
pub(super) struct SelectorState {
    settings: Settings,
    sampler: Option<CallbackRef>,
    start_selector: Option<CallbackRef>,
    direction_sampler: Option<CallbackRef>,
    acquisition: Option<CallbackRef>,
    optimizer: Option<CallbackRef>,
}
pub(super) struct SelectorAdapter {
    configuration: SelectorState,
    latch: FailureLatch,
}

/// Copy a checked immutable selector plan for one synchronous workflow.
pub(super) fn adapter(value: &Value, context: &CallContext) -> BridgeResult<SelectorAdapter> {
    value.as_object()?.with::<SelectorState, _>(|state| {
        Ok(SelectorAdapter {
            configuration: state.clone(),
            latch: context.failure_latch.clone(),
        })
    })
}

impl ScheduledRegionalSelector for SelectorAdapter {
    /// Dispatch the chosen native sampler on the original counted request and retain complete native evidence.
    fn select(
        &mut self,
        request: &ScheduledRegionalRequest<'_, '_>,
        rng: &mut dyn RngCore,
    ) -> designopt_core::Result<LearningWorkflowSelection> {
        let configuration = &self.configuration;
        let latch = &self.latch;
        let exploration = request.mode == RegionalSamplingMode::Exploration;
        match &configuration.settings {
            Settings::Random { count, options } => {
                let mut sampler =
                    |region: &designopt_core::DesignBox, count: usize, _: &mut dyn RngCore| {
                        host_result(
                            latch,
                            invoke_host(
                                configuration.sampler.as_ref().expect("installed sampler"),
                                latch,
                                vec![
                                    Value::Object(ObjectCell::new("DesignBox", region.clone())),
                                    count.to_value(),
                                ],
                                None,
                            )
                            .and_then(|v| matrix(&v)),
                        )
                    };
                let callback = if configuration.sampler.is_some() {
                    Some(&mut sampler as &mut dyn BoxSamplingFunction)
                } else {
                    None
                };
                let result = if exploration {
                    designopt_surrogate::sample_exploration_random(
                        request.base,
                        request.target,
                        *count,
                        options,
                        callback,
                        rng,
                    )?
                } else {
                    designopt_surrogate::sample_limit_random(
                        request.base,
                        request.target,
                        *count,
                        options,
                        callback,
                        rng,
                    )?
                };
                Ok(result.into())
            }
            Settings::Line { count, options } => {
                let mut starts = |available: usize, count: usize, _: &mut dyn RngCore| {
                    host_result(
                        latch,
                        invoke_host(
                            configuration
                                .start_selector
                                .as_ref()
                                .expect("installed start selector"),
                            latch,
                            vec![available.to_value(), count.to_value()],
                            None,
                        )
                        .and_then(|v| checked_extract::<Vec<usize>>(&v)),
                    )
                };
                let mut directions = |count: usize, dimension: usize, _: &mut dyn RngCore| {
                    host_result(
                        latch,
                        invoke_host(
                            configuration
                                .direction_sampler
                                .as_ref()
                                .expect("installed direction sampler"),
                            latch,
                            vec![count.to_value(), dimension.to_value()],
                            None,
                        )
                        .and_then(|v| matrix(&v)),
                    )
                };
                let mut callbacks = RaySamplingCallbacks {
                    start_selector: if configuration.start_selector.is_some() {
                        Some(&mut starts)
                    } else {
                        None
                    },
                    direction_sampler: if configuration.direction_sampler.is_some() {
                        Some(&mut directions)
                    } else {
                        None
                    },
                };
                let result = if exploration {
                    designopt_surrogate::sample_exploration_line_search(
                        request.base,
                        request.target,
                        *count,
                        options,
                        Some(&mut callbacks),
                        rng,
                    )?
                } else {
                    designopt_surrogate::sample_limit_line_search(
                        request.base,
                        request.target,
                        *count,
                        options,
                        Some(&mut callbacks),
                        rng,
                    )?
                };
                Ok(result.into())
            }
            Settings::Optimal { options } => {
                let mut sample =
                    |region: &designopt_core::DesignBox, count: usize, _: &mut dyn RngCore| {
                        host_result(
                            latch,
                            invoke_host(
                                configuration.sampler.as_ref().expect("installed sampler"),
                                latch,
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
                        latch,
                        invoke_host(
                            configuration
                                .acquisition
                                .as_ref()
                                .expect("installed acquisition"),
                            latch,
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
                let mut optimize = |problem: &mut SamplingAcquisitionProblem<'_>,
                                    _: &mut dyn RngCore| {
                    super::surrogate_optimal_sampling::host_optimizer(
                        configuration
                            .optimizer
                            .as_ref()
                            .expect("installed optimizer"),
                        latch,
                        problem,
                    )
                };
                let mut callbacks = OptimalSamplingCallbacks {
                    sampler: if configuration.sampler.is_some() {
                        Some(&mut sample)
                    } else {
                        None
                    },
                    acquisition: if configuration.acquisition.is_some() {
                        Some(&mut score)
                    } else {
                        None
                    },
                    optimizer: if configuration.optimizer.is_some() {
                        Some(&mut optimize)
                    } else {
                        None
                    },
                };
                let result = if exploration {
                    designopt_surrogate::sample_exploration_optimal_acquisition(
                        request.base,
                        request.target,
                        options,
                        Some(&mut callbacks),
                        rng,
                    )?
                } else {
                    designopt_surrogate::sample_limit_optimal_acquisition(
                        request.base,
                        request.target,
                        options,
                        Some(&mut callbacks),
                        rng,
                    )?
                };
                Ok(result.into())
            }
        }
    }
}

/// Construct the exact native algorithm plan. Reject controls that do not apply to the chosen method.
fn new(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let method = args
        .get("method")
        .map(Value::as_text)
        .transpose()?
        .unwrap_or("random");
    let candidate_count = args
        .optional("candidate_count")
        .map(checked_extract)
        .transpose()?;
    let ray_count = args
        .optional("ray_count")
        .map(checked_extract)
        .transpose()?;
    let sampler = callback(args, "sampler")?;
    let start_selector = callback(args, "start_selector")?;
    let direction_sampler = callback(args, "direction_sampler")?;
    let acquisition = callback(args, "acquisition")?;
    let optimizer = callback(args, "optimizer")?;
    let settings = match designopt_core::choice!(method, ["random", "line-search", "optimal"]) {
        Some("random") => {
            if ray_count.is_some()
                || start_selector.is_some()
                || direction_sampler.is_some()
                || acquisition.is_some()
                || optimizer.is_some()
            {
                return Err(BridgeError::invalid(
                    "random selectors accept candidate_count, regional pool options, and sampler",
                ));
            }
            Settings::Random {
                count: candidate_count,
                options: super::sampling_options::pool_options(args.optional("options"))?,
            }
        }
        Some("line-search") => {
            if candidate_count.is_some()
                || sampler.is_some()
                || acquisition.is_some()
                || optimizer.is_some()
            {
                return Err(BridgeError::invalid(
                    "line_search selectors accept ray_count, line-search options, start_selector, and direction_sampler",
                ));
            }
            Settings::Line {
                count: ray_count,
                options: super::sampling_options::line_options(args.optional("options"))?,
            }
        }
        Some("optimal") => {
            if candidate_count.is_some()
                || ray_count.is_some()
                || start_selector.is_some()
                || direction_sampler.is_some()
            {
                return Err(BridgeError::invalid(
                    "optimal selectors accept optimal options, sampler, acquisition, and optimizer",
                ));
            }
            Settings::Optimal {
                options: super::surrogate_optimal_sampling::optimal_options(
                    args.optional("options"),
                )?,
            }
        }
        _ => {
            return Err(BridgeError::invalid(
                "method must be random, line_search, or optimal",
            ));
        }
    };
    Ok(Value::Object(ObjectCell::new(
        "ScheduledSelector",
        SelectorState {
            settings,
            sampler,
            start_selector,
            direction_sampler,
            acquisition,
            optimizer,
        },
    )))
}
/// Return the configured algorithm name without numerical work.
fn method(object: &ObjectRef, _: &mut CallContext) -> BridgeResult<Value> {
    object.with::<SelectorState, _>(|state| {
        Ok(match state.settings {
            Settings::Random { .. } => "random",
            Settings::Line { .. } => "line-search",
            Settings::Optimal { .. } => "optimal",
        }
        .to_value())
    })
}
/// Register the real immutable selector-plan constructor.
pub(super) fn register(registry: &mut Registry) {
    registry.register_class(const { Class { name: "ScheduledSelector", doc: "Native scheduled random, two-ray, or optimal sampler plan.", constructor: Some(Operation { name: "ScheduledSelector", family: "surrogate", doc: "Configure distinct native sampler controls without changing default pool, ray, or trial counts.", params: &[
        optional("method", ParamKind::Text, "random"), keyword("candidate_count", ParamKind::Optional(&ParamKind::UInt), "None"), keyword("ray_count", ParamKind::Optional(&ParamKind::UInt), "None"), keyword("options", ParamKind::Optional(&ParamKind::Record), "None"), keyword("sampler", ParamKind::Optional(&ParamKind::Callback), "None"), keyword("start_selector", ParamKind::Optional(&ParamKind::Callback), "None"), keyword("direction_sampler", ParamKind::Optional(&ParamKind::Callback), "None"), keyword("acquisition", ParamKind::Optional(&ParamKind::Callback), "None"), keyword("optimizer", ParamKind::Optional(&ParamKind::Callback), "None"),
    ], run: new }), methods: &[], getters: &[Getter { name: "method", doc: "Configured native sampler name.", get: method }] } }).expect("unique ScheduledSelector class");
}
