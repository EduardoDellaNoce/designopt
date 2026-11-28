//! Native response and classifier active learning with explicit physical budgets.
use super::learning_options::{predicted_region, run_option};
use super::*;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Invoke a physical response callback with copied sample-major designs.
pub(super) fn evaluate(
    callback: &CallbackRef,
    latch: &FailureLatch,
    samples: ArrayView2<'_, f64>,
) -> designopt_core::Result<Array2<f64>> {
    host_result(
        latch,
        invoke_host(callback, latch, vec![samples.to_value()], None).and_then(owned_matrix),
    )
}

/// Canonical names of `strategy`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const STRATEGY_NAMES: &[&str] = &[
    "uncertainty",
    "distance",
    "limit",
    "top-down",
    "bayesian-uncertainty",
    "custom",
];

/// Run native sequential response learning with exact strategy-specific controls.
fn train_active(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let model = model_template(args.object("model")?, context)?;
    let _model_call = model.scoped_latch(&context.failure_latch);
    let bounds = bounds_value(args.required("bounds")?)?;
    let evaluator_callback = args.callback("evaluate")?.clone();
    let initial_designs = optional_matrix(args.optional("initial_designs"))?;
    let initial_measures = optional_matrix(args.optional("initial_measures"))?;
    let strategy = args
        .get("strategy")
        .map(Value::as_text)
        .transpose()?
        .unwrap_or("uncertainty");
    let strategy = designopt_core::choice!(
        strategy,
        [
            "bayesian-uncertainty",
            "top-down",
            "custom",
            "uncertainty",
            "distance",
            "limit"
        ]
    )
    .unwrap_or(strategy);
    let limits = args
        .optional("limits")
        .map(super::acquisition::limits_value)
        .transpose()?;
    let acquisition = callback(args, "acquisition")?;
    let mut run = LearningRunOptions::default();
    let mut candidate_count = 1000;
    let mut retain_candidates = false;
    // Zero exploration ranks pure boundary proximity, as Python `train_active` and the acquisition function do.
    let mut exploration_factor = 0.0;
    let mut region = None;
    let mut limit_count = 1;
    let mut bayesian = BayesianUncertaintyStrategy::default();
    if let Some(options) = args.optional("options") {
        for (name, value) in options.as_record()? {
            // Bayesian uncertainty evaluates one proposal per output, so a row cap has no effect there.
            if name == "batch_size" && strategy == "bayesian-uncertainty" {
                return Err(BridgeError::invalid(format!(
                    "active-learning option {name} does not apply to strategy {strategy}"
                )));
            }
            if run_option(&mut run, name, value)? {
                continue;
            }
            let applies = match name.as_str() {
                "candidate_count" | "retain_candidates" => strategy != "bayesian-uncertainty",
                "exploration_factor" => matches!(strategy, "limit" | "top-down"),
                "region" => matches!(strategy, "uncertainty" | "distance" | "top-down"),
                "limit_count" => strategy == "top-down",
                "starts_per_output" | "optimizer" | "use_nonconverged_candidates" => {
                    strategy == "bayesian-uncertainty"
                }
                _ => true,
            };
            if !applies {
                return Err(BridgeError::invalid(format!(
                    "active-learning option {name} does not apply to strategy {strategy}"
                )));
            }
            match name.as_str() {
                "candidate_count" => candidate_count = checked_extract(value)?,
                "retain_candidates" => retain_candidates = checked_extract(value)?,
                "exploration_factor" => exploration_factor = checked_extract(value)?,
                "region" => {
                    region = if matches!(value, Value::None) {
                        None
                    } else {
                        Some(predicted_region(value)?)
                    }
                }
                "limit_count" => limit_count = checked_extract(value)?,
                "starts_per_output" => bayesian.starts_per_output = checked_extract(value)?,
                "optimizer" => {
                    bayesian.optimizer = super::acquisition::optimizer_options(Some(value))?
                }
                "use_nonconverged_candidates" => {
                    bayesian.use_nonconverged_candidates = checked_extract(value)?
                }
                _ => {
                    return Err(BridgeError::invalid(format!(
                        "unknown active-learning option: {name}"
                    )));
                }
            }
        }
    }
    if initial_measures.is_some() && initial_designs.is_none() {
        return Err(BridgeError::invalid(
            "initial_measures requires initial_designs",
        ));
    }
    if limits.is_some() && !matches!(strategy, "limit" | "top-down") {
        return Err(BridgeError::invalid(
            "limits require limit or top-down strategy",
        ));
    }
    if acquisition.is_some() && strategy != "custom" {
        return Err(BridgeError::invalid(
            "acquisition callback requires strategy=custom",
        ));
    }
    let latch = context.failure_latch.clone();
    let mut selected: Box<dyn CandidateStrategy> =
        match designopt_core::choice!(strategy, STRATEGY_NAMES) {
            Some("uncertainty" | "distance") => Box::new(ExplorationCandidateStrategy {
                mode: if strategy == "distance" {
                    ExplorationMode::Distance
                } else {
                    ExplorationMode::Uncertainty
                },
                region,
                candidate_count,
                retain_candidates,
            }),
            Some("limit") => Box::new(LimitCandidateStrategy {
                limits: limits
                    .ok_or_else(|| BridgeError::invalid("limit strategy requires limits"))?,
                exploration_factor,
                candidate_count,
                retain_candidates,
            }),
            Some("top-down") => Box::new(TopDownCandidateStrategy {
                limit: LimitCandidateStrategy {
                    limits: limits
                        .ok_or_else(|| BridgeError::invalid("top-down strategy requires limits"))?,
                    exploration_factor,
                    candidate_count,
                    retain_candidates,
                },
                exploration: ExplorationCandidateStrategy {
                    mode: ExplorationMode::Uncertainty,
                    region,
                    candidate_count,
                    retain_candidates,
                },
                limit_count,
            }),
            Some("bayesian-uncertainty") => Box::new(bayesian),
            Some("custom") => {
                let acquisition = acquisition
                    .ok_or_else(|| BridgeError::invalid("custom strategy requires acquisition"))?;
                let latch = latch.clone();
                Box::new(RandomAcquisitionStrategy {
                    candidate_count,
                    retain_candidates,
                    acquisition: move |model: &dyn SurrogateModel, samples: ArrayView2<'_, f64>| {
                        let prediction = model.predict_latent(samples)?;
                        host_result(
                            &latch,
                            invoke_host(
                                &acquisition,
                                &latch,
                                vec![prediction_object(prediction), samples.to_value()],
                                None,
                            )
                            .and_then(|v| vector(&v)),
                        )
                    },
                })
            }
            _ => {
                return Err(BridgeError::invalid(
                    designopt_core::choice_names::unknown_choice(
                        "strategy",
                        strategy,
                        STRATEGY_NAMES,
                    ),
                ));
            }
        };
    let evaluator = |samples: ArrayView2<'_, f64>| evaluate(&evaluator_callback, &latch, samples);
    let mut rng = ChaCha8Rng::seed_from_u64(defaulted(args, "seed", 0u64)?);
    let result = match (initial_designs, initial_measures) {
        (Some(x), Some(y)) => designopt_surrogate::train_from_observations(
            || model.clone(),
            evaluator,
            &bounds,
            x.view(),
            y.view(),
            selected.as_mut(),
            &run,
            &mut rng,
            None,
        )?,
        (Some(x), None) => designopt_surrogate::train_active(
            || model.clone(),
            evaluator,
            &bounds,
            x.view(),
            selected.as_mut(),
            &run,
            &mut rng,
        )?,
        (None, None) => designopt_surrogate::train_with_initial_sampling(
            || model.clone(),
            evaluator,
            &bounds,
            selected.as_mut(),
            &run,
            &mut rng,
        )?,
        _ => unreachable!("initialization checked before callbacks"),
    };
    Ok(super::learning_results::response_result(result, latch)?.into_value())
}

/// Run native classifier boundary learning using physical response intervals and actual Boolean labels.
fn train_classifier_active(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let classifier = super::classifier::classifier_value(args.required("classifier")?)?;
    let callback = args.callback("evaluate")?.clone();
    let bounds = bounds_value(args.required("bounds")?)?;
    let limits = super::acquisition::limits_value(args.required("limits")?)?;
    let x = optional_matrix(args.optional("initial_designs"))?;
    let y = optional_matrix(args.optional("initial_measures"))?;
    let mut options = ClassifierActiveLearningOptions::default();
    if let Some(value) = args.optional("options") {
        for (name, value) in value.as_record()? {
            if run_option(&mut options.run, name, value)? {
                continue;
            }
            match name.as_str() {
                "candidate_count" => options.candidate_count = checked_extract(value)?,
                "retain_candidates" => options.retain_candidates = checked_extract(value)?,
                _ => {
                    return Err(BridgeError::invalid(format!(
                        "unknown classifier-learning option: {name}"
                    )));
                }
            }
        }
    }
    let initial = match (&x, &y) {
        (None, None) => ClassifierInitialization::Uniform,
        (Some(x), None) => ClassifierInitialization::Designs(x.view()),
        (Some(x), Some(y)) => ClassifierInitialization::Observations {
            samples: x.view(),
            measures: y.view(),
        },
        _ => {
            return Err(BridgeError::invalid(
                "initial_measures requires initial_designs",
            ));
        }
    };
    let latch = context.failure_latch.clone();
    let mut rng = ChaCha8Rng::seed_from_u64(defaulted(args, "seed", 0u64)?);
    let result = designopt_surrogate::train_classifier_active(
        || classifier.clone(),
        |samples| evaluate(&callback, &latch, samples),
        &bounds,
        &limits,
        initial,
        &options,
        &mut rng,
    )?;
    Ok(super::learning_results::classifier_result(result)?.into_value())
}

/// Register native active-learning handlers. Algorithm termination remains in each result record.
pub(super) fn register(registry: &mut Registry) {
    operation(
        registry,
        "train_active",
        "Native sequential response learning with unchanged scientific budgets and optional copied-array acquisition.",
        const {
            &[
                required("model", ParamKind::Object),
                required("evaluate", ParamKind::Callback),
                required("bounds", ParamKind::Object),
                keyword(
                    "initial_designs",
                    ParamKind::Optional(&ParamKind::RealArray),
                    "None",
                ),
                keyword(
                    "initial_measures",
                    ParamKind::Optional(&ParamKind::RealArray),
                    "None",
                ),
                keyword("strategy", ParamKind::Text, "uncertainty"),
                keyword("limits", ParamKind::Optional(&ParamKind::Object), "None"),
                keyword("options", ParamKind::Optional(&ParamKind::Record), "None"),
                keyword("seed", ParamKind::UInt, "0"),
                keyword(
                    "acquisition",
                    ParamKind::Optional(&ParamKind::Callback),
                    "None",
                ),
            ]
        },
        train_active,
    );
    operation(
        registry,
        "train_classifier_active",
        "Native Boolean classifier learning. Signed margins rank candidates; they are not error probabilities.",
        const {
            &[
                required("classifier", ParamKind::Object),
                required("evaluate", ParamKind::Callback),
                required("bounds", ParamKind::Object),
                required("limits", ParamKind::Object),
                keyword(
                    "initial_designs",
                    ParamKind::Optional(&ParamKind::RealArray),
                    "None",
                ),
                keyword(
                    "initial_measures",
                    ParamKind::Optional(&ParamKind::RealArray),
                    "None",
                ),
                keyword("options", ParamKind::Optional(&ParamKind::Record), "None"),
                keyword("seed", ParamKind::UInt, "0"),
            ]
        },
        train_classifier_active,
    );
}
