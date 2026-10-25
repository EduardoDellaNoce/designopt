//! Native held-out validation, literal validation plans, and heterogeneous selection.
use super::*;
#[path = "model_selection_results.rs"]
mod results;
pub(super) use results::metrics_result;

/// Share one retained model's owner-thread callback failure latch.
type CallbackSession = Rc<RefCell<FailureLatch>>;

/// The selected trait object stays owned by one checked bridge object.
pub(super) struct SelectedState {
    pub(super) model: Box<dyn SurrogateModel>,
    pub(super) sessions: Vec<Rc<RefCell<FailureLatch>>>,
}

/// Return one native session without changing fitted arrays or callback ownership.
pub(super) fn session(model: &NativeModelState) -> Rc<RefCell<FailureLatch>> {
    match model {
        NativeModelState::Native { session, .. } => session.clone(),
        NativeModelState::Callback(model) => model.session.clone(),
    }
}

/// Wrap an independent fitted template using its native public class.
pub(super) fn model_object(model: NativeModelState) -> Value {
    let class = match model {
        NativeModelState::Native { .. } => "Surrogate",
        NativeModelState::Callback(_) => "CallbackSurrogate",
    };
    Value::Object(ObjectCell::new(class, model))
}

/// Copy a checked immutable plan. All indices are zero-based integers.
pub(super) fn plan_value(value: &Value) -> BridgeResult<ValidationPlan> {
    value
        .as_object()?
        .with::<ValidationPlan, _>(|plan| Ok(plan.clone()))
}

/// Parse fold, partition, scoring-weight, and retention controls without changing native defaults.
pub(super) fn validation_options(value: Option<&Value>) -> BridgeResult<CrossValidationOptions> {
    let mut options = CrossValidationOptions::default();
    if let Some(value) = value {
        for (name, value) in Args::options(
            value,
            "cross-validation",
            &[
                "folds",
                "partition",
                "shuffle",
                "seed",
                "sample_weights",
                "fit_with_sample_weights",
                "retain_folds",
            ],
        )? {
            match name.as_str() {
                "folds" => options.folds = checked_extract(value)?,
                "partition" => options.partition = checked_extract(value)?,
                "shuffle" => options.shuffle = checked_extract(value)?,
                "seed" => options.seed = checked_extract(value)?,
                "sample_weights" => options.sample_weights = optional_vector(Some(value))?,
                "fit_with_sample_weights" => {
                    options.fit_with_sample_weights = checked_extract(value)?
                }
                "retain_folds" => options.retain_folds = checked_extract(value)?,
                _ => unreachable!(),
            }
        }
    }
    Ok(options)
}

/// Parse selection weights and the complete model-fit budget.
pub(super) fn selection_options(value: Option<&Value>) -> BridgeResult<ModelSelectionOptions> {
    let mut options = ModelSelectionOptions::default();
    if let Some(value) = value {
        for (name, value) in Args::options(
            value,
            "model-selection",
            &["validation", "output_weights", "maximum_model_fits"],
        )? {
            match name.as_str() {
                "validation" => options.validation = validation_options(Some(value))?,
                "output_weights" => options.output_weights = optional_vector(Some(value))?,
                "maximum_model_fits" => options.maximum_model_fits = checked_extract(value)?,
                _ => unreachable!(),
            }
        }
    }
    Ok(options)
}

/// Compute per-output native regression diagnostics, retaining undefined NaN and infinite percentage errors.
fn regression_metrics(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let truth = matrix(args.required("truth")?)?;
    let predicted = matrix(args.required("predicted")?)?;
    let weights = optional_vector(args.optional("weights"))?;
    let metrics = designopt_surrogate::regression_metrics(
        truth.view(),
        predicted.view(),
        weights.as_ref().map(|v| v.view()),
        args.optional("n_predictors")
            .map(checked_extract)
            .transpose()?,
    )?;
    Ok(metrics_result(&metrics)?.to_value())
}

/// Run native independent-fold validation. Weight policy is additive and never inferred from a matrix diagonal.
pub(super) fn cross_validate_impl(
    args: &Args,
    context: &mut CallContext,
    weighted: bool,
) -> BridgeResult<Value> {
    let model = model_template(args.object("model")?, context)?;
    let _model_call = model.scoped_latch(&context.failure_latch);
    let samples = matrix(args.required("samples")?)?;
    let measures = matrix(args.required("measures")?)?;
    let settings = validation_options(args.optional("options"))?;
    let record = if weighted {
        let weights =
            super::validation_weights::weight_options(args.optional("weights"), samples.nrows())?;
        designopt_surrogate::cross_validate_with_weights(
            || model.clone(),
            samples.view(),
            measures.view(),
            &settings,
            &weights,
        )?
    } else {
        designopt_surrogate::cross_validate(
            || model.clone(),
            samples.view(),
            measures.view(),
            &settings,
        )?
    };
    cross_validation_result(record)
}

/// Copy native validation evidence, retained fold models, and accepted-row mappings independently.
fn cross_validation_result(record: CrossValidationResult<NativeModelState>) -> BridgeResult<Value> {
    let mut result = Record::new();
    result.set_item("predictions", record.predictions)?;
    result.set_item("true_measures", record.true_measures)?;
    result.set_item("fold_index", record.fold_index)?;
    result.set_item("accepted_rows", record.accepted_rows)?;
    result.set_item("metrics", metrics_result(&record.metrics)?)?;
    result.set_item("model", model_object(record.model))?;
    result.set_item(
        "fold_metrics",
        record
            .fold_metrics
            .iter()
            .map(|v| {
                v.as_ref()
                    .map(metrics_result)
                    .transpose()
                    .map(|v| v.to_value())
            })
            .collect::<BridgeResult<Vec<_>>>()?,
    )?;
    let folds = record
        .folds
        .map(|folds| {
            folds
                .into_iter()
                .map(|fold| {
                    let mut result = Record::new();
                    result.set_item("training_indices", fold.training_indices)?;
                    result.set_item("validation_indices", fold.validation_indices)?;
                    result.set_item("predictions", prediction_object(fold.predictions))?;
                    result.set_item(
                        "metrics",
                        fold.metrics
                            .as_ref()
                            .map(metrics_result)
                            .transpose()?
                            .to_value(),
                    )?;
                    result.set_item("model", model_object(fold.model))?;
                    Ok(result.finish())
                })
                .collect::<BridgeResult<Vec<_>>>()
        })
        .transpose()?;
    result.set_item("folds", folds)?;
    result.set_item("model_fits", record.model_fits)?;
    result.set_item("elapsed_seconds", record.elapsed_seconds)?;
    Ok(result.finish())
}

/// Read ordered named templates. Every candidate receives its own native fit clone.
fn candidates(
    value: &Value,
    context: &CallContext,
) -> BridgeResult<(Vec<ModelCandidate>, Vec<CallbackSession>)> {
    let mut factories = Vec::new();
    let mut sessions = Vec::new();
    for value in value.as_list()? {
        let values = value.as_list()?;
        if values.len() != 2 {
            return Err(BridgeError::invalid(
                "candidate requires a name and model template",
            ));
        }
        let name = values[0].as_text()?.to_owned();
        let template = model_template(values[1].as_object()?, context)?;
        let active = session(&template);
        if !sessions
            .iter()
            .any(|previous| Rc::ptr_eq(previous, &active))
        {
            sessions.push(active);
        }
        factories.push(ModelCandidate::new(name, move || {
            Box::new(template.clone()) as Box<dyn SurrogateModel>
        }));
    }
    Ok((factories, sessions))
}

/// Run native selection with literal accepted-row folds and optional host loss.
pub(super) fn select_impl(
    args: &Args,
    context: &mut CallContext,
    weighted: bool,
) -> BridgeResult<Value> {
    let samples = matrix(args.required("samples")?)?;
    let measures = matrix(args.required("measures")?)?;
    let settings = selection_options(args.optional("options"))?;
    let plan = args.optional("plan").map(plan_value).transpose()?;
    let callback = callback(args, "loss")?;
    let latch = context.failure_latch.clone();
    let (mut candidates, sessions) = candidates(args.required("candidates")?, context)?;
    let _model_calls = sessions
        .iter()
        .map(|session| super::ModelCallGuard::new(session.clone(), &context.failure_latch))
        .collect::<Vec<_>>();
    let mut loss = |truth: ArrayView2<'_, f64>, predicted: ArrayView2<'_, f64>| {
        let callback = callback
            .as_ref()
            .expect("loss installed only when supplied");
        host_result(
            &latch,
            invoke_host(
                callback,
                &latch,
                vec![truth.to_value(), predicted.to_value()],
                None,
            )
            .and_then(|v| v.as_real()),
        )
    };
    let loss = if callback.is_some() {
        Some(&mut loss as &mut ModelSelectionLoss<'_>)
    } else {
        None
    };
    let result = if weighted {
        let weights =
            super::validation_weights::weight_options(args.optional("weights"), samples.nrows())?;
        designopt_surrogate::select_model_with_weights(
            &mut candidates,
            samples.view(),
            measures.view(),
            &settings,
            plan.as_ref(),
            loss,
            &weights,
        )?
    } else {
        designopt_surrogate::select_model_with_policy(
            &mut candidates,
            samples.view(),
            measures.view(),
            &settings,
            plan.as_ref(),
            loss,
        )?
    };
    let mut record = Record::new();
    record.set_item(
        "model",
        Value::Object(ObjectCell::new(
            "SelectedSurrogate",
            SelectedState {
                model: result.model,
                sessions,
            },
        )),
    )?;
    record.set_item("selected_index", result.selected_index)?;
    let scores = result
        .scores
        .into_iter()
        .map(|score| {
            Value::Record(vec![
                ("name".into(), score.name.to_value()),
                ("loss".into(), score.loss.to_value()),
                (
                    "numerical_failure".into(),
                    score.numerical_failure.to_value(),
                ),
            ])
        })
        .collect::<Vec<_>>();
    record.set_item("scores", scores)?;
    record.set_item("model_fits", result.model_fits)?;
    record.set_item("elapsed_seconds", result.elapsed_seconds)?;
    Ok(record.finish())
}

/// Construct literal validation folds. Native validation owns disjointness and exact held-out coverage checks.
fn plan_new(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let mut folds = Vec::new();
    for fold in args.list("folds")? {
        checked_fields(
            fold,
            "validation split field",
            &["training_indices", "validation_indices"],
        )?;
        folds.push(ValidationSplit {
            training_indices: checked_extract(field(fold, "training_indices")?)?,
            validation_indices: checked_extract(field(fold, "validation_indices")?)?,
        });
    }
    Ok(Value::Object(ObjectCell::new(
        "ValidationPlan",
        ValidationPlan::new(args.usize("observation_count")?, folds)?,
    )))
}
/// Return the plan's accepted observation count.
fn observation_count(object: &ObjectRef, _: &mut CallContext) -> BridgeResult<Value> {
    object.with::<ValidationPlan, _>(|plan| Ok(plan.observation_count().to_value()))
}
/// Copy literal training and validation index order.
fn folds(object: &ObjectRef, _: &mut CallContext) -> BridgeResult<Value> {
    object.with::<ValidationPlan, _>(|plan| {
        Ok(Value::List(
            plan.folds()
                .iter()
                .map(|fold| {
                    Value::Record(vec![
                        ("training_indices".into(), fold.training_indices.to_value()),
                        (
                            "validation_indices".into(),
                            fold.validation_indices.to_value(),
                        ),
                    ])
                })
                .collect(),
        ))
    })
}
/// Fit the selected native object under its checked lock.
fn selected_fit(object: &ObjectRef, args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let x = matrix(args.required("samples")?)?;
    let y = matrix(args.required("measures")?)?;
    let w = optional_vector(args.optional("weights"))?;
    object.with_mut::<SelectedState, _>(|state| {
        let _calls = state
            .sessions
            .iter()
            .map(|session| super::ModelCallGuard::new(session.clone(), &context.failure_latch))
            .collect::<Vec<_>>();
        state
            .model
            .fit_weighted(x.view(), y.view(), w.as_ref().map(|v| v.view()))?;
        Ok(Value::None)
    })
}
/// Append and refit the selected native object under its checked lock.
fn selected_update(
    object: &ObjectRef,
    args: &Args,
    context: &mut CallContext,
) -> BridgeResult<Value> {
    let x = matrix(args.required("samples")?)?;
    let y = matrix(args.required("measures")?)?;
    let w = optional_vector(args.optional("combined_weights"))?;
    object.with_mut::<SelectedState, _>(|state| {
        let _calls = state
            .sessions
            .iter()
            .map(|session| super::ModelCallGuard::new(session.clone(), &context.failure_latch))
            .collect::<Vec<_>>();
        match w {
            Some(w) => state.model.update_weighted(x.view(), y.view(), w.view())?,
            None => state.model.update(x.view(), y.view())?,
        };
        Ok(Value::None)
    })
}
/// Run unweighted native cross-validation.
fn cross_validate(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    cross_validate_impl(args, context, false)
}
/// Run ordinary native selection with default mean-squared loss.
fn select_model(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    select_impl(args, context, false)
}
/// Run native selection with optional literal plan and finite host loss.
fn select_model_with_policy(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    select_impl(args, context, false)
}

pub(super) const VALIDATION_PARAMS: &[Param] = &[
    required("model", ParamKind::Object),
    required("samples", ParamKind::RealArray),
    required("measures", ParamKind::RealArray),
    keyword("options", ParamKind::Optional(&ParamKind::Record), "None"),
];
pub(super) const SELECTION_PARAMS: &[Param] = &[
    required("candidates", ParamKind::List),
    required("samples", ParamKind::RealArray),
    required("measures", ParamKind::RealArray),
    keyword("options", ParamKind::Optional(&ParamKind::Record), "None"),
    keyword("plan", ParamKind::Optional(&ParamKind::Object), "None"),
    keyword("loss", ParamKind::Optional(&ParamKind::Callback), "None"),
];

/// Register implemented validation and model-selection operations and immutable plan objects.
pub(super) fn register(registry: &mut Registry) {
    operation(
        registry,
        "regression_metrics",
        "Per-output native metrics. Undefined ratios remain NaN; residuals are truth minus prediction.",
        const {
            &[
                required("truth", ParamKind::RealArray),
                required("predicted", ParamKind::RealArray),
                keyword(
                    "weights",
                    ParamKind::Optional(&ParamKind::RealArray),
                    "None",
                ),
                keyword(
                    "n_predictors",
                    ParamKind::Optional(&ParamKind::UInt),
                    "None",
                ),
            ]
        },
        regression_metrics,
    );
    operation(
        registry,
        "cross_validate",
        "Independent native fold fits and an all-data model with accepted-row evidence.",
        VALIDATION_PARAMS,
        cross_validate,
    );
    operation(
        registry,
        "select_model",
        "Select minimum held-out weighted mean-squared error and refit.",
        const {
            &[
                required("candidates", ParamKind::List),
                required("samples", ParamKind::RealArray),
                required("measures", ParamKind::RealArray),
                keyword("options", ParamKind::Optional(&ParamKind::Record), "None"),
            ]
        },
        select_model,
    );
    operation(
        registry,
        "select_model_with_policy",
        "Select with literal folds and optional complete-array host loss.",
        SELECTION_PARAMS,
        select_model_with_policy,
    );
    registry.register_class(const { Class { name: "ValidationPlan", doc: "Immutable literal accepted-row folds with exact held-out coverage.", constructor: Some(Operation { name: "ValidationPlan", family: "surrogate", doc: "Validate observation count and ordered disjoint training/validation index records.", params: &[required("observation_count", ParamKind::UInt), required("folds", ParamKind::List)], run: plan_new }), methods: &[], getters: &[Getter { name: "observation_count", doc: "Accepted observation count.", get: observation_count }, Getter { name: "folds", doc: "Detached literal fold records.", get: folds }] } }).expect("unique ValidationPlan class");
    registry
        .register_class(
            const {
                Class {
                    name: "SelectedSurrogate",
                    doc: "Selected heterogeneous native model. Returned only by model selection.",
                    constructor: None,
                    methods: &[
                        Method {
                            run: selected_fit,
                            ..super::model::MODEL_METHODS[0]
                        },
                        Method {
                            run: selected_update,
                            ..super::model::MODEL_METHODS[1]
                        },
                        super::model::MODEL_METHODS[2],
                    ],
                    getters: &[],
                }
            },
        )
        .expect("unique SelectedSurrogate class");
}
