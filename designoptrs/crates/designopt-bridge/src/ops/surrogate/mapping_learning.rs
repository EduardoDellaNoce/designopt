//! Complete physical channels and typed metadata around selected-response native learning.
use super::learning_workflow::{WorkflowModel, require_none, with_callbacks, with_strategy};
use super::*;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Copy a checked physical evaluation. Metadata keeps the same typed handle identity when present.
pub(super) fn evaluation_value(value: &Value) -> BridgeResult<LearningEvaluation<Value>> {
    value
        .as_object()?
        .with::<LearningEvaluation<Value>, _>(|record| {
            Ok(LearningEvaluation {
                performance: record.performance.clone(),
                physical_feasibility: record.physical_feasibility.clone(),
                metadata: record.metadata.clone(),
            })
        })
}
/// Move a complete physical record into an immutable public object.
pub(super) fn evaluation_object(record: &LearningEvaluation<Value>) -> Value {
    Value::Object(ObjectCell::new(
        "LearningEvaluation",
        LearningEvaluation {
            performance: record.performance.clone(),
            physical_feasibility: record.physical_feasibility.clone(),
            metadata: record.metadata.clone(),
        },
    ))
}
/// Invoke a physical callback. It returns the explicit LearningEvaluation object.
pub(super) fn evaluate(
    callback: &CallbackRef,
    latch: &FailureLatch,
    rows: ArrayView2<'_, f64>,
) -> designopt_core::Result<LearningEvaluation<Value>> {
    host_result(
        latch,
        invoke_host(callback, latch, vec![rows.to_value()], None)
            .and_then(|v| evaluation_value(&v)),
    )
}
/// Parse the exact physical response channel used by regression or classifier labeling.
pub(super) fn response_choice(value: &str) -> BridgeResult<LearningResponseChoice> {
    match designopt_core::choice!(value, ["performance", "physical-feasibility"]) {
        Some("performance") => Ok(LearningResponseChoice::Performance),
        Some("physical-feasibility") => Ok(LearningResponseChoice::PhysicalFeasibility),
        _ => Err(BridgeError::invalid(
            "response must be performance or physical_feasibility",
        )),
    }
}
/// Resolve one native mapping initialization route. Complete historical channels may accompany exterior finite designs.
pub(super) fn initialization<M: WorkflowModel>(
    args: &Args,
    model: M,
) -> BridgeResult<MappingLearningInitialization<M, Value>> {
    let mode = args
        .get("initialization")
        .map(Value::as_text)
        .transpose()?
        .unwrap_or("sample");
    let x = optional_matrix(args.optional("initial_designs"))?;
    let evaluation = args
        .optional("initial_evaluation")
        .map(evaluation_value)
        .transpose()?;
    let region = args
        .optional("initial_region")
        .map(bounds_value)
        .transpose()?;
    match (mode, x, evaluation, region) {
        ("sample", None, None, region) => Ok(MappingLearningInitialization::Sample { region }),
        ("model", None, None, None) => Ok(MappingLearningInitialization::Model(model)),
        ("designs", Some(x), None, None) => Ok(MappingLearningInitialization::Designs(x)),
        ("observations", Some(samples), Some(evaluation), None) => {
            Ok(MappingLearningInitialization::Observations {
                samples,
                evaluation,
            })
        }
        _ => Err(BridgeError::invalid(
            "initialization requires sample with optional region, model without arrays, designs with initial_designs, or observations with initial_designs and initial_evaluation",
        )),
    }
}

/// Copy a physical batch record without inventing an evaluation for an empty requested round.
fn evaluation_record(record: &MappingLearningEvaluationRecord<Value>) -> Value {
    Value::Record(vec![
        ("iteration".into(), record.iteration.to_value()),
        (
            "evaluation".into(),
            record
                .evaluation
                .as_ref()
                .map(|v| evaluation_object(v))
                .to_value(),
        ),
    ])
}
/// Copy complete native mapping aggregates beside the selected-response lifecycle result.
pub(super) fn mapping_result<M: WorkflowModel, A>(
    record: MappingLearningResult<M, Value, A, Value>,
    latch: FailureLatch,
    state: &impl Fn(&A) -> BridgeResult<Value>,
) -> BridgeResult<Value> {
    let mut result = Record::new();
    result.set_item(
        "predicate",
        record
            .predicate
            .map(|v| Value::Object(ObjectCell::new("ClassificationPredicate", v))),
    )?;
    result.set_item(
        "learning",
        super::workflow_results::workflow_with_state(record.learning, latch, state)?,
    )?;
    result.set_item(
        "initial_evaluation",
        record
            .initial_evaluation
            .as_ref()
            .map(|v| evaluation_object(v)),
    )?;
    result.set_item("performance", record.performance)?;
    result.set_item("physical_feasibility", record.physical_feasibility)?;
    result.set_item(
        "evaluation_history",
        record
            .evaluation_history
            .map(|records| records.iter().map(evaluation_record).collect::<Vec<_>>()),
    )?;
    result.set_item(
        "final_checkpoint_evaluation",
        record
            .final_checkpoint_evaluation
            .as_ref()
            .map(evaluation_record),
    )?;
    Ok(result.finish())
}

/// Reborrow every optional native collaborator for the enriched mapping trace's local lifetime.
fn scoped_callbacks<'a, 'b: 'a, M, A>(
    callbacks: &'a mut LearningWorkflowCallbacks<'b, M, Value, A>,
) -> LearningWorkflowCallbacks<'a, M, Value, A> {
    LearningWorkflowCallbacks {
        initial_sampler: callbacks
            .initial_sampler
            .as_mut()
            .map(|v| &mut **v as &mut dyn BoxSamplingFunction),
        fitter: callbacks
            .fitter
            .as_mut()
            .map(|v| &mut **v as &mut dyn LearningModelFitter<M>),
        parameter_snapshotter: callbacks
            .parameter_snapshotter
            .as_mut()
            .map(|v| &mut **v as &mut dyn FnMut(&M) -> designopt_core::Result<Value>),
        model_snapshotter: callbacks
            .model_snapshotter
            .as_mut()
            .map(|v| &mut **v as &mut dyn FnMut(&M) -> designopt_core::Result<M>),
        trace_sink: callbacks.trace_sink.as_mut().map(|v| {
            &mut **v
                as &mut dyn FnMut(
                    &LearningWorkflowIteration<M, Value, A>,
                ) -> designopt_core::Result<()>
        }),
    }
}

/// Borrow base lifecycle callbacks and an optional enriched physical trace during one native mapping runner call.
pub(super) fn with_mapping_callbacks<M: WorkflowModel, A, R>(
    args: &Args,
    context: &CallContext,
    options: &LearningWorkflowOptions,
    state: &impl Fn(&A) -> BridgeResult<Value>,
    run: impl FnOnce(MappingLearningCallbacks<'_, M, Value, A, Value>) -> BridgeResult<R>,
) -> BridgeResult<R> {
    let trace = callback(args, "trace")?;
    let latch = context.failure_latch.clone();
    with_callbacks(args, context, options, state, |callbacks| {
        let mut enriched = |event: &MappingLearningEvent<'_, M, Value, A, Value>| {
            let result = (|| {
                let mut record = Record::new();
                record.set_item(
                    "round",
                    super::workflow_results::iteration_with_state(
                        event.round,
                        latch.clone(),
                        state,
                    )?,
                )?;
                record.set_item("evaluation", event.evaluation.map(evaluation_object))?;
                require_none(
                    invoke_host(
                        trace.as_ref().expect("installed enriched trace"),
                        &latch,
                        vec![record.into_value()],
                        None,
                    )?,
                    "trace",
                )
            })();
            host_result(&latch, result)
        };
        run(MappingLearningCallbacks {
            learning: scoped_callbacks(callbacks),
            trace_sink: if trace.is_some() {
                Some(&mut enriched)
            } else {
                None
            },
        })
    })
}

/// Run selected-response native learning while retaining all optional physical channels and metadata.
fn train_mapping_workflow(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let model = model_template(args.object("model")?, context)?;
    let _model_call = model.scoped_latch(&context.failure_latch);
    let bounds = bounds_value(args.required("bounds")?)?;
    let evaluator = args.callback("evaluate")?.clone();
    let initial = initialization(args, model.clone())?;
    let strategy = args
        .get("strategy")
        .map(Value::as_text)
        .transpose()?
        .unwrap_or("uncertainty");
    let strategy = designopt_core::choice!(strategy, ["scheduled_top_down"]).unwrap_or(strategy);
    let options = super::workflow_options::workflow_options_from(
        if strategy == "scheduled_top_down" {
            LearningWorkflowOptions::top_down()
        } else {
            LearningWorkflowOptions::default()
        },
        args.optional("options"),
    )?;
    let mut choice = response_choice(
        args.get("response")
            .map(Value::as_text)
            .transpose()?
            .unwrap_or("performance"),
    )?;
    let selector = callback(args, "selector")?;
    let latch = context.failure_latch.clone();
    let mut selected = |record: &LearningEvaluation<Value>| {
        host_result(
            &latch,
            invoke_host(
                selector.as_ref().expect("installed response selector"),
                &latch,
                vec![evaluation_object(record)],
                None,
            )
            .and_then(|v| matrix(&v)),
        )
    };
    let selected: &mut dyn LearningMeasureSelector<Value> = if selector.is_some() {
        &mut selected
    } else {
        &mut choice
    };
    let state = |_: &()| Ok(Value::None);
    let mut rng = ChaCha8Rng::seed_from_u64(defaulted(args, "seed", 0u64)?);
    let record = with_strategy(args, context, |strategy| {
        with_mapping_callbacks(args, context, &options, &state, |callbacks| {
            Ok(designopt_surrogate::train_mapping_workflow(
                || Ok(model.clone()),
                |rows| evaluate(&evaluator, &latch, rows),
                &bounds,
                initial,
                strategy,
                &options,
                callbacks,
                selected,
                &mut rng,
            )?)
        })
    })?;
    mapping_result(record, latch, &state)
}

/// Validate optional physical groups. Unavailable and present-empty groups remain distinct.
fn new(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let record = LearningEvaluation::new(
        optional_matrix(args.optional("performance"))?,
        optional_matrix(args.optional("physical_feasibility"))?,
        args.optional("metadata").cloned(),
    )?;
    Ok(evaluation_object(&record))
}
/// Copy both native mapping channels, including present zero-column groups, and typed metadata.
fn from_response(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    args.object("response")?
        .with::<designopt_core::MappingResponse, _>(|response| {
            Ok(evaluation_object(&LearningEvaluation::from_core(
                response,
                args.optional("metadata").cloned(),
            )))
        })
}
/// Copy the available performance group.
fn performance(object: &ObjectRef, _: &mut CallContext) -> BridgeResult<Value> {
    object.with::<LearningEvaluation<Value>, _>(|v| Ok(v.performance.to_value()))
}
/// Copy the available physical-feasibility group.
fn physical_feasibility(object: &ObjectRef, _: &mut CallContext) -> BridgeResult<Value> {
    object.with::<LearningEvaluation<Value>, _>(|v| Ok(v.physical_feasibility.to_value()))
}
/// Copy typed metadata. Object and callback handles keep their owner-thread identity.
fn metadata(object: &ObjectRef, _: &mut CallContext) -> BridgeResult<Value> {
    object.with::<LearningEvaluation<Value>, _>(|v| Ok(v.metadata.to_value()))
}
/// Register real physical-evaluation objects, a qualified factory, and mapping-aware learning.
pub(super) fn register(registry: &mut Registry) {
    registry.register_class(const { Class { name: "LearningEvaluation", doc: "Optional physical channels with typed metadata. Signed infinity is valid; NaN is invalid.", constructor: Some(Operation { name: "LearningEvaluation", family: "surrogate", doc: "Copy aligned optional channels without conflating unavailable and present-empty arrays.", params: &[optional("performance", ParamKind::Optional(&ParamKind::RealArray), "None"), optional("physical_feasibility", ParamKind::Optional(&ParamKind::RealArray), "None"), optional("metadata", ParamKind::Any, "None")], run: new }), methods: &[], getters: &[Getter { name: "performance", doc: "Copied available performance rows.", get: performance }, Getter { name: "physical_feasibility", doc: "Copied available physical rows.", get: physical_feasibility }, Getter { name: "metadata", doc: "Typed metadata or None.", get: metadata }] } }).expect("unique LearningEvaluation class");
    operation(
        registry,
        "LearningEvaluation.from_response",
        "Copy both native MappingResponse channels and optional metadata.",
        const {
            &[
                required("response", ParamKind::Object),
                optional("metadata", ParamKind::Any, "None"),
            ]
        },
        from_response,
    );
    operation(
        registry,
        "train_mapping_workflow",
        "Native selected-response lifecycle with complete physical channels, metadata, snapshots, and enriched trace.",
        const {
            &[
                required("model", ParamKind::Object),
                required("evaluate", ParamKind::Callback),
                required("bounds", ParamKind::Object),
                keyword("response", ParamKind::Text, "performance"),
                keyword(
                    "selector",
                    ParamKind::Optional(&ParamKind::Callback),
                    "None",
                ),
                keyword("initialization", ParamKind::Text, "sample"),
                keyword(
                    "initial_designs",
                    ParamKind::Optional(&ParamKind::RealArray),
                    "None",
                ),
                keyword(
                    "initial_evaluation",
                    ParamKind::Optional(&ParamKind::Object),
                    "None",
                ),
                keyword(
                    "initial_region",
                    ParamKind::Optional(&ParamKind::Object),
                    "None",
                ),
                keyword("strategy", ParamKind::Text, "uncertainty"),
                keyword("limits", ParamKind::Optional(&ParamKind::Object), "None"),
                keyword("options", ParamKind::Optional(&ParamKind::Record), "None"),
                keyword(
                    "strategy_options",
                    ParamKind::Optional(&ParamKind::Record),
                    "None",
                ),
                keyword("callbacks", ParamKind::Optional(&ParamKind::Record), "None"),
                keyword(
                    "limit_selector",
                    ParamKind::Optional(&ParamKind::Object),
                    "None",
                ),
                keyword(
                    "exploration_selector",
                    ParamKind::Optional(&ParamKind::Object),
                    "None",
                ),
                keyword("trace", ParamKind::Optional(&ParamKind::Callback), "None"),
                keyword("seed", ParamKind::UInt, "0"),
            ]
        },
        train_mapping_workflow,
    );
}
