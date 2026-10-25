//! Retained-label classifier models and complete physical classifier learning.
use super::classifier::{
    NativeClassifier, classification_result, classifier_object, classifier_value, labels,
};
use super::learning_workflow::WorkflowModel;
use super::*;
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

type Model = ClassifierWorkflowModel<NativeClassifier>;
impl WorkflowModel for Model {
    /// Copy the classifier and its retained finite label data.
    fn copied(&self) -> designopt_core::Result<Self> {
        self.snapshot_with(&mut |classifier| Ok(classifier.clone()))
    }
    /// Detach the actual classifier state and its historical labels.
    fn checkpoint(&self) -> designopt_core::Result<Self> {
        self.copied()
    }
    /// Move the classifier lifecycle state into its checked public object.
    fn into_object(self) -> Value {
        Value::Object(ObjectCell::new("WorkflowClassifier", self))
    }
    /// Copy only the exact retained-label object type.
    fn from_value(value: &Value, _: &FailureLatch) -> BridgeResult<Self> {
        value
            .as_object()?
            .with::<Model, _>(|model| Ok(model.copied()?))
    }
}
/// Copy a classifier configuration or complete retained-label model without inferring missing historical labels.
fn model_value(value: &Value) -> BridgeResult<Model> {
    let object = value.as_object()?;
    match object.class() {
        "Classifier" => Ok(Model::new(classifier_value(value)?)),
        "WorkflowClassifier" => object.with::<Model, _>(|model| Ok(model.copied()?)),
        _ => Err(BridgeError::type_error(
            "model must be Classifier or WorkflowClassifier",
        )),
    }
}
/// Construct normalized label provenance from one physical channel and inclusive response limits.
fn predicate_new(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let response = super::mapping_learning::response_choice(args.text("response")?)?;
    let limits = super::acquisition::limits_value(args.required("limits")?)?;
    Ok(Value::Object(ObjectCell::new(
        "ClassificationPredicate",
        ClassificationPredicate::new(response, limits.lower, limits.upper)?,
    )))
}
/// Compare normalized predicates, including scalar broadcasting.
fn matches(object: &ObjectRef, args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let other = args
        .object("other")?
        .with::<ClassificationPredicate, _>(|v| Ok(v.clone()))?;
    object.with::<ClassificationPredicate, _>(|value| Ok(value.matches(&other).to_value()))
}
/// Return the canonical physical response channel.
fn response(object: &ObjectRef, _: &mut CallContext) -> BridgeResult<Value> {
    object.with::<ClassificationPredicate, _>(|v| {
        Ok(match v.response {
            LearningResponseChoice::Performance => "performance",
            LearningResponseChoice::PhysicalFeasibility => "physical_feasibility",
        }
        .to_value())
    })
}
/// Copy normalized inclusive limits as an immutable object.
fn limits(object: &ObjectRef, _: &mut CallContext) -> BridgeResult<Value> {
    object.with::<ClassificationPredicate, _>(|v| {
        Ok(Value::Object(ObjectCell::new(
            "ResponseLimits",
            v.limits.clone(),
        )))
    })
}
/// Copy a native classifier configuration for subsequent lifecycle fitting.
fn new(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    Ok(Model::new(classifier_value(args.required("classifier")?)?).into_object())
}
/// Resume native fitted classifier state with explicit historical Boolean labels and predicate provenance.
fn from_fitted(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let classifier = classifier_value(args.required("classifier")?)?;
    let x = matrix(args.required("samples")?)?;
    let labels = labels(args.required("labels")?)?;
    let predicate = args
        .object("predicate")?
        .with::<ClassificationPredicate, _>(|v| Ok(v.clone()))?;
    Ok(Model::from_fitted(classifier, x.view(), labels.view(), predicate)?.into_object())
}
/// Fit exact finite zero/one targets through the native Boolean classifier conversion.
fn fit(object: &ObjectRef, args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let x = matrix(args.required("samples")?)?;
    let y = matrix(args.required("measures")?)?;
    let w = optional_vector(args.optional("weights"))?;
    object.with_mut::<Model, _>(|model| {
        model.fit_weighted(x.view(), y.view(), w.as_ref().map(|v| v.view()))?;
        Ok(Value::None)
    })
}
/// Append exact zero/one targets through native transactional update semantics.
fn update(object: &ObjectRef, args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let x = matrix(args.required("samples")?)?;
    let y = matrix(args.required("measures")?)?;
    let w = optional_vector(args.optional("combined_weights"))?;
    object.with_mut::<Model, _>(|model| {
        match w {
            Some(w) => model.update_weighted(x.view(), y.view(), w.view())?,
            None => model.update(x.view(), y.view())?,
        };
        Ok(Value::None)
    })
}
/// Return signed native decisions as one response column with unavailable predictive standard deviation.
fn predict(object: &ObjectRef, args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let x = matrix(args.required("samples")?)?;
    object.with::<Model, _>(|model| Ok(prediction_object(model.predict(x.view())?)))
}
/// Return actual native classifier labels, signed margins, and optional probabilities.
fn classify(object: &ObjectRef, args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let x = matrix(args.required("samples")?)?;
    object.with::<Model, _>(|model| Ok(classification_result(model.classify(x.view())?)))
}
/// Copy the actual classifier with family-specific fit diagnostics.
fn classifier(object: &ObjectRef, _: &mut CallContext) -> BridgeResult<Value> {
    object.with::<Model, _>(|v| Ok(classifier_object(v.classifier().clone())))
}
/// Copy retained actual Boolean labels or return None before fitting.
fn retained_labels(object: &ObjectRef, _: &mut CallContext) -> BridgeResult<Value> {
    object.with::<Model, _>(|v| Ok(v.labels().to_value()))
}
/// Copy retained labeling provenance or return None before a workflow supplies it.
fn predicate(object: &ObjectRef, _: &mut CallContext) -> BridgeResult<Value> {
    object.with::<Model, _>(|v| {
        Ok(v.predicate()
            .map(|p| Value::Object(ObjectCell::new("ClassificationPredicate", p.clone())))
            .to_value())
    })
}
/// Copy retained accepted designs and zero/one targets.
fn training_data(object: &ObjectRef, _: &mut CallContext) -> BridgeResult<Value> {
    object.with::<Model, _>(|v| super::model::training_record(v.training_data()))
}

/// Copy native boundary diagnostics with typed arrays, preserving actual pool and prediction counters.
fn boundary_result(record: &ClassifierBoundaryDiagnostics) -> BridgeResult<Value> {
    let mut result = Record::new();
    result.set_item("candidate_pools", record.candidate_pools)?;
    result.set_item("proposed_rows", record.proposed_rows)?;
    result.set_item("novel_rows", record.novel_rows)?;
    result.set_item("skipped_known_rows", record.skipped_known_rows)?;
    result.set_item("predictor_calls", record.predictor_calls)?;
    result.set_item("predictor_rows", record.predictor_rows)?;
    result.set_item("used_retry", record.used_retry)?;
    result.set_item("proposals", &record.proposals)?;
    result.set_item("candidates", &record.candidates)?;
    result.set_item("signed_decisions", &record.signed_decisions)?;
    result.set_item("proposal_decisions", &record.proposal_decisions)?;
    Ok(result.finish())
}
/// Run native physical classifier lifecycle learning with unchanged pool and bounded retry controls.
fn train_classifier_workflow(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let model = model_value(args.required("model")?)?;
    let evaluator = args.callback("evaluate")?.clone();
    let bounds = bounds_value(args.required("bounds")?)?;
    let limits = super::acquisition::limits_value(args.required("limits")?)?;
    let choice = super::mapping_learning::response_choice(
        args.get("response")
            .map(Value::as_text)
            .transpose()?
            .unwrap_or("performance"),
    )?;
    let options = super::workflow_options::workflow_options(args.optional("options"))?;
    let initial = super::mapping_learning::initialization(args, model.copied()?)?;
    let mut settings = ClassifierBoundaryOptions::default();
    if let Some(value) = args.optional("strategy_options") {
        for (name, value) in Args::options(
            value,
            "classifier boundary",
            &["candidate_count", "retain_candidates"],
        )? {
            match name.as_str() {
                "candidate_count" => settings.candidate_count = checked_extract(value)?,
                "retain_candidates" => settings.retain_candidates = checked_extract(value)?,
                _ => unreachable!(),
            }
        }
    }
    let sampler = callback(args, "sampler")?;
    let latch = context.failure_latch.clone();
    let mut sample = |region: &designopt_core::DesignBox, count: usize, _: &mut dyn RngCore| {
        host_result(
            &latch,
            invoke_host(
                sampler.as_ref().expect("installed proposal sampler"),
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
    let mut strategy = ClassifierBoundaryStrategy {
        options: settings,
        ..Default::default()
    };
    if sampler.is_some() {
        strategy.sampler = Some(&mut sample);
    }
    let mut rng = ChaCha8Rng::seed_from_u64(defaulted(args, "seed", 0u64)?);
    let result = super::mapping_learning::with_mapping_callbacks(
        args,
        context,
        &options,
        &boundary_result,
        |callbacks| {
            Ok(designopt_surrogate::train_classifier_workflow(
                || Ok(model.classifier().clone()),
                |rows| super::mapping_learning::evaluate(&evaluator, &latch, rows),
                &bounds,
                &limits,
                initial,
                &mut strategy,
                &options,
                callbacks,
                choice,
                &mut rng,
            )?)
        },
    )?;
    super::mapping_learning::mapping_result(result, latch, &boundary_result)
}

/// Register real retained-label objects, the from_fitted factory, and complete classifier lifecycle execution.
pub(super) fn register(registry: &mut Registry) {
    registry
        .register_class(
            const {
                Class {
                    name: "ClassificationPredicate",
                    doc: "Immutable response channel and normalized inclusive labeling limits.",
                    constructor: Some(Operation {
                        name: "ClassificationPredicate",
                        family: "surrogate",
                        doc: "Construct exact label provenance.",
                        params: &[
                            required("response", ParamKind::Text),
                            required("limits", ParamKind::Object),
                        ],
                        run: predicate_new,
                    }),
                    methods: &[Method {
                        name: "matches",
                        doc: "Compare normalized predicates with scalar broadcasting.",
                        params: &[required("other", ParamKind::Object)],
                        run: matches,
                    }],
                    getters: &[
                        Getter {
                            name: "response",
                            doc: "Canonical response channel.",
                            get: response,
                        },
                        Getter {
                            name: "limits",
                            doc: "Detached normalized limits.",
                            get: limits,
                        },
                    ],
                }
            },
        )
        .expect("unique ClassificationPredicate class");
    registry
        .register_class(const { Class {
            name: "WorkflowClassifier",
            doc: "Native classifier with exact finite historical Boolean labels and provenance.",
            constructor: Some(Operation {
                name: "WorkflowClassifier",
                family: "surrogate",
                doc: "Copy classifier configuration without inferring historical labels.",
                params: &[required("classifier", ParamKind::Object)],
                run: new,
            }),
            methods: &[
                Method {
                    run: fit,
                    ..super::model::MODEL_METHODS[0]
                },
                Method {
                    run: update,
                    ..super::model::MODEL_METHODS[1]
                },
                Method {
                    name: "predict",
                    doc: "Signed decision Prediction with no uncertainty.",
                    params: &[required("samples", ParamKind::RealArray)],
                    run: predict,
                },
                Method {
                    name: "classify",
                    doc: "Actual labels, signed decisions, and available probabilities.",
                    params: &[required("samples", ParamKind::RealArray)],
                    run: classify,
                },
            ],
            getters: &[
                Getter {
                    name: "classifier",
                    doc: "Detached native classifier.",
                    get: classifier,
                },
                Getter {
                    name: "labels",
                    doc: "Retained Boolean labels or None.",
                    get: retained_labels,
                },
                Getter {
                    name: "predicate",
                    doc: "Retained labeling provenance or None.",
                    get: predicate,
                },
                Getter {
                    name: "training_data",
                    doc: "Detached finite training rows and exact zero/one targets.",
                    get: training_data,
                },
            ],
        } })
        .expect("unique WorkflowClassifier class");
    operation(
        registry,
        "WorkflowClassifier.from_fitted",
        "Resume a fitted native classifier using explicit finite historical designs, Boolean labels, and predicate provenance.",
        const {
            &[
                required("classifier", ParamKind::Object),
                required("samples", ParamKind::RealArray),
                required("labels", ParamKind::BoolArray),
                required("predicate", ParamKind::Object),
            ]
        },
        from_fitted,
    );
    operation(
        registry,
        "train_classifier_workflow",
        "Native physical classifier lifecycle. Boundary margins rank candidates without probability claims.",
        const {
            &[
                required("model", ParamKind::Object),
                required("evaluate", ParamKind::Callback),
                required("bounds", ParamKind::Object),
                required("limits", ParamKind::Object),
                keyword("response", ParamKind::Text, "performance"),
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
                keyword("options", ParamKind::Optional(&ParamKind::Record), "None"),
                keyword(
                    "strategy_options",
                    ParamKind::Optional(&ParamKind::Record),
                    "None",
                ),
                keyword("callbacks", ParamKind::Optional(&ParamKind::Record), "None"),
                keyword("sampler", ParamKind::Optional(&ParamKind::Callback), "None"),
                keyword("trace", ParamKind::Optional(&ParamKind::Callback), "None"),
                keyword("seed", ParamKind::UInt, "0"),
            ]
        },
        train_classifier_workflow,
    );
}
