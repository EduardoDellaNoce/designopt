//! Native Boolean classifier objects. Signed margins are not calibrated probabilities.
use super::*;
#[path = "classifier_native.rs"]
mod native;
pub(super) use native::NativeClassifier;

/// Read a rank-one Boolean array. Integer and real labels do not substitute for Boolean labels.
pub(super) fn labels(value: &Value) -> BridgeResult<Array1<bool>> {
    let (shape, data) = value.as_bool_array()?;
    if shape.len() != 1 {
        return Err(BridgeError::type_error(
            "labels must be a rank-one Boolean array",
        ));
    }
    Ok(Array1::from_vec(data.to_vec()))
}
/// Copy a checked native classifier template.
pub(super) fn classifier_value(value: &Value) -> BridgeResult<NativeClassifier> {
    value
        .as_object()?
        .with::<NativeClassifier, _>(|model| Ok(model.clone()))
}
/// Wrap a detached classifier state.
pub(super) fn classifier_object(model: NativeClassifier) -> Value {
    Value::Object(ObjectCell::new("Classifier", model))
}
/// Copy actual Boolean labels, signed decisions, and available native probabilities.
pub(super) fn classification_result(prediction: ClassificationPrediction) -> Value {
    Value::Record(vec![
        ("labels".into(), prediction.labels.to_value()),
        ("decision".into(), prediction.decision.to_value()),
        (
            "probability_true".into(),
            prediction.probability_true.to_value(),
        ),
    ])
}
/// Construct a native SVM or logistic classifier with its exact native family options.
fn new(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let kind = args
        .get("kind")
        .map(Value::as_text)
        .transpose()?
        .unwrap_or("svm");
    Ok(classifier_object(native::construct_classifier(
        kind,
        args.optional("options"),
    )?))
}
/// Fit native labels and optional nonnegative row weights transactionally.
fn fit(object: &ObjectRef, args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let x = matrix(args.required("samples")?)?;
    let labels = labels(args.required("labels")?)?;
    let weights = optional_vector(args.optional("weights"))?;
    object.with_mut::<NativeClassifier, _>(|model| {
        model.fit_labels(x.view(), labels.view(), weights.as_ref().map(|v| v.view()))?;
        Ok(Value::None)
    })
}
/// Classify finite sample-major rows through the actual native family.
fn classify(object: &ObjectRef, args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let samples = matrix(args.required("samples")?)?;
    object.with::<NativeClassifier, _>(|model| {
        Ok(classification_result(model.classify(samples.view())?))
    })
}
/// Copy all native classifier diagnostics without interpreting convergence as accuracy.
fn diagnostics(object: &ObjectRef, _: &mut CallContext) -> BridgeResult<Value> {
    object.with::<NativeClassifier, _>(|model| Ok(native::diagnostics_native(model)?.into_value()))
}
macro_rules! svm_getter {
    ($name:ident) => {
        /// Copy available native SVM evidence. Unfitted and logistic state return None.
        fn $name(object: &ObjectRef, _: &mut CallContext) -> BridgeResult<Value> {
            object.with::<NativeClassifier, _>(|model| {
                Ok(match model {
                    NativeClassifier::Svm(model) => model.$name().map(ToValue::to_value).to_value(),
                    _ => Value::None,
                })
            })
        }
    };
}
svm_getter!(support_vectors);
svm_getter!(center);
svm_getter!(scale);
/// Register the real native classifier constructor and implemented members.
pub(super) fn register(registry: &mut Registry) {
    registry.register_class(const { Class { name: "Classifier", doc: "Native SVM or logistic classifier. SVM probabilities remain unavailable.", constructor: Some(Operation { name: "Classifier", family: "surrogate", doc: "Construct an unfitted classifier without changing native search budgets.", params: &[optional("kind", ParamKind::Text, "svm"), keyword("options", ParamKind::Optional(&ParamKind::Record), "None")], run: new }), methods: &[
        Method { name: "fit", doc: "Fit sample-major designs to actual Boolean labels and optional observation weights.", params: &[required("samples", ParamKind::RealArray), required("labels", ParamKind::BoolArray), keyword("weights", ParamKind::Optional(&ParamKind::RealArray), "None")], run: fit },
        Method { name: "classify", doc: "Return labels, signed decisions, and optional native probabilities.", params: &[required("samples", ParamKind::RealArray)], run: classify },
    ], getters: &[Getter { name: "diagnostics", doc: "Native fit/search evidence, or None.", get: diagnostics }, Getter { name: "support_vectors", doc: "Original-coordinate SVM support vectors, or None.", get: support_vectors }, Getter { name: "center", doc: "Original-coordinate SVM center, or None.", get: center }, Getter { name: "scale", doc: "Positive native SVM scale, or None.", get: scale }] } }).expect("unique Classifier class");
}
