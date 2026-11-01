//! Native model_work options and operation handlers.

use super::evidence::to_value;
use super::shared::*;
use crate::*;
use designopt_core::{
    DeficitConversionPolicy, DeficitScore, DesignEvaluation, DesignEvaluator, DistanceMetric,
    StatisticalDistance,
};
use designopt_sso::evaluation::*;
use designopt_sso::model_work::*;
use ndarray::{Array1, ArrayView1, ArrayView2};

/// Read work_policy inputs with strict typed values and unchanged native defaults.
pub(super) fn work_policy(dictionary: Option<&Value>) -> BridgeResult<ModelWorkPolicy> {
    let mut policy = ModelWorkPolicy::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary.as_record()? {
            match key.as_str() {
                "maximum_rows" => policy.maximum_rows = read(value)?,
                name => {
                    return Err(BridgeError::invalid(format!(
                        "unknown model-work option: {name}"
                    )));
                }
            }
        }
    }
    Ok(policy)
}

/// Read path_policy inputs with strict typed values and unchanged native defaults.
fn path_policy(value: &Value) -> BridgeResult<CompensationPathPolicy> {
    if value.as_text().is_ok_and(|value| value == "input_order") {
        return Ok(CompensationPathPolicy::InputOrder);
    }
    let dictionary = value;
    if dictionary.as_record()?.len() != 1 {
        return Err(BridgeError::invalid("path needs exactly nearest_neighbor"));
    }
    let value = dictionary
        .field("nearest_neighbor")?
        .ok_or_else(|| BridgeError::invalid("path needs input_order or nearest_neighbor"))?;
    let dictionary = value;
    let (mut starts, mut maximum_starts, mut normalize) = (Some(1), 256, true);
    for (key, value) in dictionary.as_record()? {
        match key.as_str() {
            "starts" => starts = read(value)?,
            "maximum_starts" => maximum_starts = read(value)?,
            "normalize" => normalize = read(value)?,
            name => {
                return Err(BridgeError::invalid(format!(
                    "unknown nearest-neighbor path option: {name}"
                )));
            }
        }
    }
    Ok(CompensationPathPolicy::NearestNeighbor {
        starts,
        maximum_starts,
        normalize,
    })
}

/// Read compensation_scoring inputs with strict typed values and unchanged native defaults.
fn compensation_scoring(dictionary: Option<&Value>) -> BridgeResult<CompensationScoring> {
    let mut options = CompensationScoring::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary.as_record()? {
            match key.as_str() {
                "performance_weights" => {
                    options.performance_weights = if matches!(value, Value::None) {
                        None
                    } else {
                        scalar_vector(value)?
                    }
                }
                "physical_weights" => {
                    options.physical_weights = if matches!(value, Value::None) {
                        None
                    } else {
                        scalar_vector(value)?
                    }
                }
                "performance_policy" => {
                    options.performance_policy = super::sso::scoring_from_value(value)?
                }
                "physical_policy" => {
                    options.physical_policy = super::sso::scoring_from_value(value)?
                }
                name => {
                    return Err(BridgeError::invalid(format!(
                        "unknown compensation_scoring option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Read compensation_search inputs with strict typed values and unchanged native defaults.
fn compensation_search(dictionary: Option<&Value>) -> BridgeResult<CompensationSearchOptions> {
    let mut options = CompensationSearchOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary.as_record()? {
            match key.as_str() {
                "initial_step_fraction" => options.initial_step_fraction = read(value)?,
                "contraction" => options.contraction = read(value)?,
                "minimum_step_fraction" => options.minimum_step_fraction = read(value)?,
                "maximum_sweeps" => options.maximum_sweeps = read(value)?,
                "stop_when_satisfied" => options.stop_when_satisfied = read(value)?,
                name => {
                    return Err(BridgeError::invalid(format!(
                        "unknown compensation_search option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Read compensation_retention inputs with strict typed values and unchanged native defaults.
fn compensation_retention(dictionary: Option<&Value>) -> BridgeResult<CompensationRetention> {
    let mut options = CompensationRetention::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary.as_record()? {
            match key.as_str() {
                "path" => options.path = read(value)?,
                "designs" => options.designs = read(value)?,
                "scores" => options.scores = read(value)?,
                "initial_counts" => options.initial_counts = read(value)?,
                "searches" => options.searches = read(value)?,
                "evaluations" => options.evaluations = read(value)?,
                "base_evaluations" => options.base_evaluations = read(value)?,
                name => {
                    return Err(BridgeError::invalid(format!(
                        "unknown compensation_retention option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Read compensation_options inputs with strict typed values and unchanged native defaults.
fn compensation_options(dictionary: Option<&Value>) -> BridgeResult<CompensationOptions> {
    let mut options = CompensationOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary.as_record()? {
            match key.as_str() {
                "initial_design" => {
                    options.initial_design = if matches!(value, Value::None) {
                        None
                    } else {
                        scalar_vector(value)?
                    }
                }
                "additional_starts" => {
                    options.additional_starts = value
                        .as_list()?
                        .iter()
                        .map(vector)
                        .collect::<BridgeResult<Vec<_>>>()?
                }
                "use_closest" => options.use_closest = read(value)?,
                "use_current" => options.use_current = read(value)?,
                "use_given_initial" => options.use_given_initial = read(value)?,
                "use_center" => options.use_center = read(value)?,
                "use_additional" => options.use_additional = read(value)?,
                "do_not_optimize_if_initial_is_valid" => {
                    options.do_not_optimize_if_initial_is_valid = read(value)?
                }
                "maximum_optimizations" => options.maximum_optimizations = read(value)?,
                "maximum_closest" => options.maximum_closest = read(value)?,
                "append_new_closest" => options.append_new_closest = read(value)?,
                "include_invalid_in_closest" => options.include_invalid_in_closest = read(value)?,
                "maximum_cached_designs" => options.maximum_cached_designs = read(value)?,
                "normalize_witness_dimensions" => {
                    options.normalize_witness_dimensions = read(value)?
                }
                "noisy_repeats" => options.noisy_repeats = read(value)?,
                "accept_full_space_samples" => options.accept_full_space_samples = read(value)?,
                "requirement_widths" => options.requirement_widths = read(value)?,
                "model_work" => options.model_work = work_policy(Some(value))?,
                "scoring" => options.scoring = compensation_scoring(Some(value))?,
                "selection_policy" => {
                    options.selection_policy = match value.as_text()? {
                        "performance_score" => CompensationSelectionPolicy::PerformanceScore,
                        "physical_violation_then_performance" => {
                            CompensationSelectionPolicy::PhysicalViolationThenPerformance
                        }
                        _ => {
                            return Err(BridgeError::invalid(
                                "invalid compensation selection policy",
                            ));
                        }
                    }
                }
                "search" => options.search = compensation_search(Some(value))?,
                "path" => options.path = path_policy(value)?,
                "distance" => options.distance = distance_policy(value)?,
                "component_index" => options.component_index = read(value)?,
                "retention" => options.retention = compensation_retention(Some(value))?,
                name => {
                    return Err(BridgeError::invalid(format!(
                        "unknown compensation_options option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Read threshold_options inputs with strict typed values and unchanged native defaults.
fn threshold_options(dictionary: Option<&Value>) -> BridgeResult<ScoreThreshold> {
    let mut threshold = ScoreThreshold::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary.as_record()? {
            match key.as_str() {
                "interval" => threshold.interval = read(value)?,
                "weights" => {
                    threshold.weights = if matches!(value, Value::None) {
                        None
                    } else {
                        scalar_vector(value)?
                    }
                }
                "scoring" => threshold.scoring = super::sso::scoring_from_value(value)?,
                "calibration" => {
                    threshold.calibration = match value.as_text()? {
                        "unspecified" => CalibrationEvidence::Unspecified,
                        "observed_errors" => CalibrationEvidence::ObservedErrors,
                        "no_errors_conservative" => CalibrationEvidence::NoErrorsConservative,
                        "no_errors_empirical" => CalibrationEvidence::NoErrorsEmpirical,
                        "insufficient_evidence" => CalibrationEvidence::InsufficientEvidence,
                        _ => return Err(BridgeError::invalid("invalid calibration evidence")),
                    }
                }
                name => {
                    return Err(BridgeError::invalid(format!(
                        "unknown uncertainty threshold option: {name}"
                    )));
                }
            }
        }
    }
    Ok(threshold)
}

/// Parse supplied or pooled native distance choices. Statistical preparation stays in the native adapter.
fn distance_policy(value: &Value) -> BridgeResult<CompensationDistancePolicy> {
    if value.as_record()?.len() != 1 {
        return Err(BridgeError::invalid(
            "distance needs exactly supplied or pooled",
        ));
    }
    if let Some(value) = value.field("supplied")? {
        let metric = if let Value::Text(name) = value {
            match name.as_str() {
                "euclidean" => DistanceMetric::Euclidean,
                "squared_euclidean" => DistanceMetric::SquaredEuclidean,
                "manhattan" => DistanceMetric::Manhattan,
                "chebyshev" => DistanceMetric::Chebyshev,
                _ => return Err(BridgeError::invalid("unsupported supplied distance metric")),
            }
        } else {
            let entries = value.as_record()?;
            if entries.len() != 1 {
                return Err(BridgeError::invalid(
                    "parameterized metric needs one parameter group",
                ));
            }
            let (name, parameters) = &entries[0];
            if parameters.as_record()?.len() != 1 {
                return Err(BridgeError::invalid(
                    "parameterized metric needs one named parameter",
                ));
            }
            match name.as_str() {
                "minkowski" => DistanceMetric::Minkowski {
                    power: read(required(parameters, "power")?)?,
                },
                "standardized_euclidean" => DistanceMetric::StandardizedEuclidean {
                    variance: vector(required(parameters, "variance")?)?,
                },
                "mahalanobis" => DistanceMetric::Mahalanobis {
                    inverse_covariance: matrix(required(parameters, "inverse_covariance")?)?,
                },
                _ => return Err(BridgeError::invalid("unsupported parameterized metric")),
            }
        };
        return Ok(CompensationDistancePolicy::Supplied(metric));
    }
    let pooled = required(value, "pooled")?;
    let mut metric = StatisticalDistance::StandardizedEuclidean;
    for (key, value) in pooled.as_record()? {
        match key.as_str() {
            "metric" => {
                metric = match value.as_text()? {
                    "standardized_euclidean" => StatisticalDistance::StandardizedEuclidean,
                    "mahalanobis" => StatisticalDistance::Mahalanobis,
                    _ => return Err(BridgeError::invalid("invalid pooled distance metric")),
                }
            }
            name => {
                return Err(BridgeError::invalid(format!(
                    "unknown pooled distance option: {name}"
                )));
            }
        }
    }
    Ok(CompensationDistancePolicy::Pooled { metric })
}

/// Copy response-conversion options. Native prepared conversion owns all mathematics and fixed scales.
fn conversion(value: Option<&Value>) -> BridgeResult<DeficitConversionPolicy> {
    let mut policy = DeficitConversionPolicy::default();
    if let Some(value) = value {
        for (name, value) in value.as_record()? {
            if name == "normalize_with_measure" {
                policy.normalize_with_measure = read(value)?;
                continue;
            }
            let values = scalar_vector(value)?;
            match name.as_str() {
                "lower_limit" => policy.lower_limit = values,
                "upper_limit" => policy.upper_limit = values,
                "normalization_factor" => policy.normalization_factor = values,
                "weight" => policy.weight = values,
                "weight_lower_limit" => policy.weight_lower_limit = values,
                "weight_upper_limit" => policy.weight_upper_limit = values,
                name => {
                    return Err(BridgeError::invalid(format!(
                        "unknown deficit conversion option: {name}"
                    )));
                }
            }
        }
    }
    Ok(policy)
}

/// Owned leaf callback. Native LeafEvaluator alone admits and charges actual model rows.
pub(super) struct HostLeaf {
    callback: CallbackRef,
    slot: LatchSlot,
}
impl DesignEvaluator for HostLeaf {
    /// Evaluate copied sample-major rows and copy the canonical checked native deficit state.
    fn evaluate(
        &mut self,
        samples: ArrayView2<'_, f64>,
    ) -> designopt_core::Result<DesignEvaluation> {
        self.slot
            .invoke(
                &self.callback,
                vec![to_value(&samples.to_owned()).map_err(native_callback)?],
            )
            .and_then(|value| evaluation(&value))
            .map_err(native_callback)
    }
}
/// Native Boolean multi-fidelity decision with owner-thread host state.
struct HostDecision {
    callback: CallbackRef,
    slot: LatchSlot,
}
impl FidelityDecision for HostDecision {
    /// Copy designs and independent deficit state. Require one strict Boolean per native input row.
    fn select(
        &mut self,
        samples: ArrayView2<'_, f64>,
        low: &DesignEvaluation,
    ) -> designopt_core::Result<Array1<bool>> {
        self.slot
            .invoke(
                &self.callback,
                vec![
                    to_value(&samples.to_owned()).map_err(native_callback)?,
                    evaluation_value(low),
                ],
            )
            .and_then(|value| read(&value))
            .map_err(native_callback)
    }
}
/// Host score adapter. Native code retains authoritative satisfaction labels independently.
pub(super) struct HostScore {
    callback: CallbackRef,
    slot: LatchSlot,
}
impl DeficitScore for HostScore {
    /// Copy selected deficits and expanded positive weights. Return one real score per row.
    fn score(
        &mut self,
        deficits: ArrayView2<'_, f64>,
        weights: ArrayView1<'_, f64>,
    ) -> designopt_core::Result<Array1<f64>> {
        self.slot
            .invoke(
                &self.callback,
                vec![
                    to_value(&deficits.to_owned()).map_err(native_callback)?,
                    to_value(&weights.to_owned()).map_err(native_callback)?,
                ],
            )
            .and_then(|value| vector(&value))
            .map_err(native_callback)
    }
}
/// Host A-coordinate distance adapter. Native code validates the returned real distance.
struct HostDistance {
    callback: CallbackRef,
    slot: LatchSlot,
}
impl CompensationDistance for HostDistance {
    /// Pass two copied A vectors and return one strict real scalar.
    fn distance(
        &mut self,
        first: ArrayView1<'_, f64>,
        second: ArrayView1<'_, f64>,
    ) -> designopt_core::Result<f64> {
        self.slot
            .invoke(
                &self.callback,
                vec![
                    to_value(&first.to_owned()).map_err(native_callback)?,
                    to_value(&second.to_owned()).map_err(native_callback)?,
                ],
            )
            .and_then(|value| value.as_real())
            .map_err(native_callback)
    }
}
/// Independent optional ranking and distance callbacks for a native compensation evaluator.
#[derive(Default)]
pub(super) struct CallbackSet {
    performance_good: Option<HostScore>,
    performance_bad: Option<HostScore>,
    physical_good: Option<HostScore>,
    physical_bad: Option<HostScore>,
    distance: Option<HostDistance>,
}
impl CallbackSet {
    /// Parse independent scorer keys and preserve None for omitted hooks.
    pub(super) fn parse(value: Option<&Value>, slot: &LatchSlot) -> BridgeResult<Self> {
        let mut output = Self::default();
        if let Some(value) = value {
            for (key, value) in value.as_record()? {
                let callback = if matches!(value, Value::None) {
                    None
                } else {
                    Some(HostScore {
                        callback: value.as_callback()?.clone(),
                        slot: slot.clone(),
                    })
                };
                match key.as_str() {
                    "performance_good" => output.performance_good = callback,
                    "performance_bad" => output.performance_bad = callback,
                    "physical_good" => output.physical_good = callback,
                    "physical_bad" => output.physical_bad = callback,
                    name => {
                        return Err(BridgeError::invalid(format!(
                            "unknown scorer callback: {name}"
                        )));
                    }
                }
            }
        }
        Ok(output)
    }
    /// Borrow native score trait objects without callback thread-safety bounds.
    pub(super) fn scorers(&mut self) -> designopt_sso::LabelScorers<'_> {
        designopt_sso::LabelScorers {
            performance_good: self
                .performance_good
                .as_mut()
                .map(|v| v as &mut dyn DeficitScore),
            performance_bad: self
                .performance_bad
                .as_mut()
                .map(|v| v as &mut dyn DeficitScore),
            physical_good: self
                .physical_good
                .as_mut()
                .map(|v| v as &mut dyn DeficitScore),
            physical_bad: self
                .physical_bad
                .as_mut()
                .map(|v| v as &mut dyn DeficitScore),
        }
    }
    /// Borrow compensation hooks for exactly one native evaluation.
    fn native(&mut self) -> CompensationCallbacks<'_> {
        CompensationCallbacks {
            scorers: designopt_sso::LabelScorers {
                performance_good: self
                    .performance_good
                    .as_mut()
                    .map(|v| v as &mut dyn DeficitScore),
                performance_bad: self
                    .performance_bad
                    .as_mut()
                    .map(|v| v as &mut dyn DeficitScore),
                physical_good: self
                    .physical_good
                    .as_mut()
                    .map(|v| v as &mut dyn DeficitScore),
                physical_bad: self
                    .physical_bad
                    .as_mut()
                    .map(|v| v as &mut dyn DeficitScore),
            },
            distance: self
                .distance
                .as_mut()
                .map(|v| v as &mut dyn CompensationDistance),
        }
    }
}
/// Canonical bridge-owned evaluator state. Mathematical state stays in concrete native adapters.
struct NativeEvaluator {
    node: Node,
    slot: LatchSlot,
}
enum Node {
    Leaf(LeafEvaluator<HostLeaf>),
    // Keep the large native prediction state owned without enlarging every evaluator node.
    Prediction(Box<LeafEvaluator<FastForwardEvaluator<'static>>>),
    Multi {
        evaluator: Box<MultiFidelityEvaluator<SharedEvaluator, SharedEvaluator, HostDecision>>,
        low: SharedEvaluator,
        high: SharedEvaluator,
    },
    Compensation {
        evaluator: Box<CompensationEvaluator<SharedEvaluator>>,
        base: SharedEvaluator,
        callbacks: CallbackSet,
    },
    Coordinate {
        evaluator: Box<CompensationEvaluator<SharedEvaluator, CoordinateCompensationOptimizer>>,
        base: SharedEvaluator,
        callbacks: CallbackSet,
    },
}
/// Checked shared child handle. The object borrow stays active throughout native callbacks.
#[derive(Clone)]
pub(super) struct SharedEvaluator(ObjectRef);
impl SharedEvaluator {
    /// Attach every child callback to one outer failure latch before native work begins.
    fn activate(&self, context: &CallContext) -> BridgeResult<Activation> {
        self.0.with::<NativeEvaluator, _>(|state| {
            let mut activation = Activation(vec![state.slot.scoped(&context.failure_latch)]);
            match &state.node {
                Node::Multi { low, high, .. } => {
                    activation.append(low.activate(context)?);
                    activation.append(high.activate(context)?);
                }
                Node::Compensation { base, .. } | Node::Coordinate { base, .. } => {
                    activation.append(base.activate(context)?);
                }
                _ => {}
            }
            Ok(activation)
        })
    }
}
impl WorkEvaluator for SharedEvaluator {
    /// Forward the same work context. Only native leaf adapters charge actual rows.
    fn evaluate_with_context(
        &mut self,
        samples: ArrayView2<'_, f64>,
        context: &mut ModelWorkContext,
        channel: WorkChannel,
    ) -> EvaluationResult<DesignEvaluation> {
        self.0
            .with_mut::<NativeEvaluator, _>(|state| {
                Ok(state.node.evaluate_with_context(samples, context, channel))
            })
            .map_err(native_callback)?
    }
}
impl WorkEvaluator for Node {
    /// Execute the concrete native evaluator with unchanged work admission and optional callbacks.
    fn evaluate_with_context(
        &mut self,
        samples: ArrayView2<'_, f64>,
        context: &mut ModelWorkContext,
        channel: WorkChannel,
    ) -> EvaluationResult<DesignEvaluation> {
        match self {
            Self::Leaf(value) => value.evaluate_with_context(samples, context, channel),
            Self::Prediction(value) => value.evaluate_with_context(samples, context, channel),
            Self::Multi { evaluator, .. } => {
                evaluator.evaluate_with_context(samples, context, channel)
            }
            Self::Compensation {
                evaluator,
                callbacks,
                ..
            } => evaluator.evaluate_with_callbacks(samples, context, &mut callbacks.native()),
            Self::Coordinate {
                evaluator,
                callbacks,
                ..
            } => evaluator.evaluate_with_callbacks(samples, context, &mut callbacks.native()),
        }
    }
}
/// Ordinary callback or shared native evaluator for optimization and batch callers.
pub(super) enum Evaluator {
    Leaf(LeafEvaluator<HostLeaf>),
    Native {
        evaluator: SharedEvaluator,
        _activation: Activation,
    },
}
impl Evaluator {
    /// Validate the native class or callback and activate this operation's failure latch.
    pub(super) fn new(value: &Value, context: &CallContext) -> BridgeResult<Self> {
        if let Value::Object(object) = value {
            let handle = SharedEvaluator(object.clone());
            let activation = handle.activate(context)?;
            Ok(Self::Native {
                evaluator: handle,
                _activation: activation,
            })
        } else {
            let slot = LatchSlot::default();
            slot.activate(context);
            Ok(Self::Leaf(LeafEvaluator::new(HostLeaf {
                callback: value.as_callback()?.clone(),
                slot,
            })))
        }
    }
    /// Report contextual ownership so box optimization preserves its documented model-work behavior.
    pub(super) fn contextual(&self) -> bool {
        matches!(self, Self::Native { .. })
    }
}
impl WorkEvaluator for Evaluator {
    /// Forward native work admission. Composite dispatch adds no logical row charge.
    fn evaluate_with_context(
        &mut self,
        samples: ArrayView2<'_, f64>,
        context: &mut ModelWorkContext,
        channel: WorkChannel,
    ) -> EvaluationResult<DesignEvaluation> {
        match self {
            Self::Leaf(value) => value.evaluate_with_context(samples, context, channel),
            Self::Native { evaluator, .. } => {
                evaluator.evaluate_with_context(samples, context, channel)
            }
        }
    }
}
impl DesignEvaluator for Evaluator {
    /// Evaluate plain callback rows directly; native composites keep their own nested work policies.
    fn evaluate(
        &mut self,
        samples: ArrayView2<'_, f64>,
    ) -> designopt_core::Result<DesignEvaluation> {
        match self {
            Self::Leaf(value) => value.inner_mut().evaluate(samples),
            Self::Native { evaluator, .. } => evaluator
                .evaluate_with_context(samples, &mut ModelWorkContext::default(), WorkChannel::Base)
                .map_err(EvaluationFailure::into_core_error),
        }
    }
}
/// Own one concrete native evaluator and its shared observational latch.
fn evaluator_value(node: Node, slot: LatchSlot) -> Value {
    Value::Object(ObjectCell::new(
        "NativeEvaluator",
        NativeEvaluator { node, slot },
    ))
}
/// Read and activate an exact native evaluator handle for a composite constructor.
fn shared(value: &Value, context: &CallContext) -> BridgeResult<SharedEvaluator> {
    let handle = SharedEvaluator(value.as_object()?.clone());
    context.failure_latch.check()?;
    handle.0.with::<NativeEvaluator, _>(|_| Ok(()))?;
    Ok(handle)
}
/// Construct an actual-model native leaf around an owner-thread callback.
fn leaf(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let slot = LatchSlot::default();
    slot.activate(context);
    Ok(evaluator_value(
        Node::Leaf(LeafEvaluator::new(HostLeaf {
            callback: args.callback("callback")?.clone(),
            slot: slot.clone(),
        })),
        slot,
    ))
}
/// Read native prediction trust without replacing an empty range by a fabricated finite box.
fn prediction_range(value: Option<&Value>) -> BridgeResult<PredictionRange> {
    match value {
        None => Ok(PredictionRange::Unrestricted),
        Some(Value::Text(name)) if name == "unrestricted" => Ok(PredictionRange::Unrestricted),
        Some(Value::Text(name)) if name == "reject_all" => Ok(PredictionRange::RejectAll),
        Some(Value::Object(object)) if object.class() == "DesignBox" => {
            Ok(PredictionRange::TrainingBox(design_box(value.unwrap())?))
        }
        Some(Value::Object(_)) => cloned(value.unwrap()),
        _ => Err(BridgeError::invalid(
            "prediction range needs PredictionRange, DesignBox, unrestricted, or reject_all",
        )),
    }
}
/// Construct one native prediction group. The predictor is a callback or the surrogate owner's cloned native model.
fn prediction_group(
    args: &Args,
    group: &str,
    context: &CallContext,
    slot: &LatchSlot,
) -> BridgeResult<PredictionGroup<'static>> {
    let defaults = args.optional(&format!("{group}_default"));
    let policy = args.optional(&format!("{group}_conversion"));
    let range = args.optional(&format!("{group}_range"));
    let Some(predictor) = args.optional(group) else {
        if policy.is_some() || range.is_some() {
            return Err(BridgeError::invalid(
                "prediction conversion/range requires a predictor",
            ));
        }
        return Ok(PredictionGroup::default_deficit(
            defaults
                .map(vector)
                .transpose()?
                .unwrap_or_else(|| Array1::zeros(0)),
        )?);
    };
    if defaults.is_some() {
        return Err(BridgeError::invalid(
            "choose a predictor or default deficits for each group",
        ));
    }
    let conversion = conversion(policy)?;
    let trust = prediction_range(range)?;
    if let Value::Object(object) = predictor {
        let model = {
            let model = crate::ops::surrogate::model_template(object, context)?;
            let _call = model.scoped_latch(&context.failure_latch);
            model.independent_snapshot()?
        };
        let slot = slot.clone();
        use designopt_surrogate::PredictionModel;
        return Ok(PredictionGroup::new(
            move |samples| {
                let _call = model.scoped_latch(&slot.latch());
                model.predict(samples).map(|prediction| prediction.mean)
            },
            conversion,
            trust,
        )?);
    }
    let callback = predictor.as_callback()?.clone();
    let slot = slot.clone();
    Ok(PredictionGroup::new(
        move |samples: ArrayView2<'_, f64>| {
            slot.invoke(
                &callback,
                vec![to_value(&samples.to_owned()).map_err(native_callback)?],
            )
            .and_then(|value| matrix(&value))
            .map_err(native_callback)
        },
        conversion,
        trust,
    )?)
}
/// Construct native response prediction with fixed conversion scales, explicit trust, and optional diagnostics.
fn prediction(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let slot = LatchSlot::default();
    slot.activate(context);
    let mut evaluator = FastForwardEvaluator::new(
        prediction_group(args, "performance", context, &slot)?,
        prediction_group(args, "physical", context, &slot)?,
    );
    evaluator.set_diagnostics(default(args, "retain_diagnostics", false)?);
    Ok(evaluator_value(
        Node::Prediction(Box::new(LeafEvaluator::new(evaluator))),
        slot,
    ))
}
/// Combine native children using a Boolean selection callback and explicit physical-fidelity policy.
fn multi_fidelity(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let low = shared(args.required("low")?, context)?;
    let high = shared(args.required("high")?, context)?;
    let slot = LatchSlot::default();
    slot.activate(context);
    let mut evaluator = MultiFidelityEvaluator::new(
        low.clone(),
        high.clone(),
        HostDecision {
            callback: args.callback("decision")?.clone(),
            slot: slot.clone(),
        },
    );
    evaluator.set_physical_policy(
        match args
            .optional("physical_policy")
            .map(Value::as_text)
            .transpose()?
            .unwrap_or("verify_all")
        {
            "verify_all" => PhysicalFidelityPolicy::VerifyAll,
            "trust_low_fidelity" => PhysicalFidelityPolicy::TrustLowFidelity,
            _ => {
                return Err(BridgeError::invalid(
                    "physical_policy must be verify_all or trust_low_fidelity",
                ));
            }
        },
    );
    evaluator.set_model_work(work_policy(args.optional("model_work"))?);
    evaluator.set_retain_evaluations(default(args, "retain_evaluations", false)?);
    Ok(evaluator_value(
        Node::Multi {
            evaluator: Box::new(evaluator),
            low,
            high,
        },
        slot,
    ))
}
/// Search bounded B coordinates for each fixed A row using the selected native optimizer and callbacks.
fn compensation(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let base = shared(args.required("base")?, context)?;
    let space = CompensationSpace::new(
        read(args.required("a_mask")?)?,
        vector(args.required("lower")?)?,
        vector(args.required("upper")?)?,
    )?;
    let options = compensation_options(args.optional("options"))?;
    let slot = LatchSlot::default();
    slot.activate(context);
    let mut callbacks = CallbackSet::parse(args.optional("scorers"), &slot)?;
    callbacks.distance = args
        .optional("distance")
        .map(|value| {
            Ok::<_, BridgeError>(HostDistance {
                callback: value.as_callback()?.clone(),
                slot: slot.clone(),
            })
        })
        .transpose()?;
    let precomputed = args
        .optional("precomputed_designs")
        .map(matrix)
        .transpose()?;
    let node = match args
        .optional("optimizer")
        .map(Value::as_text)
        .transpose()?
        .unwrap_or("sequential")
    {
        "sequential" => {
            let mut evaluator = CompensationEvaluator::new(base.clone(), space, options)?;
            if let Some(samples) = precomputed {
                evaluator.set_precomputed_designs(samples.view())?;
            }
            Node::Compensation {
                evaluator: Box::new(evaluator),
                base,
                callbacks,
            }
        }
        "coordinate" => {
            let mut evaluator = CompensationEvaluator::with_optimizer(
                base.clone(),
                space,
                options,
                CoordinateCompensationOptimizer,
            )?;
            if let Some(samples) = precomputed {
                evaluator.set_precomputed_designs(samples.view())?;
            }
            Node::Coordinate {
                evaluator: Box::new(evaluator),
                base,
                callbacks,
            }
        }
        _ => {
            return Err(BridgeError::invalid(
                "optimizer must be sequential or coordinate",
            ));
        }
    };
    Ok(evaluator_value(node, slot))
}
/// Copy partial actual-model evidence and use canonical evaluation objects for the rows that exist.
pub(super) fn partial_value(frames: &[PartialEvaluation]) -> BridgeResult<Value> {
    Ok(Value::List(
        frames
            .iter()
            .map(|frame| {
                let mut item = to_value(frame)?;
                set(&mut item, "evaluation", evaluation_value(&frame.evaluation))?;
                Ok(item)
            })
            .collect::<BridgeResult<_>>()?,
    ))
}
/// Copy compensation diagnostics while retaining optional selected evaluations as canonical native state.
fn compensation_diagnostics(value: &CompensationDiagnostics) -> BridgeResult<Value> {
    let mut record = to_value(value)?;
    let rows = value
        .samples
        .iter()
        .map(|row| {
            let mut item = to_value(row)?;
            set(
                &mut item,
                "selected_evaluation",
                row.selected_evaluation
                    .as_ref()
                    .map(evaluation_value)
                    .unwrap_or(Value::None),
            )?;
            Ok(item)
        })
        .collect::<BridgeResult<Vec<_>>>()?;
    set(&mut record, "samples", Value::List(rows))?;
    Ok(record)
}
/// Return latest native diagnostics. None remains unavailable before a first attempt and for plain leaves.
fn diagnostics_value(node: &Node) -> BridgeResult<Value> {
    match node {
        Node::Leaf(_) => Ok(Value::None),
        Node::Prediction(value) => value
            .inner()
            .diagnostics()
            .map(to_value)
            .transpose()
            .map(|value| value.unwrap_or(Value::None)),
        Node::Multi { evaluator, .. } => evaluator
            .diagnostics()
            .map(|value| {
                let mut item = to_value(value)?;
                set(
                    &mut item,
                    "low_evaluation",
                    value
                        .low_evaluation
                        .as_ref()
                        .map(evaluation_value)
                        .unwrap_or(Value::None),
                )?;
                set(
                    &mut item,
                    "high_evaluation",
                    value
                        .high_evaluation
                        .as_ref()
                        .map(evaluation_value)
                        .unwrap_or(Value::None),
                )?;
                Ok(item)
            })
            .transpose()
            .map(|value| value.unwrap_or(Value::None)),
        Node::Compensation { evaluator, .. } => evaluator
            .diagnostics()
            .map(compensation_diagnostics)
            .transpose()
            .map(|value| value.unwrap_or(Value::None)),
        Node::Coordinate { evaluator, .. } => evaluator
            .diagnostics()
            .map(compensation_diagnostics)
            .transpose()
            .map(|value| value.unwrap_or(Value::None)),
    }
}
/// Evaluate with a fresh outer actual-model-row limit and return ordinary work-limit evidence.
fn evaluate(object: &ObjectRef, args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let shared = SharedEvaluator(object.clone());
    let _activation = shared.activate(context)?;
    let samples = matrix(args.required("samples")?)?;
    object.with_mut::<NativeEvaluator, _>(|state| {
        let operation = evaluate_with_work(
            &mut state.node,
            samples.view(),
            work_policy(args.optional("model_work"))?,
        );
        let mut record = Value::Record(vec![
            ("model_work".into(), to_value(&operation.model_work)?),
            ("diagnostics".into(), diagnostics_value(&state.node)?),
        ]);
        match operation.result {
            Ok(evaluation) => {
                set(&mut record, "evaluation", evaluation_value(&evaluation))?;
                set(&mut record, "termination", Value::Text("complete".into()))?;
                set(&mut record, "work_limit", Value::None)?;
                set(&mut record, "partial_evaluation", Value::List(Vec::new()))?;
            }
            Err(failure) => {
                if let Some(limit) = failure.work_limit() {
                    set(&mut record, "evaluation", Value::None)?;
                    set(&mut record, "termination", Value::Text("work_limit".into()))?;
                    set(&mut record, "work_limit", to_value(limit)?)?;
                    set(
                        &mut record,
                        "partial_evaluation",
                        partial_value(&failure.partial_evidence)?,
                    )?;
                } else {
                    return Err(failure.into_core_error().into());
                }
            }
        }
        Ok(record)
    })
}
/// Return only checked deficits. Use evaluate to retain structured work-limit and partial evidence.
fn call_evaluator(
    object: &ObjectRef,
    args: &Args,
    context: &mut CallContext,
) -> BridgeResult<Value> {
    let mut evaluator = SharedEvaluator(object.clone());
    let _activation = evaluator.activate(context)?;
    let samples = matrix(args.required("samples")?)?;
    let operation = evaluate_with_work(&mut evaluator, samples.view(), ModelWorkPolicy::default());
    match operation.result {
        Ok(value) => Ok(evaluation_value(&value)),
        Err(failure) => Err(super::error_details::evaluation_failure(
            failure,
            &operation.model_work,
        )?),
    }
}
/// Copy latest adapter diagnostics under the same checked owner-thread borrow.
fn diagnostics(object: &ObjectRef, _context: &mut CallContext) -> BridgeResult<Value> {
    object.with::<NativeEvaluator, _>(|state| diagnostics_value(&state.node))
}
/// Construct inclusive explicit trust endpoints, including infinite or reversed empty intervals.
fn range_bounds(args: &Args, _context: &mut CallContext) -> BridgeResult<Value> {
    Ok(Value::Object(ObjectCell::new(
        "PredictionRange",
        PredictionRange::from_bounds(
            vector(args.required("lower")?)?,
            vector(args.required("upper")?)?,
        )?,
    )))
}
/// Derive native trust and retained training schema from response evidence.
fn range_training(args: &Args, _context: &mut CallContext) -> BridgeResult<Value> {
    let samples = matrix(args.required("samples")?)?;
    let measures = matrix(args.required("measures")?)?;
    let policy = match args
        .optional("empty_policy")
        .map(Value::as_text)
        .transpose()?
        .unwrap_or("error")
    {
        "error" => EmptyPredictionRangePolicy::Error,
        "reject_all" => EmptyPredictionRangePolicy::RejectAll,
        _ => {
            return Err(BridgeError::invalid(
                "empty_policy must be error or reject_all",
            ));
        }
    };
    Ok(Value::Object(ObjectCell::new(
        "PredictionRange",
        PredictionRange::from_training(
            samples.view(),
            measures.view(),
            &conversion(args.optional("conversion"))?,
            policy,
        )?,
    )))
}
/// Return native trust-policy metadata without losing explicit infinite or empty endpoint evidence.
fn range_property(object: &ObjectRef, name: &str) -> BridgeResult<Value> {
    object.with::<PredictionRange, _>(|range| {
        let endpoints = match range {
            PredictionRange::TrainingBox(bounds) => Some((bounds.lower(), bounds.upper())),
            PredictionRange::TrustedBox { lower, upper } => Some((lower, upper)),
            PredictionRange::TrainingData { bounds, .. } => bounds
                .as_ref()
                .map(|bounds| (bounds.lower(), bounds.upper())),
            _ => None,
        };
        match name {
            "kind" => Ok(Value::Text(
                match range {
                    PredictionRange::Unrestricted => "unrestricted",
                    PredictionRange::TrainingBox(_) => "training_box",
                    PredictionRange::TrustedBox { .. } => "trusted_box",
                    PredictionRange::TrainingData { .. } => "training_data",
                    PredictionRange::RejectAll => "reject_all",
                }
                .into(),
            )),
            "bounds" => Ok(endpoints
                .and_then(|(lower, upper)| {
                    designopt_core::DesignBox::new(lower.clone(), upper.clone()).ok()
                })
                .as_ref()
                .map(box_value)
                .unwrap_or(Value::None)),
            "lower" => endpoints
                .map(|(lower, _)| to_value(lower))
                .transpose()
                .map(|v| v.unwrap_or(Value::None)),
            "upper" => endpoints
                .map(|(_, upper)| to_value(upper))
                .transpose()
                .map(|v| v.unwrap_or(Value::None)),
            "design_dimension" => to_value(&match range {
                PredictionRange::TrainingData {
                    design_dimension, ..
                } => Some(*design_dimension),
                _ => endpoints.map(|(lower, _)| lower.len()),
            }),
            "response_width" => to_value(&range.response_width()),
            _ => Err(BridgeError::invalid("unknown prediction range property")),
        }
    })
}
macro_rules! range_getter {
    ($function:ident,$name:literal) => {
        /// Return retained native prediction-range metadata or None when unavailable.
        fn $function(object: &ObjectRef, _context: &mut CallContext) -> BridgeResult<Value> {
            range_property(object, $name)
        }
    };
}
range_getter!(range_kind, "kind");
range_getter!(range_box, "bounds");
range_getter!(range_lower, "lower");
range_getter!(range_upper, "upper");
range_getter!(range_dimension, "design_dimension");
range_getter!(range_width, "response_width");
/// Return native compensation defaults with independent diagnostic retention choices.
fn compensation_defaults(_args: &Args, _context: &mut CallContext) -> BridgeResult<Value> {
    to_value(&CompensationOptions::default())
}
/// Select detailed-model rows with native inclusive uncertainty bands and explicit calibration evidence.
fn threshold_decision(args: &Args, _context: &mut CallContext) -> BridgeResult<Value> {
    let samples = matrix(args.required("samples")?)?;
    let low = evaluation(args.required("low_evaluation")?)?;
    let mut decision = ScoreThresholdDecision {
        performance: threshold_options(args.optional("performance"))?,
        physical: threshold_options(args.optional("physical"))?,
    };
    to_value(&decision.select(samples.view(), &low)?)
}

/// Register concrete native evaluator factories and structured work-accounting operations.
pub(super) fn register(registry: &mut Registry) {
    use ParamKind::*;
    for operation in const {
        [
            Operation {
                name: "NativeEvaluator.leaf",
                family: "sso_regions",
                doc: "Mark a callback as an actual-model leaf. Callback receives a sample matrix and returns DesignEvaluation.",
                params: &[p("callback", Callback)],
                run: leaf,
            },
            Operation {
                name: "NativeEvaluator.prediction",
                family: "sso_regions",
                doc: "Predict response groups through native fixed deficit conversion and explicit trust. Omitted groups repeat defaults. Predictors can be callbacks or native model templates.",
                params: &[
                    o("performance", Any, "None"),
                    o("physical", Any, "None"),
                    k("performance_default", Optional(&RealArray), "None"),
                    k("physical_default", Optional(&RealArray), "None"),
                    k("performance_conversion", Optional(&Record), "None"),
                    k("physical_conversion", Optional(&Record), "None"),
                    k("performance_range", Any, "None"),
                    k("physical_range", Any, "None"),
                    k("retain_diagnostics", Bool, "false"),
                ],
                run: prediction,
            },
            Operation {
                name: "NativeEvaluator.multi_fidelity",
                family: "sso_regions",
                doc: "Combine native children with Boolean selection. verify_all preserves high-fidelity physical evidence. trust_low_fidelity can change labels.",
                params: &[
                    p("low", Object),
                    p("high", Object),
                    p("decision", Callback),
                    k("physical_policy", Text, "verify_all"),
                    k("model_work", Optional(&Record), "None"),
                    k("retain_evaluations", Bool, "false"),
                ],
                run: multi_fidelity,
            },
            Operation {
                name: "NativeEvaluator.compensation",
                family: "sso_regions",
                doc: "Optimize native B coordinates for fixed A rows. Native sequential and coordinate solvers preserve separate result evidence and work limits.",
                params: &[
                    p("base", Object),
                    p("a_mask", BoolArray),
                    p("lower", RealArray),
                    p("upper", RealArray),
                    k("options", Optional(&Record), "None"),
                    k("optimizer", Text, "sequential"),
                    k("precomputed_designs", Optional(&RealArray), "None"),
                    k("distance", Optional(&Callback), "None"),
                    k("scorers", Optional(&Record), "None"),
                ],
                run: compensation,
            },
            Operation {
                name: "PredictionRange.from_bounds",
                family: "sso_regions",
                doc: "Construct inclusive trust from matching endpoints. Infinity and reversed empty bounds remain explicit.",
                params: &[p("lower", RealArray), p("upper", RealArray)],
                run: range_bounds,
            },
            Operation {
                name: "prediction_range_from_training",
                family: "sso_regions",
                doc: "Derive native prediction trust and response schema from satisfying training data. reject_all preserves None bounds and training widths.",
                params: &[
                    p("samples", RealArray),
                    p("measures", RealArray),
                    k("conversion", Optional(&Record), "None"),
                    k("empty_policy", Text, "error"),
                ],
                run: range_training,
            },
            Operation {
                name: "compensation_defaults",
                family: "sso_regions",
                doc: "Return native compensation defaults without changing search or retention policies.",
                params: &[],
                run: compensation_defaults,
            },
            Operation {
                name: "score_threshold_decision",
                family: "sso_regions",
                doc: "Select native detailed-model rows with inclusive bands and explicit calibration evidence.",
                params: &[
                    p("samples", RealArray),
                    p("low_evaluation", Object),
                    k("performance", Optional(&Record), "None"),
                    k("physical", Optional(&Record), "None"),
                ],
                run: threshold_decision,
            },
        ]
    } {
        registry
            .register_operation(operation)
            .expect("unique model-work operation");
    }
    registry.register_class(const { Class{name:"NativeEvaluator",doc:"Stateful native evaluator. Factories: NativeEvaluator.leaf, prediction, multi_fidelity, compensation. All callbacks remain on the owner thread. evaluate retains actual work and partial evidence.",constructor: Option::None,methods:&[
        Method{name:"evaluate",doc:"Return evaluation or None, actual model_work, termination, work_limit, partial_evaluation, and diagnostics.",params:&[p("samples",RealArray),k("model_work",Optional(&Record),"None")],run:evaluate},
        Method{name:"__call__",doc:"Return checked deficits. Use evaluate for structured work-limit evidence.",params:&[p("samples",RealArray)],run:call_evaluator},
    ],getters:&[Getter{name:"diagnostics",doc:"Latest native adapter evidence or None.",get:diagnostics}]} }).expect("unique NativeEvaluator class");
    registry.register_class(const { Class{name:"PredictionRange",doc:"Native prediction trust and retained training schema. Factory: PredictionRange.from_bounds or prediction_range_from_training.",constructor: Option::None,methods:&[],getters:&[
        Getter{name:"kind",doc:"Native trust-policy name.",get:range_kind},Getter{name:"bounds",doc:"Representable finite ordered bounds or None.",get:range_box},Getter{name:"lower",doc:"Retained lower endpoints or None.",get:range_lower},Getter{name:"upper",doc:"Retained upper endpoints or None.",get:range_upper},Getter{name:"design_dimension",doc:"Retained design width or None.",get:range_dimension},Getter{name:"response_width",doc:"Retained trained-response width or None.",get:range_width},
    ]} }).expect("unique PredictionRange class");
}
