//! Native evaluator factories, their option parsers, and prediction ranges.
//!
//! Evaluators report their row counts as diagnostics. Only logical design budgets stop a run.

use super::shared::*;
use crate::ops::evidence::{array_value, to_value};
use crate::*;
use designopt_core::{
    DeficitConversionPolicy, DeficitScore, DesignEvaluation, DesignEvaluator, DistanceMetric,
    StatisticalDistance,
};
use designopt_sso::evaluation::*;
use ndarray::{Array1, ArrayView1, ArrayView2, Axis};

/// Read path_policy inputs with strict typed values and unchanged native defaults.
fn path_policy(value: &Value) -> BridgeResult<CompensationPathPolicy> {
    if value.as_text().is_ok_and(|value| value == "input-order") {
        return Ok(CompensationPathPolicy::InputOrder);
    }
    let dictionary = value;
    if dictionary.as_record()?.len() != 1 {
        return Err(BridgeError::invalid("path needs exactly nearest-neighbor"));
    }
    let value = dictionary
        .field("nearest-neighbor")?
        .ok_or_else(|| BridgeError::invalid("path needs input-order or nearest-neighbor"))?;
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

/// Read compensation_retention inputs with strict typed values and unchanged native defaults.
fn compensation_retention(dictionary: Option<&Value>) -> BridgeResult<CompensationRetention> {
    let mut options = CompensationRetention::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary.as_record()? {
            match key.as_str() {
                "path" => options.path = read(value)?,
                "designs" => options.designs = read(value)?,
                "scores" => options.scores = read(value)?,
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

/// Canonical names of `selection_policy`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const SELECTION_POLICY_NAMES: &[&str] =
    &["performance-score", "physical-violation-then-performance"];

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
                "batch_start_evaluation" => options.batch_start_evaluation = read(value)?,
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
                "scoring" => options.scoring = compensation_scoring(Some(value))?,
                "selection_policy" => {
                    options.selection_policy =
                        match designopt_core::choice!(value.as_text()?, SELECTION_POLICY_NAMES) {
                            Some("performance-score") => {
                                CompensationSelectionPolicy::PerformanceScore
                            }
                            Some("physical-violation-then-performance") => {
                                CompensationSelectionPolicy::PhysicalViolationThenPerformance
                            }
                            _ => {
                                return Err(BridgeError::invalid(
                                    designopt_core::choice_names::unknown_choice(
                                        "selection_policy",
                                        value.as_text()?,
                                        SELECTION_POLICY_NAMES,
                                    ),
                                ));
                            }
                        }
                }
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

/// Canonical names of `calibration`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const CALIBRATION_NAMES: &[&str] = &[
    "unspecified",
    "observed-errors",
    "no-errors-conservative",
    "no-errors-empirical",
    "insufficient-evidence",
];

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
                    threshold.calibration =
                        match designopt_core::choice!(value.as_text()?, CALIBRATION_NAMES) {
                            Some("unspecified") => CalibrationEvidence::Unspecified,
                            Some("observed-errors") => CalibrationEvidence::ObservedErrors,
                            Some("no-errors-conservative") => {
                                CalibrationEvidence::NoErrorsConservative
                            }
                            Some("no-errors-empirical") => CalibrationEvidence::NoErrorsEmpirical,
                            Some("insufficient-evidence") => {
                                CalibrationEvidence::InsufficientEvidence
                            }
                            _ => {
                                return Err(BridgeError::invalid(
                                    designopt_core::choice_names::unknown_choice(
                                        "calibration",
                                        value.as_text()?,
                                        CALIBRATION_NAMES,
                                    ),
                                ));
                            }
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

/// Canonical names of `parameter-free metric`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const PARAMETER_FREE_METRIC_NAMES: &[&str] =
    &["euclidean", "sqeuclidean", "cityblock", "chebyshev"];

/// Canonical names of `parameterized metric`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const PARAMETERIZED_METRIC_NAMES: &[&str] = &["minkowski", "seuclidean", "mahalanobis"];

/// Canonical names of `pooled metric`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const POOLED_METRIC_NAMES: &[&str] = &["seuclidean", "mahalanobis"];

/// Parse supplied or pooled native distance choices. Statistical preparation stays in the native adapter.
fn distance_policy(value: &Value) -> BridgeResult<CompensationDistancePolicy> {
    if value.as_record()?.len() != 1 {
        return Err(BridgeError::invalid(
            "distance needs exactly supplied or pooled",
        ));
    }
    if let Some(value) = value.field("supplied")? {
        let metric = if let Value::Text(name) = value {
            match designopt_core::choice!(name.as_str(), PARAMETER_FREE_METRIC_NAMES) {
                Some("euclidean") => DistanceMetric::Euclidean,
                Some("sqeuclidean") => DistanceMetric::SquaredEuclidean,
                Some("cityblock") => DistanceMetric::Manhattan,
                Some("chebyshev") => DistanceMetric::Chebyshev,
                _ => {
                    return Err(BridgeError::invalid(
                        designopt_core::choice_names::unknown_choice(
                            "parameter-free metric",
                            name.as_str(),
                            PARAMETER_FREE_METRIC_NAMES,
                        ),
                    ));
                }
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
            match designopt_core::choice!(name.as_str(), PARAMETERIZED_METRIC_NAMES) {
                Some("minkowski") => DistanceMetric::Minkowski {
                    power: read(required(parameters, "power")?)?,
                },
                Some("seuclidean") => DistanceMetric::StandardizedEuclidean {
                    variance: vector(required(parameters, "variance")?)?,
                },
                Some("mahalanobis") => DistanceMetric::Mahalanobis {
                    inverse_covariance: matrix(required(parameters, "inverse_covariance")?)?,
                },
                _ => {
                    return Err(BridgeError::invalid(
                        designopt_core::choice_names::unknown_choice(
                            "parameterized metric",
                            name.as_str(),
                            PARAMETERIZED_METRIC_NAMES,
                        ),
                    ));
                }
            }
        };
        return Ok(CompensationDistancePolicy::Supplied(metric));
    }
    let pooled = required(value, "pooled")?;
    let mut metric = StatisticalDistance::StandardizedEuclidean;
    for (key, value) in pooled.as_record()? {
        match key.as_str() {
            "metric" => {
                metric = match designopt_core::choice!(value.as_text()?, POOLED_METRIC_NAMES) {
                    Some("seuclidean") => StatisticalDistance::StandardizedEuclidean,
                    Some("mahalanobis") => StatisticalDistance::Mahalanobis,
                    _ => {
                        return Err(BridgeError::invalid(
                            designopt_core::choice_names::unknown_choice(
                                "pooled metric",
                                value.as_text()?,
                                POOLED_METRIC_NAMES,
                            ),
                        ));
                    }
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

/// Owned leaf callback. Native code validates the returned rows.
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
            .invoke(&self.callback, vec![array_value(&samples)])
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
                vec![array_value(&samples), evaluation_value(low)],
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
                vec![array_value(&deficits), array_value(&weights)],
            )
            .and_then(|value| vector(&value))
            .map_err(native_callback)
    }
}
/// Host A-coordinate pair distance adapter. Native code validates the returned real distance.
/// The native default of `distance_batch` calls it once per candidate row.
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
                vec![array_value(&first), array_value(&second)],
            )
            .and_then(|value| value.as_real())
            .map_err(native_callback)
    }
}
/// Host A-coordinate batch distance adapter: one host call per native distance request.
/// The callback receives a copied query vector and a copied candidate matrix with one row per candidate.
/// It returns one real distance per candidate row. Native code validates the length and every value.
struct HostDistanceBatch {
    callback: CallbackRef,
    slot: LatchSlot,
}
impl CompensationDistance for HostDistanceBatch {
    /// Answer one pair as a single-row batch request and return its only distance.
    fn distance(
        &mut self,
        first: ArrayView1<'_, f64>,
        second: ArrayView1<'_, f64>,
    ) -> designopt_core::Result<f64> {
        let distances = self.distance_batch(first, second.insert_axis(Axis(0)))?;
        if distances.len() != 1 {
            return Err(designopt_core::DesignOptError::Numerical(
                "custom compensation distances must hold one value per candidate row".into(),
            ));
        }
        Ok(distances[0])
    }
    /// Pass the copied query vector and candidate matrix once and return the host's real vector.
    fn distance_batch(
        &mut self,
        query: ArrayView1<'_, f64>,
        candidates: ArrayView2<'_, f64>,
    ) -> designopt_core::Result<Array1<f64>> {
        self.slot
            .invoke(
                &self.callback,
                vec![array_value(&query), array_value(&candidates)],
            )
            .and_then(|value| vector(&value))
            .map_err(native_callback)
    }
}
/// Independent optional ranking and distance callbacks for a native compensation evaluator or a box run.
#[derive(Default)]
pub(super) struct CallbackSet {
    performance_good: Option<HostScore>,
    performance_bad: Option<HostScore>,
    physical_good: Option<HostScore>,
    physical_bad: Option<HostScore>,
    /// A pair or batch host distance. The two host forms have different callback signatures.
    distance: Option<Box<dyn CompensationDistance>>,
    /// Host metadata of one start of a batched base call: `[call metadata, row] -> metadata or None`.
    start_batch_row_metadata: Option<Box<StartBatchRowMetadata<'static>>>,
}
impl CallbackSet {
    /// Parse independent scorer keys and preserve None for omitted hooks.
    ///
    /// Inputs: the optional `scorers` record, the latch slot of the call, and `physical`, which admits the
    /// `physical_good` and `physical_bad` keys. Output: the parsed set, or an input error for an unknown key.
    /// Compensation scoring ranks physical rows, so it passes true. A box run keeps no physical score,
    /// so it passes false, and a physical key is then an unknown key.
    pub(super) fn parse(
        value: Option<&Value>,
        slot: &LatchSlot,
        physical: bool,
    ) -> BridgeResult<Self> {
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
                    "physical_good" if physical => output.physical_good = callback,
                    "physical_bad" if physical => output.physical_bad = callback,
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
    /// Borrow the performance score trait objects of a box run without callback thread-safety bounds.
    pub(super) fn performance_scorers(&mut self) -> designopt_sso::PerformanceScorers<'_> {
        designopt_sso::PerformanceScorers {
            performance_good: self
                .performance_good
                .as_mut()
                .map(|v| v as &mut dyn DeficitScore),
            performance_bad: self
                .performance_bad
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
                .map(|v| &mut **v as &mut dyn CompensationDistance),
            start_batch_row_metadata: self
                .start_batch_row_metadata
                .as_mut()
                .map(|v| &mut **v as &mut StartBatchRowMetadata<'_>),
        }
    }
}
/// Canonical bridge-owned evaluator state. Mathematical state stays in concrete native adapters.
struct NativeEvaluator {
    node: Node,
    slot: LatchSlot,
}
enum Node {
    Leaf(HostLeaf),
    // Keep the large native prediction state owned without enlarging every evaluator node.
    Prediction(Box<FastForwardEvaluator<'static>>),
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
                Node::Compensation { base, .. } => {
                    activation.append(base.activate(context)?);
                }
                _ => {}
            }
            Ok(activation)
        })
    }
}
impl DesignEvaluator for SharedEvaluator {
    /// Forward rows to the concrete native evaluator under the checked object borrow.
    fn evaluate(
        &mut self,
        samples: ArrayView2<'_, f64>,
    ) -> designopt_core::Result<DesignEvaluation> {
        self.0
            .with_mut::<NativeEvaluator, _>(|state| Ok(state.node.evaluate(samples)))
            .map_err(native_callback)?
    }
}
impl DesignEvaluator for Node {
    /// Execute the concrete native evaluator with its optional callbacks.
    fn evaluate(
        &mut self,
        samples: ArrayView2<'_, f64>,
    ) -> designopt_core::Result<DesignEvaluation> {
        match self {
            Self::Leaf(value) => value.evaluate(samples),
            Self::Prediction(value) => value.evaluate(samples),
            Self::Multi { evaluator, .. } => evaluator.evaluate(samples),
            Self::Compensation {
                evaluator,
                callbacks,
                ..
            } => evaluator.evaluate_with_callbacks(samples, &mut callbacks.native()),
        }
    }
}
/// Ordinary callback or shared native evaluator for optimization and batch callers.
///
/// An optional host snapshot callable supplies `DesignEvaluator::snapshot`: the run calls
/// `evaluator_snapshot(evaluator)` once, with the evaluator argument as the host passed it, and
/// keeps the returned plain value (or None) in `evaluator_snapshot` (see `ops::metadata`).
pub(super) struct Evaluator {
    source: EvaluatorSource,
    snapshot: Option<HostSnapshot>,
}
/// The evaluating part of an `Evaluator`.
enum EvaluatorSource {
    Leaf(HostLeaf),
    Native {
        evaluator: SharedEvaluator,
        _activation: Activation,
    },
}
/// A host snapshot callable and the evaluator value that it receives.
struct HostSnapshot {
    callback: CallbackRef,
    evaluator: Value,
    slot: LatchSlot,
}
impl Evaluator {
    /// Validate the native class or callback and activate this operation's failure latch.
    pub(super) fn new(value: &Value, context: &CallContext) -> BridgeResult<Self> {
        let source = if let Value::Object(object) = value {
            let handle = SharedEvaluator(object.clone());
            let activation = handle.activate(context)?;
            EvaluatorSource::Native {
                evaluator: handle,
                _activation: activation,
            }
        } else {
            let slot = LatchSlot::default();
            slot.activate(context);
            EvaluatorSource::Leaf(HostLeaf {
                callback: value.as_callback()?.clone(),
                slot,
            })
        };
        Ok(Self {
            source,
            snapshot: None,
        })
    }

    /// Attach an optional host `evaluator_snapshot` callable that receives `evaluator`.
    ///
    /// Inputs: the omitted or None snapshot argument (no snapshot), or a callback; the evaluator
    /// argument of the run; and the operation context. Output: this evaluator with the snapshot.
    pub(super) fn with_snapshot(
        mut self,
        snapshot: Option<&Value>,
        evaluator: &Value,
        context: &CallContext,
    ) -> BridgeResult<Self> {
        if let Some(callback) = snapshot {
            let slot = LatchSlot::default();
            slot.activate(context);
            self.snapshot = Some(HostSnapshot {
                callback: callback.as_callback()?.clone(),
                evaluator: evaluator.clone(),
                slot,
            });
        }
        Ok(self)
    }
}
impl DesignEvaluator for Evaluator {
    /// Evaluate plain callback rows or a shared native evaluator.
    fn evaluate(
        &mut self,
        samples: ArrayView2<'_, f64>,
    ) -> designopt_core::Result<DesignEvaluation> {
        match &mut self.source {
            EvaluatorSource::Leaf(value) => value.evaluate(samples),
            EvaluatorSource::Native { evaluator, .. } => evaluator.evaluate(samples),
        }
    }

    /// Call the host snapshot once with the evaluator, or return `None` without one.
    fn snapshot(&self) -> designopt_core::Result<Option<designopt_core::EvaluationMetadata>> {
        let Some(snapshot) = &self.snapshot else {
            return Ok(None);
        };
        snapshot
            .slot
            .invoke(&snapshot.callback, vec![snapshot.evaluator.clone()])
            .and_then(|value| crate::ops::metadata::from_host(&value))
            .map_err(native_callback)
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
/// Construct a native leaf around an owner-thread callback.
fn leaf(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let slot = LatchSlot::default();
    slot.activate(context);
    Ok(evaluator_value(
        Node::Leaf(HostLeaf {
            callback: args.callback("callback")?.clone(),
            slot: slot.clone(),
        }),
        slot,
    ))
}
/// Read native prediction trust without replacing an empty range by a fabricated finite box.
fn prediction_range(value: Option<&Value>) -> BridgeResult<PredictionRange> {
    match value {
        None => Ok(PredictionRange::Unrestricted),
        Some(Value::Text(name))
            if designopt_core::choice_names::choice_name_matches(name, "unrestricted") =>
        {
            Ok(PredictionRange::Unrestricted)
        }
        Some(Value::Text(name))
            if designopt_core::choice_names::choice_name_matches(name, "reject-all") =>
        {
            Ok(PredictionRange::RejectAll)
        }
        Some(Value::Object(object)) if object.class() == "DesignBox" => {
            Ok(PredictionRange::TrainingBox(design_box(value.unwrap())?))
        }
        Some(Value::Object(_)) => cloned(value.unwrap()),
        _ => Err(BridgeError::invalid(
            "prediction range needs PredictionRange, DesignBox, unrestricted, or reject-all",
        )),
    }
}
/// Construct one native prediction group. The predictor is a callback or the surrogate owner's cloned native model.
/// A native model predicts means only (`PredictionModel::predict_mean`). A Gaussian process then solves no
/// posterior variance, raises no variance error, and calls a custom covariance only for cross covariances.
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
        // The deficit conversion reads only the means, so the model skips its deviation work where it can.
        return Ok(PredictionGroup::new(
            move |samples| {
                let _call = model.scoped_latch(&slot.latch());
                model.predict_mean(samples)
            },
            conversion,
            trust,
        )?);
    }
    let callback = predictor.as_callback()?.clone();
    let slot = slot.clone();
    Ok(PredictionGroup::new(
        move |samples: ArrayView2<'_, f64>| {
            slot.invoke(&callback, vec![array_value(&samples)])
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
    Ok(evaluator_value(Node::Prediction(Box::new(evaluator)), slot))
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
            .unwrap_or("trust-low-fidelity")
        {
            "verify-all" => PhysicalFidelityPolicy::VerifyAll,
            "trust-low-fidelity" => PhysicalFidelityPolicy::TrustLowFidelity,
            _ => {
                return Err(BridgeError::invalid(
                    "physical_policy must be verify-all or trust-low-fidelity",
                ));
            }
        },
    );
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
/// Search bounded B-space coordinates for each fixed A-space row with the native sequential optimizer and callbacks.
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
    let mut callbacks = CallbackSet::parse(args.optional("scorers"), &slot, true)?;
    // The pair form receives two A vectors. The batch form receives one query and a candidate matrix.
    callbacks.distance = match (args.optional("distance"), args.optional("distance_batch")) {
        (Some(_), Some(_)) => {
            return Err(BridgeError::invalid(
                "supply distance or distance_batch, not both",
            ));
        }
        (Some(value), None) => Some(Box::new(HostDistance {
            callback: value.as_callback()?.clone(),
            slot: slot.clone(),
        }) as Box<dyn CompensationDistance>),
        (None, Some(value)) => Some(Box::new(HostDistanceBatch {
            callback: value.as_callback()?.clone(),
            slot: slot.clone(),
        }) as Box<dyn CompensationDistance>),
        (None, None) => None,
    };
    // Host metadata of one start of a batched base call: the call metadata and the zero-based row.
    if let Some(value) = args.optional("start_batch_row_metadata") {
        let callback = value.as_callback()?.clone();
        let slot = slot.clone();
        callbacks.start_batch_row_metadata = Some(Box::new(
            move |metadata: &designopt_core::EvaluationMetadata, row: usize| {
                crate::ops::metadata::to_host(Some(metadata))
                    .and_then(|value| slot.invoke(&callback, vec![value, Value::UInt(row as u64)]))
                    .and_then(|value| crate::ops::metadata::from_host(&value))
                    .map_err(native_callback)
            },
        ));
    }
    let precomputed = args
        .optional("precomputed_designs")
        .map(matrix)
        .transpose()?;
    let mut evaluator = CompensationEvaluator::new(base.clone(), space, options)?;
    if let Some(samples) = precomputed {
        evaluator.set_precomputed_designs(samples.view())?;
    }
    Ok(evaluator_value(
        Node::Compensation {
            evaluator: Box::new(evaluator),
            base,
            callbacks,
        },
        slot,
    ))
}
/// Copy compensation diagnostics while retaining optional selected evaluations as canonical native state.
///
/// Each retained base record also gets the key `evaluation_metadata`: the metadata of its verified base
/// evaluation (see `ops::metadata::to_host`), or None. Serde skips that field, so the bridge adds it.
pub(crate) fn compensation_diagnostics_value(
    value: &CompensationDiagnostics,
) -> BridgeResult<Value> {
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
            if let Some(records) = &row.base_evaluation_records_optimization {
                let values = records
                    .iter()
                    .map(|base| {
                        let mut entry = to_value(base)?;
                        set(
                            &mut entry,
                            "evaluation_metadata",
                            crate::ops::metadata::to_host(base.evaluation_metadata.as_ref())?,
                        )?;
                        Ok(entry)
                    })
                    .collect::<BridgeResult<Vec<_>>>()?;
                set(
                    &mut item,
                    "base_evaluation_records_optimization",
                    Value::List(values),
                )?;
            }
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
            .map(compensation_diagnostics_value)
            .transpose()
            .map(|value| value.unwrap_or(Value::None)),
    }
}
/// Evaluate finite rows with this evaluator. Read `diagnostics` for its row counts and optional retained evidence.
fn evaluate(object: &ObjectRef, args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let mut evaluator = SharedEvaluator(object.clone());
    let _activation = evaluator.activate(context)?;
    let samples = matrix(args.required("samples")?)?;
    Ok(evaluation_value(&evaluator.evaluate(samples.view())?))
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
        "reject-all" => EmptyPredictionRangePolicy::RejectAll,
        _ => {
            return Err(BridgeError::invalid(
                "empty_policy must be error or reject-all",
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
                    PredictionRange::TrainingBox(_) => "training-box",
                    PredictionRange::TrustedBox { .. } => "trusted-box",
                    PredictionRange::TrainingData { .. } => "training-data",
                    PredictionRange::RejectAll => "reject-all",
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

/// Register concrete native evaluator factories and prediction-range operations.
pub(super) fn register(registry: &mut Registry) {
    use ParamKind::*;
    for operation in const {
        [
            Operation {
                name: "NativeEvaluator.leaf",
                family: "sso_regions",
                doc: "Mark a callback as a model leaf. Callback receives a sample matrix and returns DesignEvaluation.",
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
                doc: "Combine native children with Boolean selection. trust-low-fidelity keeps low physical deficits on unselected rows. verify-all evaluates every row with high fidelity.",
                params: &[
                    p("low", Object),
                    p("high", Object),
                    p("decision", Callback),
                    k("physical_policy", Text, "trust-low-fidelity"),
                    k("retain_evaluations", Bool, "false"),
                ],
                run: multi_fidelity,
            },
            Operation {
                name: "NativeEvaluator.compensation",
                family: "sso_regions",
                doc: "Optimize native B-space coordinates for fixed A-space rows with the sequential solver. A selected row is an evaluated start or a verified refinement. A custom distance is either distance(first, second) -> real, called once per A-space pair, or distance_batch(query, candidates) -> one real per candidate row, called once per native request. Supply at most one form. With options.batch_start_evaluation, one base call evaluates all starts of an A-space row; start_batch_row_metadata(call_metadata, row) -> metadata or None then gives each start its own metadata (row is zero-based within that call). Without it a batched start has no metadata. A call without metadata makes no callback call.",
                params: &[
                    p("base", Object),
                    p("a_mask", BoolArray),
                    p("lower", RealArray),
                    p("upper", RealArray),
                    k("options", Optional(&Record), "None"),
                    k("precomputed_designs", Optional(&RealArray), "None"),
                    k("distance", Optional(&Callback), "None"),
                    k("distance_batch", Optional(&Callback), "None"),
                    k("scorers", Optional(&Record), "None"),
                    k("start_batch_row_metadata", Optional(&Callback), "None"),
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
                doc: "Derive native prediction trust and response schema from satisfying training data. reject-all preserves None bounds and training widths.",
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
            .expect("unique native evaluator operation");
    }
    registry.register_class(const { Class{name:"NativeEvaluator",doc:"Stateful native evaluator. Factories: NativeEvaluator.leaf, prediction, multi_fidelity, compensation. All callbacks remain on the owner thread. Row counts are in diagnostics.",constructor: Option::None,methods:&[
        Method{name:"evaluate",doc:"Return the checked deficits of finite rows as one DesignEvaluation.",params:&[p("samples",RealArray)],run:evaluate},
    ],getters:&[Getter{name:"diagnostics",doc:"Latest native adapter evidence or None.",get:diagnostics}]} }).expect("unique NativeEvaluator class");
    registry.register_class(const { Class{name:"PredictionRange",doc:"Native prediction trust and retained training schema. Factory: PredictionRange.from_bounds or prediction_range_from_training.",constructor: Option::None,methods:&[],getters:&[
        Getter{name:"kind",doc:"Native trust-policy name.",get:range_kind},Getter{name:"bounds",doc:"Representable finite ordered bounds or None.",get:range_box},Getter{name:"lower",doc:"Retained lower endpoints or None.",get:range_lower},Getter{name:"upper",doc:"Retained upper endpoints or None.",get:range_upper},Getter{name:"design_dimension",doc:"Retained design width or None.",get:range_dimension},Getter{name:"response_width",doc:"Retained trained-response width or None.",get:range_width},
    ]} }).expect("unique PredictionRange class");
}
