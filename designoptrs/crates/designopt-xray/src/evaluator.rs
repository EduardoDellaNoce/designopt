//! Adapt native measure closures and core deficit evaluators without requiring Python.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{
    InputProvider, InputSnapshot, ProjectionSamplerRegistry, Result, XRayConfig, XRayDomain,
    XRayError,
};
use designopt_core::{
    DeficitConversionPolicy, DesignEvaluation, DesignEvaluator, measure_to_deficit,
};
use ndarray::{Array1, Array2, ArrayView2};
use serde::{Deserialize, Serialize};
use std::{borrow::Cow, collections::BTreeMap, sync::Arc};

/// Exact row layout of one retained numeric channel.
/// Dtype identifies the element representation, including byte order. Samples and labels are not numeric evaluator channels.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NumericChannelLayout {
    pub name: String,
    pub columns: usize,
    pub element_bytes: usize,
    pub dtype: String,
}

/// Row-major real numeric evidence with its original element representation.
/// Bytes retain integer precision and Boolean masks. No floating-point conversion occurs during batching.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NumericChannel {
    pub rows: usize,
    pub columns: usize,
    pub dtype: String,
    pub bytes: Vec<u8>,
}

impl NumericChannel {
    /// Construct an aligned real numeric matrix from row-major bytes.
    /// Accept NumPy dtype strings for Boolean, signed/unsigned 8–64-bit integers, and 32/64-bit floats.
    /// Return an error for an unsupported dtype, shape overflow, or a byte count that disagrees with the shape.
    pub fn new(rows: usize, columns: usize, dtype: String, bytes: Vec<u8>) -> Result<Self> {
        let channel = Self {
            rows,
            columns,
            dtype,
            bytes,
        };
        channel.validate()?;
        Ok(channel)
    }

    /// Return the byte width of one supported real element, or an invalid-input error.
    pub fn element_bytes(&self) -> Result<usize> {
        let representation = self.dtype.as_bytes();
        if representation.len() != 3 || !matches!(representation[0], b'<' | b'>' | b'|' | b'=') {
            return Err(XRayError::InvalidInput(
                "numeric channels require an explicit real dtype string".into(),
            ));
        }
        if representation[0] == b'|' && representation[2] != b'1' {
            return Err(XRayError::InvalidInput(
                "multi-byte numeric channels require an explicit byte order".into(),
            ));
        }
        match &self.dtype[1..] {
            "b1" | "i1" | "u1" => Ok(1),
            "i2" | "u2" => Ok(2),
            "i4" | "u4" | "f4" => Ok(4),
            "i8" | "u8" | "f8" => Ok(8),
            _ => Err(XRayError::InvalidInput(
                "numeric channels require Boolean, integer, or f32/f64 values".into(),
            )),
        }
    }

    /// Check that every byte belongs to one declared row and column.
    pub fn validate(&self) -> Result<()> {
        let bytes = self
            .rows
            .checked_mul(self.columns)
            .and_then(|count| count.checked_mul(self.element_bytes().ok()?))
            .ok_or_else(|| {
                XRayError::InvalidInput("numeric channel shape or dtype is invalid".into())
            })?;
        if bytes != self.bytes.len() {
            return Err(XRayError::InvalidInput(
                "numeric channel bytes disagree with its row-major shape".into(),
            ));
        }
        Ok(())
    }
}

/// Complete evaluator metadata in memory, with an explicit portable declaration for serialization.
/// A binding can retain an arbitrary caller-owned payload without making the numerical crate depend on that language.
/// Serialization retains `portable` and records whether a language-owned payload was present. It cannot recreate that payload.
#[derive(Clone, Default, Serialize, Deserialize)]
pub struct EvaluatorMetadata {
    pub portable: serde_json::Value,
    pub retained_payload_present: bool,
    #[serde(skip)]
    pub retained: Option<Arc<dyn std::any::Any + Send + Sync>>,
}

impl std::fmt::Debug for EvaluatorMetadata {
    /// Show the portable declaration and payload availability without inspecting arbitrary evaluator state.
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("EvaluatorMetadata")
            .field("portable", &self.portable)
            .field("retained_payload_present", &self.retained_payload_present)
            .field("payload_available", &self.retained.is_some())
            .finish()
    }
}

/// Both normalized deficit groups and optional raw measures for a single aligned batch.
#[derive(Debug, Clone)]
pub struct XRayEvaluation {
    pub evaluation: DesignEvaluation,
    pub performance_measure: Option<Array2<f64>>,
    pub physical_measure: Option<Array2<f64>>,
    pub numeric_channels: BTreeMap<String, NumericChannel>,
    pub metadata: EvaluatorMetadata,
}

impl XRayEvaluation {
    /// Wrap core deficits without raw measures. Group widths must later match the domain schema.
    pub fn deficits(evaluation: DesignEvaluation) -> Self {
        Self {
            evaluation,
            performance_measure: None,
            physical_measure: None,
            numeric_channels: BTreeMap::new(),
            metadata: EvaluatorMetadata::default(),
        }
    }
}

/// Evaluate finite sample rows against the complete copied configuration.
/// Synchronous users need neither Send nor Sync. Only the background-worker boundary requires Send.
pub trait XRayEvaluator {
    /// Return one deficit row per sample and optional equally shaped raw-measure channels.
    /// Deficits may contain signed infinity but never NaN. Positive infinity rejects the model row.
    fn evaluate(
        &mut self,
        samples: ArrayView2<'_, f64>,
        config: &XRayConfig,
    ) -> Result<XRayEvaluation>;
}

impl<F> XRayEvaluator for F
where
    F: for<'a, 'b> FnMut(ArrayView2<'a, f64>, &'b XRayConfig) -> Result<XRayEvaluation>,
{
    /// Forward sample-major finite rows and immutable configuration to a native mutable closure.
    fn evaluate(
        &mut self,
        samples: ArrayView2<'_, f64>,
        config: &XRayConfig,
    ) -> Result<XRayEvaluation> {
        self(samples, config)
    }
}

/// Adapt any core DesignEvaluator. Measure limits remain owned by that evaluator.
pub struct DeficitEvaluator<E> {
    pub evaluator: E,
}

impl<E: DesignEvaluator> XRayEvaluator for DeficitEvaluator<E> {
    /// Evaluate sample rows without conversion. Quantity activation is applied by the engine afterward.
    fn evaluate(
        &mut self,
        samples: ArrayView2<'_, f64>,
        _config: &XRayConfig,
    ) -> Result<XRayEvaluation> {
        validate_sample_input(samples, _config)?;
        Ok(XRayEvaluation::deficits(self.evaluator.evaluate(samples)?))
    }
}

/// Raw performance and physical response measures, with one sample per row.
#[derive(Debug, Clone)]
pub struct MeasureResponse {
    pub performance: Array2<f64>,
    pub physical: Array2<f64>,
}

impl MeasureResponse {
    /// Construct a performance-only response and an aligned zero-column physical group.
    pub fn performance_only(performance: Array2<f64>) -> Self {
        let rows = performance.nrows();
        Self {
            performance,
            physical: Array2::zeros((rows, 0)),
        }
    }
}

/// Adapt a native closure returning raw measures. Constant parameters follow configuration order.
pub struct MeasuresEvaluator<F> {
    pub evaluator: F,
}

impl<F> XRayEvaluator for MeasuresEvaluator<F>
where
    F: for<'a, 'b> FnMut(ArrayView2<'a, f64>, &'b [f64]) -> designopt_core::Result<MeasureResponse>,
{
    /// Evaluate finite design rows, convert each measure to a normalized signed deficit, and retain raw channels.
    /// The conversion uses `XRayConfig::performance_deficit_options` and `physical_deficit_options`.
    /// Limit-based scales are independent of batch contents, and so are configured factors and weights, so changing
    /// batch size does not change normalization.
    fn evaluate(
        &mut self,
        samples: ArrayView2<'_, f64>,
        config: &XRayConfig,
    ) -> Result<XRayEvaluation> {
        validate_sample_input(samples, config)?;
        let params: Vec<f64> = config.parameters.iter().map(|x| x.value).collect();
        let response = (self.evaluator)(samples, &params)?;
        let performance = convert(
            response.performance.view(),
            &config.quantities,
            &config.performance_deficit_options,
        )?;
        let physical = convert(
            response.physical.view(),
            &config.physical_quantities,
            &config.physical_deficit_options,
        )?;
        Ok(XRayEvaluation {
            evaluation: DesignEvaluation::new(performance, physical)?,
            performance_measure: Some(response.performance),
            physical_measure: Some(response.physical),
            numeric_channels: BTreeMap::new(),
            metadata: EvaluatorMetadata::default(),
        })
    }
}

/// Require finite sample-major coordinates with the declared design width before a native adapter calls model code.
fn validate_sample_input(samples: ArrayView2<'_, f64>, config: &XRayConfig) -> Result<()> {
    if samples.ncols() != config.variables.len() || samples.iter().any(|x| !x.is_finite()) {
        return Err(XRayError::InvalidInput(
            "model samples require finite coordinates and the declared design width".into(),
        ));
    }
    Ok(())
}

/// Convert declared raw-measure columns with the limits of `quantities` and the factors and weights of `options`.
/// A `None` factor selects the automatic limit-based scale; the policy writes it as NaN. A measure of positive
/// infinity always gives a deficit of positive infinity, also in a column without an active upper limit. This marks
/// a model-rejected or stored rejected row, as DesignOptPy does. Scales never come from the measures of the batch.
pub(crate) fn convert(
    measure: ArrayView2<'_, f64>,
    quantities: &[crate::QuantityOfInterest],
    options: &crate::MeasureDeficitOptions,
) -> Result<Array2<f64>> {
    if measure.ncols() != quantities.len() {
        return Err(XRayError::InvalidInput(
            "raw measure width must match declared quantities".into(),
        ));
    }
    let policy = DeficitConversionPolicy {
        lower_limit: Some(Array1::from_iter(quantities.iter().map(|x| x.lower))),
        upper_limit: Some(Array1::from_iter(quantities.iter().map(|x| x.upper))),
        normalization_factor: Some(Array1::from_iter(
            options
                .normalization_factor
                .iter()
                .map(|factor| factor.unwrap_or(f64::NAN)),
        )),
        weight: Some(Array1::from(options.weight.clone())),
        weight_lower_limit: options.weight_lower_limit.clone().map(Array1::from),
        weight_upper_limit: options.weight_upper_limit.clone().map(Array1::from),
        reject_positive_infinity: true,
        normalize_with_measure: false,
    };
    Ok(measure_to_deficit(measure, &policy)?.0)
}

/// A compiled evaluator factory. A fresh model instance belongs to each background job.
pub type EvaluatorFactory = Arc<dyn Fn() -> Box<dyn XRayEvaluator + Send> + Send + Sync>;

/// Construct an independently owned model from exactly the captured declared inputs.
/// Copy numerical fields from `inputs`; do not retain mutable source coefficients through shared references.
pub type InputEvaluatorFactory =
    Arc<dyn Fn(&InputSnapshot) -> Result<Box<dyn XRayEvaluator + Send>> + Send + Sync>;

#[derive(Clone)]
enum ModelFactory {
    Plain(EvaluatorFactory),
    Declared {
        inputs: InputProvider,
        factory: InputEvaluatorFactory,
    },
}

#[derive(Clone)]
struct RegistryEntry {
    version: String,
    factory: ModelFactory,
    /// The model declared limit-independent raw measures (see `declare_limit_independent_measures`).
    limit_independent_measures: bool,
}

/// An explicit registry of compiled Rust evaluators. Registration never loads source code or Python modules.
#[derive(Clone, Default)]
pub struct EvaluatorRegistry {
    entries: BTreeMap<String, RegistryEntry>,
    pub samplers: ProjectionSamplerRegistry,
}

impl EvaluatorRegistry {
    /// Register a unique nonempty ID/version and a thread-safe factory producing independently owned models.
    /// Return an error for duplicates. Captured shared hidden model state remains the caller's responsibility.
    pub fn register(
        &mut self,
        id: impl Into<String>,
        version: impl Into<String>,
        factory: EvaluatorFactory,
    ) -> Result<()> {
        let id = id.into();
        let version = version.into();
        if id.trim().is_empty() || version.trim().is_empty() || self.entries.contains_key(&id) {
            return Err(XRayError::InvalidInput(
                "evaluator ID/version must be nonempty and ID must be unique".into(),
            ));
        }
        self.entries.insert(
            id,
            RegistryEntry {
                version,
                factory: ModelFactory::Plain(factory),
                limit_independent_measures: false,
            },
        );
        Ok(())
    }
    /// Register a live input declaration and a factory that creates a model from a copied declaration.
    /// This separates numerical coefficients from mutable runtime counters and supplies configuration-clone semantics.
    pub fn register_with_inputs(
        &mut self,
        id: impl Into<String>,
        version: impl Into<String>,
        inputs: InputProvider,
        factory: InputEvaluatorFactory,
    ) -> Result<()> {
        let id = id.into();
        let version = version.into();
        if id.trim().is_empty() || version.trim().is_empty() || self.entries.contains_key(&id) {
            return Err(XRayError::InvalidInput(
                "evaluator ID/version must be nonempty and ID must be unique".into(),
            ));
        }
        inputs()?.validate()?;
        self.entries.insert(
            id,
            RegistryEntry {
                version,
                factory: ModelFactory::Declared { inputs, factory },
                limit_independent_measures: false,
            },
        );
        Ok(())
    }
    /// Declare that the registered model `id` returns raw measures that do not depend on the
    /// quantity limits, and deficits that equal the limit conversion of `MeasuresEvaluator`.
    /// A `MeasuresEvaluator` meets both conditions. The declaration permits
    /// `RelabelScope::LabelsAndLimits` for this model, so a limit edit can relabel the retained
    /// samples without a model call. Return an error for an unregistered ID.
    pub fn declare_limit_independent_measures(&mut self, id: &str) -> Result<()> {
        let entry = self.entries.get_mut(id).ok_or_else(|| {
            XRayError::InvalidInput(format!("Rust evaluator '{id}' is not registered"))
        })?;
        entry.limit_independent_measures = true;
        Ok(())
    }
    /// Return whether the model of `config` declared limit-independent raw measures.
    /// An unregistered model or a version mismatch gives false.
    pub fn limit_independent_measures(&self, config: &XRayConfig) -> bool {
        self.entry(config)
            .is_ok_and(|entry| entry.limit_independent_measures)
    }
    /// Attach the selected compiled model's live input observer to the owning domain. No model evaluation occurs.
    /// Plain factories preserve explicitly attached live observers but do not certify imported input records.
    pub fn bind_domain(&self, domain: &mut XRayDomain) -> Result<()> {
        if domain.config().sample_data.is_some() {
            return Ok(());
        }
        let entry = self.entry(domain.config())?;
        let mut bound = domain.clone();
        match &entry.factory {
            ModelFactory::Plain(_) if domain.evaluator_input_observer_live() => {}
            ModelFactory::Plain(_) => bound.set_evaluator_input_provider(None)?,
            ModelFactory::Declared { inputs, .. } => {
                bound.set_evaluator_input_provider(Some(inputs.clone()))?
            }
        }
        self.samplers.bind_domain(&mut bound)?;
        *domain = bound;
        Ok(())
    }
    /// Freeze inputs only where a compiled factory supports independent configuration copies.
    /// Shared collaborators keep live observers so mutations during computation remain detectable.
    pub(crate) fn snapshot_for_job(&self, domain: &XRayDomain) -> Result<XRayDomain> {
        if domain.config().sample_data.is_some() {
            return domain.snapshot();
        }
        let evaluator = matches!(
            self.entry(domain.config())?.factory,
            ModelFactory::Declared { .. }
        );
        let sampler = self
            .samplers
            .clones_inputs(&domain.config().projection_sampling)?;
        domain.snapshot_collaborators(evaluator, sampler)
    }
    /// Return registered evaluator IDs and versions in deterministic name order.
    pub fn models(&self) -> Vec<(&str, &str)> {
        self.entries
            .iter()
            .map(|(id, x)| (id.as_str(), x.version.as_str()))
            .collect()
    }
    /// Construct the exact declared compiled model. Missing IDs and version mismatches are errors.
    pub fn create(&self, config: &XRayConfig) -> Result<Box<dyn XRayEvaluator + Send>> {
        let entry = self.entry(config)?;
        match &entry.factory {
            ModelFactory::Plain(factory) => Ok(factory()),
            ModelFactory::Declared { inputs, factory } => {
                let inputs = inputs()?;
                inputs.validate()?;
                factory(&inputs)
            }
        }
    }
    /// Create a model from the domain's already captured values, preserving independent snapshot responses.
    /// Input-aware models require `bind_domain` before a snapshot or job starts. Plain factories remain explicitly undeclared.
    pub fn create_for_domain(&self, domain: &XRayDomain) -> Result<Box<dyn XRayEvaluator + Send>> {
        let entry = self.entry(domain.config())?;
        match &entry.factory {
            ModelFactory::Plain(factory) => Ok(factory()),
            ModelFactory::Declared { factory, .. } => {
                let inputs = domain.evaluator_input_snapshot()?.ok_or_else(|| XRayError::InvalidInput(
                    "input-aware evaluator requires its registry declaration bound to the domain before computation".into()))?;
                factory(&inputs)
            }
        }
    }
    /// Resolve one exact compiled ID/version without constructing or evaluating a model.
    fn entry(&self, config: &XRayConfig) -> Result<&RegistryEntry> {
        let entry = self.entries.get(&config.evaluator_id).ok_or_else(|| {
            XRayError::InvalidInput(format!(
                "Rust evaluator '{}' is not registered; compile/register the model first",
                config.evaluator_id
            ))
        })?;
        if entry.version != config.evaluator_version {
            return Err(XRayError::InvalidInput(
                "registered Rust evaluator version differs from configuration".into(),
            ));
        }
        Ok(entry)
    }
}

/// Validate row and column alignment before any batch joins retained evidence.
pub(crate) fn validate_batch(
    output: &XRayEvaluation,
    rows: usize,
    config: &XRayConfig,
) -> Result<()> {
    for (name, channel) in &output.numeric_channels {
        channel.validate()?;
        if channel.rows != rows
            || matches!(
                name.as_str(),
                "performance_deficit"
                    | "physical_deficit"
                    | "physical_feasibility_deficit"
                    | "performance_measure"
                    | "physical_measure"
            )
        {
            return Err(XRayError::InvalidInput(
                "extra numeric channels need aligned rows and distinct channel names".into(),
            ));
        }
    }
    let evaluation = &output.evaluation;
    if evaluation.n_samples() != rows
        || evaluation.performance_deficit().ncols() != config.quantities.len()
        || evaluation.physical_feasibility_deficit().ncols() != config.physical_quantities.len()
    {
        return Err(XRayError::InvalidInput(
            "evaluator deficit rows or declared column schema changed".into(),
        ));
    }
    for (channel, width) in [
        (&output.performance_measure, config.quantities.len()),
        (&output.physical_measure, config.physical_quantities.len()),
    ] {
        if let Some(channel) = channel
            && (channel.nrows() != rows
                || channel.ncols() != width
                || channel.iter().any(|x| x.is_nan()))
        {
            return Err(XRayError::InvalidInput(
                "raw measure channel must match sample rows and declared width, without NaN".into(),
            ));
        }
    }
    Ok(())
}

/// Disable inactive finite deficits. Preserve positive-infinity model rejection independently of activation.
pub(crate) fn masked_evaluation(
    evaluation: &DesignEvaluation,
    config: &XRayConfig,
) -> Result<DesignEvaluation> {
    masked_deficits(
        evaluation.performance_deficit(),
        evaluation.physical_feasibility_deficit(),
        config,
    )
}

/// Build the effective evaluation of two raw deficit matrices with one copy of each matrix.
/// Input: aligned performance and physical deficits without NaN. Output: the performance deficits
/// with each inactive finite deficit set to negative infinity, and the physical deficits unchanged.
/// Positive infinity keeps the model rejection of a row, whether its quantity is active or not.
pub(crate) fn masked_deficits(
    performance: &Array2<f64>,
    physical: &Array2<f64>,
    config: &XRayConfig,
) -> Result<DesignEvaluation> {
    // Physical feasibility is mandatory. Activation never removes a physical requirement.
    Ok(DesignEvaluation::new(
        masked_performance(performance, config),
        physical.clone(),
    )?)
}

/// Return a copy of raw performance deficits with each inactive finite deficit set to negative
/// infinity. Positive infinity stays, so a model rejection keeps its mark whether its quantity is
/// active or not. Input: deficits without NaN, one column per performance quantity.
pub(crate) fn masked_performance(performance: &Array2<f64>, config: &XRayConfig) -> Array2<f64> {
    let mut performance = performance.clone();
    for (i, quantity) in config.quantities.iter().enumerate() {
        if !quantity.active {
            for value in performance.column_mut(i) {
                if *value != f64::INFINITY {
                    *value = f64::NEG_INFINITY;
                }
            }
        }
    }
    performance
}

/// Return the evaluation that the labels use: `evaluation` itself when every performance quantity
/// is active, otherwise its masked copy from `masked_evaluation`.
/// With every quantity active, the mask changes no value, so both forms give the same labels.
/// The borrowed form copies no deficit matrix.
pub(crate) fn effective_evaluation<'a>(
    evaluation: &'a DesignEvaluation,
    config: &XRayConfig,
) -> Result<Cow<'a, DesignEvaluation>> {
    if config.quantities.iter().all(|quantity| quantity.active) {
        Ok(Cow::Borrowed(evaluation))
    } else {
        masked_evaluation(evaluation, config).map(Cow::Owned)
    }
}
