//! The model interface of X-Ray, its adapters, and the registry of compiled evaluators.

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

/// The row layout of one retained numeric channel.
///
/// Samples and labels are not numeric channels.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NumericChannelLayout {
    /// The channel name: a deficit or measure group, or an extra evaluator channel.
    pub name: String,
    /// The columns per row.
    pub columns: usize,
    /// The bytes of one element.
    pub element_bytes: usize,
    /// The NumPy type string of the elements, with byte order, for example `<f8`.
    pub dtype: String,
}

/// An extra row-aligned evaluator output, kept as row-major bytes in its own element type.
///
/// The bytes keep integer precision and Boolean masks; the batches are joined without a floating-point conversion.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NumericChannel {
    /// The rows, one per sample.
    pub rows: usize,
    /// The columns per row.
    pub columns: usize,
    /// The NumPy type string of the elements (see [`NumericChannel::new`]).
    pub dtype: String,
    /// The elements in row-major order: `rows * columns * element_bytes` bytes.
    pub bytes: Vec<u8>,
}

impl NumericChannel {
    /// Return a checked channel from row-major bytes.
    ///
    /// `dtype` is a three-character NumPy type string: a byte order (`<`, `>`, `=`, or `|` for one byte), then
    /// `b1`, `i1`, `u1`, `i2`, `u2`, `i4`, `u4`, `f4`, `i8`, `u8`, or `f8`.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for an unsupported type string, a multi-byte type with `|`, a shape whose byte count
    /// overflows, or a byte count that differs from the shape.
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

    /// Return the bytes of one element: 1, 2, 4, or 8.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a type string that [`NumericChannel::new`] does not accept.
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

    /// Check that the byte count equals rows times columns times element bytes.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for an unsupported type string, an overflowing byte count, or a different byte count.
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

/// The metadata of one evaluator batch: a portable JSON part and an optional in-memory payload.
///
/// A language binding can keep a payload of its own type in `retained` without a dependency of this crate on that
/// language. Serialization keeps `portable` and `retained_payload_present`; it cannot recreate the payload.
#[derive(Clone, Default, Serialize, Deserialize)]
pub struct EvaluatorMetadata {
    /// The portable metadata, written to session files. Default: `null`.
    pub portable: serde_json::Value,
    /// A payload was present when the batch was produced, also after a read that dropped it.
    pub retained_payload_present: bool,
    /// The in-memory payload. Not serialized.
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

/// The output of one evaluator batch: both deficit groups, optional raw measures, and extra channels.
///
/// Every array has one row per sample row of the batch.
#[derive(Debug, Clone)]
pub struct XRayEvaluation {
    /// The performance and physical feasibility deficits, one column per quantity.
    pub evaluation: DesignEvaluation,
    /// The raw performance measures, one column per performance quantity, without NaN. `None` when not available.
    pub performance_measure: Option<Array2<f64>>,
    /// The raw physical measures, one column per physical quantity, without NaN. `None` when not available.
    pub physical_measure: Option<Array2<f64>>,
    /// Extra named channels. A name must differ from the deficit and measure channel names, and the channel
    /// layout must stay the same over all batches and pairs.
    pub numeric_channels: BTreeMap<String, NumericChannel>,
    /// The metadata of this batch.
    pub metadata: EvaluatorMetadata,
}

impl XRayEvaluation {
    /// Wrap deficits without raw measures, extra channels, or metadata.
    ///
    /// The group widths must match the quantities of the configuration; the projection run checks them.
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

/// The model of an X-Ray study: evaluate sample rows and return their deficits.
///
/// A deficit is the signed violation of the limits of one quantity. A nonpositive deficit meets the
/// requirement and a positive deficit violates it. Positive infinity marks a rejected evaluation: the model gave no
/// usable response for that row, whatever its other deficits are.
///
/// Implement this trait for a model that computes deficits itself, or use an adapter: [`MeasuresEvaluator`] for a
/// function of raw measures, [`DeficitEvaluator`] for a [`DesignEvaluator`]. A closure
/// `FnMut(ArrayView2<f64>, &XRayConfig) -> Result<XRayEvaluation>` is also an evaluator. Synchronous use needs
/// neither `Send` nor `Sync`; a background worker needs `Send`.
///
/// An evaluator must give each row a result that depends only on that row and the configuration, so batch size and
/// row order change no result. Inactive quantities are masked after the call; the evaluator returns every column.
pub trait XRayEvaluator {
    /// Return the deficits of `samples` (`n` rows, one column per variable, finite) under `config`.
    ///
    /// The output has `n` rows. Deficits can hold signed infinity but never NaN.
    ///
    /// # Errors
    ///
    /// Any model failure. A failed batch stops the run, and no partial result is committed.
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
    /// Call the closure with the samples and the configuration.
    fn evaluate(
        &mut self,
        samples: ArrayView2<'_, f64>,
        config: &XRayConfig,
    ) -> Result<XRayEvaluation> {
        self(samples, config)
    }
}

/// Adapt a [`DesignEvaluator`] that returns deficits. That evaluator owns its limits and its conversion.
pub struct DeficitEvaluator<E> {
    /// The wrapped evaluator.
    pub evaluator: E,
}

impl<E: DesignEvaluator> XRayEvaluator for DeficitEvaluator<E> {
    /// Check the samples and return the deficits of the wrapped evaluator unchanged.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a nonfinite sample or a column count other than the variable count, and the errors of
    /// the wrapped evaluator.
    fn evaluate(
        &mut self,
        samples: ArrayView2<'_, f64>,
        _config: &XRayConfig,
    ) -> Result<XRayEvaluation> {
        validate_sample_input(samples, _config)?;
        Ok(XRayEvaluation::deficits(self.evaluator.evaluate(samples)?))
    }
}

/// The raw measures of one batch, one row per sample.
#[derive(Debug, Clone)]
pub struct MeasureResponse {
    /// One column per performance quantity, in configuration order. `+inf` marks a rejected evaluation.
    pub performance: Array2<f64>,
    /// One column per physical feasibility quantity, in configuration order. `+inf` marks a rejected evaluation.
    pub physical: Array2<f64>,
}

impl MeasureResponse {
    /// Return a response with these performance measures and a physical group of zero columns.
    pub fn performance_only(performance: Array2<f64>) -> Self {
        let rows = performance.nrows();
        Self {
            performance,
            physical: Array2::zeros((rows, 0)),
        }
    }
}

/// Adapt a function of raw measures, `FnMut(samples, parameters) -> MeasureResponse`.
///
/// The function receives the parameter values in the order of [`XRayConfig::parameters`]. The adapter converts each
/// measure to a deficit with the limits of its quantity and the
/// [`MeasureDeficitOptions`](crate::MeasureDeficitOptions) of its group, and keeps the raw measures.
pub struct MeasuresEvaluator<F> {
    /// The measure function.
    pub evaluator: F,
}

impl<F> XRayEvaluator for MeasuresEvaluator<F>
where
    F: for<'a, 'b> FnMut(ArrayView2<'a, f64>, &'b [f64]) -> designopt_core::Result<MeasureResponse>,
{
    /// Check the samples, call the function, and convert its measures to deficits.
    ///
    /// The conversion uses [`XRayConfig::performance_deficit_options`] and
    /// [`XRayConfig::physical_deficit_options`]. No scale comes from the batch, so the batch size changes no
    /// deficit.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a nonfinite sample, a column count other than the variable count, or a measure width
    /// other than the quantity count, and the errors of the function.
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
/// a model-rejected or stored rejected row. Scales never come from the measures of the batch.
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

/// A factory of independent model instances. Each background job and each worker thread gets its own instance.
pub type EvaluatorFactory = Arc<dyn Fn() -> Box<dyn XRayEvaluator + Send> + Send + Sync>;

/// A factory that builds an independent model instance from a frozen input declaration.
///
/// Copy the numerical values from the snapshot. Do not keep a shared reference to mutable source coefficients.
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

/// A registry of compiled evaluators by ID and version, and of the custom projection samplers.
///
/// [`XRayConfig::evaluator_id`] and [`XRayConfig::evaluator_version`] select an entry. Registration loads no
/// source code.
#[derive(Clone, Default)]
pub struct EvaluatorRegistry {
    entries: BTreeMap<String, RegistryEntry>,
    /// The custom projection samplers.
    pub samplers: ProjectionSamplerRegistry,
}

impl EvaluatorRegistry {
    /// Register a factory of independent model instances under `id` and `version`.
    ///
    /// The registry declares no model inputs for this entry, so its evidence stays unverifiable
    /// ([`ConfigurationStatus::provenance_verifiable`](crate::ConfigurationStatus::provenance_verifiable)) unless
    /// the caller attaches an observer with
    /// [`XRayDomain::set_evaluator_input_provider`](crate::XRayDomain::set_evaluator_input_provider). Shared
    /// hidden state of the instances is the responsibility of the caller.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a blank ID or version, or an ID that is already registered.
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
    /// Register a live input observer and a factory that builds a model from a frozen declaration.
    ///
    /// The stamp of a domain bound with [`bind_domain`](Self::bind_domain) then holds the declared inputs, and a job
    /// builds its model from the values that the job froze.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a blank ID or version or a registered ID, and the errors of one call of `inputs` and of
    /// [`InputSnapshot::validate`].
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
    /// quantity limits, and deficits that equal the limit conversion of [`MeasuresEvaluator`].
    /// A [`MeasuresEvaluator`] meets both conditions. The declaration permits
    /// [`RelabelScope::LabelsAndLimits`](crate::RelabelScope::LabelsAndLimits) for this model, so a
    /// limit edit can relabel the retained samples without a model call.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for an unregistered ID.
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
    /// Attach the input observers of the selected model and of a custom sampler to `domain`. No model is called.
    ///
    /// A plain entry keeps a live observer that the caller attached, and removes an imported input record, which
    /// cannot describe the current model. A stored domain is left unchanged. A failure leaves `domain` unchanged.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for an unregistered ID or a version mismatch, and the errors of the observers.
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
    /// Return the registered evaluator IDs and versions, sorted by ID.
    pub fn models(&self) -> Vec<(&str, &str)> {
        self.entries
            .iter()
            .map(|(id, x)| (id.as_str(), x.version.as_str()))
            .collect()
    }
    /// Build a model instance for `config`. An input-aware entry builds it from the current declared inputs.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for an unregistered ID or a version mismatch, and the errors of the input observer and of
    /// the factory.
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
    /// Build a model instance from the inputs that `domain` holds, frozen or live.
    ///
    /// An input-aware entry needs [`bind_domain`](Self::bind_domain) before a snapshot or a job starts.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for an unregistered ID, a version mismatch, or an input-aware entry without bound inputs, and
    /// the errors of the factory.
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
