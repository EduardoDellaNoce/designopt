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
use std::{collections::BTreeMap, sync::Arc};

/// Both normalized deficit groups and optional raw measures for a single aligned batch.
#[derive(Debug, Clone)]
pub struct XRayEvaluation {
    pub evaluation: DesignEvaluation,
    pub performance_measure: Option<Array2<f64>>,
    pub physical_measure: Option<Array2<f64>>,
}

impl XRayEvaluation {
    /// Wrap core deficits without raw measures. Group widths must later match the domain schema.
    pub fn deficits(evaluation: DesignEvaluation) -> Self {
        Self {
            evaluation,
            performance_measure: None,
            physical_measure: None,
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
    /// Limit-based scales are independent of batch contents, so changing batch size does not change normalization.
    fn evaluate(
        &mut self,
        samples: ArrayView2<'_, f64>,
        config: &XRayConfig,
    ) -> Result<XRayEvaluation> {
        validate_sample_input(samples, config)?;
        let params: Vec<f64> = config.parameters.iter().map(|x| x.value).collect();
        let response = (self.evaluator)(samples, &params)?;
        let performance = convert(response.performance.view(), &config.quantities)?;
        let physical = convert(response.physical.view(), &config.physical_quantities)?;
        Ok(XRayEvaluation {
            evaluation: DesignEvaluation::new(performance, physical)?,
            performance_measure: Some(response.performance),
            physical_measure: Some(response.physical),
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

/// Convert declared raw-measure columns with fixed limit-based scales and unit weights.
fn convert(
    measure: ArrayView2<'_, f64>,
    quantities: &[crate::QuantityOfInterest],
) -> Result<Array2<f64>> {
    if measure.ncols() != quantities.len() {
        return Err(XRayError::InvalidInput(
            "raw measure width must match declared quantities".into(),
        ));
    }
    let policy = DeficitConversionPolicy {
        lower_limit: Some(Array1::from_iter(quantities.iter().map(|x| x.lower))),
        upper_limit: Some(Array1::from_iter(quantities.iter().map(|x| x.upper))),
        ..Default::default()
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
            },
        );
        Ok(())
    }
    /// Attach the selected compiled model's live input observer to the owning domain. No model evaluation occurs.
    /// Plain factories preserve explicitly attached live observers but do not certify imported input records.
    pub fn bind_domain(&self, domain: &mut XRayDomain) -> Result<()> {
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
    let mut performance = evaluation.performance_deficit().clone();
    let mut physical = evaluation.physical_feasibility_deficit().clone();
    for (matrix, quantities) in [
        (&mut performance, &config.quantities),
        (&mut physical, &config.physical_quantities),
    ] {
        for (i, q) in quantities.iter().enumerate() {
            if !q.active {
                for value in matrix.column_mut(i) {
                    if *value != f64::INFINITY {
                        *value = f64::NEG_INFINITY;
                    }
                }
            }
        }
    }
    Ok(DesignEvaluation::new(performance, physical)?)
}
