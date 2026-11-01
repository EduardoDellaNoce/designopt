//! Select native projection samplers and validate every returned design before model work.
//! Sampling policies change numerical evidence. Their IDs, versions, and options belong to numerical configuration.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{InputProvider, InputSnapshot, JobControl, Result, XRayDomain, XRayError};
use designopt_core::{
    DesignBox, LatinHypercubeOptions, LatinOptimization, sample_box,
    sample_latin_hypercube_with_options,
};
use ndarray::Array2;
use rand::RngCore;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{collections::BTreeMap, sync::Arc};

/// Declared projection-sampling code and its result-affecting options. This record never loads executable code.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectionSampling {
    pub id: String,
    pub version: String,
    pub options: Value,
}

impl Default for ProjectionSampling {
    /// Use native independent uniform box sampling with no additional options.
    fn default() -> Self {
        Self {
            id: "uniform".into(),
            version: "1".into(),
            options: serde_json::json!({}),
        }
    }
}

impl ProjectionSampling {
    /// Require named compiled code and a JSON object of options. Validate supported built-in options before any model call.
    pub fn validate(&self) -> Result<()> {
        if self.id.trim().is_empty() || self.version.trim().is_empty() || !self.options.is_object()
        {
            return Err(XRayError::InvalidInput(
                "projection sampling requires an ID, version, and JSON object of options".into(),
            ));
        }
        if self.is_builtin() {
            if self.version != "1" {
                return Err(XRayError::InvalidInput(
                    "unsupported native projection sampler version".into(),
                ));
            }
            match self.id.as_str() {
                "uniform"
                    if self
                        .options
                        .as_object()
                        .is_some_and(|options| !options.is_empty()) =>
                {
                    return Err(XRayError::InvalidInput(
                        "uniform projection sampling accepts an empty options object".into(),
                    ));
                }
                "latin_hypercube" => {
                    let _: LatinProjectionOptions =
                        serde_json::from_value(self.options.clone()).map_err(option_error)?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Report whether the ID names code provided by this crate. Other IDs require an explicit native callback or registry entry.
    pub fn is_builtin(&self) -> bool {
        matches!(self.id.as_str(), "uniform" | "latin_hypercube")
    }
}

/// Bounded Latin-hypercube projection controls. Every coordinate uses each equal-width stratum exactly once.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct LatinProjectionOptions {
    scramble: bool,
}
impl Default for LatinProjectionOptions {
    /// Jitter inside each stratum instead of using only its midpoint.
    fn default() -> Self {
        Self { scramble: true }
    }
}

/// Actual completed predictor work inside a sampler, when the sampler can report it.
/// Unknown work stays `None`; it never becomes a fabricated zero count.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PredictionWork {
    pub rows: usize,
    pub batches: usize,
}

impl PredictionWork {
    /// Sum returned predictor rows and calls without wrapping. Counts describe completed calls, not requested future work.
    pub(crate) fn checked_add(self, other: Self) -> Result<Self> {
        Ok(Self {
            rows: self
                .rows
                .checked_add(other.rows)
                .ok_or_else(work_overflow)?,
            batches: self
                .batches
                .checked_add(other.batches)
                .ok_or_else(work_overflow)?,
        })
    }
}

/// One complete sampler return. The engine validates shape, finiteness, and bounds before evaluation.
pub struct SamplingOutcome {
    pub samples: Array2<f64>,
    pub prediction_work: Option<PredictionWork>,
}
impl SamplingOutcome {
    /// Wrap samples whose internal predictor work is unavailable. This does not claim that no predictor ran.
    pub fn untracked(samples: Array2<f64>) -> Self {
        Self {
            samples,
            prediction_work: None,
        }
    }
}

/// Actual projection-sampling work. Model evaluator batches remain separate from optional sampler predictor work.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SamplingDiagnostics {
    pub calls: usize,
    pub returned_rows: usize,
    pub prediction_work: Option<PredictionWork>,
}
impl SamplingDiagnostics {
    /// Add one returned sampler call. A missing predictor report makes the aggregate explicitly unavailable.
    pub(crate) fn record(&mut self, outcome: &SamplingOutcome) -> Result<()> {
        self.prediction_work = if self.calls == 0 {
            outcome.prediction_work
        } else {
            match (self.prediction_work, outcome.prediction_work) {
                (Some(left), Some(right)) => Some(left.checked_add(right)?),
                _ => None,
            }
        };
        self.calls = self.calls.checked_add(1).ok_or_else(work_overflow)?;
        self.returned_rows = self
            .returned_rows
            .checked_add(outcome.samples.nrows())
            .ok_or_else(work_overflow)?;
        Ok(())
    }
}

/// Produce full finite designs inside the supplied mixed projection/solution box.
/// Check `control` inside long custom policies. In-process callback code cannot be interrupted by the engine.
pub trait ProjectionSampler {
    /// Return exactly `count` rows and `bounds.dimension()` columns, plus optional actual predictor counts.
    fn sample(
        &mut self,
        bounds: &DesignBox,
        count: usize,
        rng: &mut dyn RngCore,
        configuration: &ProjectionSampling,
        control: &JobControl,
    ) -> Result<SamplingOutcome>;
}

impl<F> ProjectionSampler for F
where
    F: FnMut(
        &DesignBox,
        usize,
        &mut dyn RngCore,
        &ProjectionSampling,
        &JobControl,
    ) -> Result<Array2<f64>>,
{
    /// Forward a native sample callback. A plain matrix return leaves internal predictor work unavailable.
    fn sample(
        &mut self,
        bounds: &DesignBox,
        count: usize,
        rng: &mut dyn RngCore,
        configuration: &ProjectionSampling,
        control: &JobControl,
    ) -> Result<SamplingOutcome> {
        Ok(SamplingOutcome::untracked(self(
            bounds,
            count,
            rng,
            configuration,
            control,
        )?))
    }
}

/// Native uniform and Latin-hypercube sampling without evaluator or predictor work.
pub struct BuiltinProjectionSampler;
impl ProjectionSampler for BuiltinProjectionSampler {
    /// Sample requested coordinates and retain exact fixed coordinates. Validate options before generation.
    fn sample(
        &mut self,
        bounds: &DesignBox,
        count: usize,
        mut rng: &mut dyn RngCore,
        configuration: &ProjectionSampling,
        control: &JobControl,
    ) -> Result<SamplingOutcome> {
        configuration.validate()?;
        control.check()?;
        let samples = match configuration.id.as_str() {
            "uniform" => sample_box(bounds, count, &mut rng)?,
            "latin_hypercube" => {
                let selected: LatinProjectionOptions =
                    serde_json::from_value(configuration.options.clone()).map_err(option_error)?;
                let options = LatinHypercubeOptions {
                    scramble: selected.scramble,
                    optimization: Some(LatinOptimization::None),
                    ..Default::default()
                };
                sample_latin_hypercube_with_options(bounds, count, &mut rng, &options)?.samples
            }
            _ => {
                return Err(XRayError::InvalidInput(
                    "custom projection sampler requires a compiled callback or registry entry"
                        .into(),
                ));
            }
        };
        Ok(SamplingOutcome {
            samples,
            prediction_work: Some(PredictionWork::default()),
        })
    }
}

/// Build an independent sampler from its copied configuration. Factories never load source text.
pub type SamplerFactory =
    Arc<dyn Fn(&ProjectionSampling) -> Result<Box<dyn ProjectionSampler + Send>> + Send + Sync>;

/// Construct a sampler from copied options and frozen declared collaborator inputs.
pub type InputSamplerFactory = Arc<
    dyn Fn(&ProjectionSampling, &InputSnapshot) -> Result<Box<dyn ProjectionSampler + Send>>
        + Send
        + Sync,
>;

#[derive(Clone)]
enum SamplingFactory {
    Plain(SamplerFactory),
    Declared {
        inputs: InputProvider,
        factory: InputSamplerFactory,
    },
}

#[derive(Clone)]
struct SamplerEntry {
    version: String,
    factory: SamplingFactory,
}

/// Compiled custom projection policies. Built-in uniform and Latin-hypercube IDs remain reserved.
#[derive(Clone, Default)]
pub struct ProjectionSamplerRegistry {
    entries: BTreeMap<String, SamplerEntry>,
}
impl ProjectionSamplerRegistry {
    /// Register a unique custom ID/version and a factory that copies numerical options into an independent job instance.
    pub fn register(
        &mut self,
        id: impl Into<String>,
        version: impl Into<String>,
        factory: SamplerFactory,
    ) -> Result<()> {
        let id = id.into();
        let version = version.into();
        if id.trim().is_empty()
            || version.trim().is_empty()
            || matches!(id.as_str(), "uniform" | "latin_hypercube")
            || self.entries.contains_key(&id)
        {
            return Err(XRayError::InvalidInput(
                "sampler ID/version must be nonempty and custom sampler IDs must be unique".into(),
            ));
        }
        self.entries.insert(
            id,
            SamplerEntry {
                version,
                factory: SamplingFactory::Plain(factory),
            },
        );
        Ok(())
    }
    /// Register a custom sampler whose independent job instances copy values from a live input declaration.
    pub fn register_with_inputs(
        &mut self,
        id: impl Into<String>,
        version: impl Into<String>,
        inputs: InputProvider,
        factory: InputSamplerFactory,
    ) -> Result<()> {
        let id = id.into();
        let version = version.into();
        if id.trim().is_empty()
            || version.trim().is_empty()
            || matches!(id.as_str(), "uniform" | "latin_hypercube")
            || self.entries.contains_key(&id)
        {
            return Err(XRayError::InvalidInput(
                "sampler ID/version must be nonempty and custom sampler IDs must be unique".into(),
            ));
        }
        inputs()?.validate()?;
        self.entries.insert(
            id,
            SamplerEntry {
                version,
                factory: SamplingFactory::Declared { inputs, factory },
            },
        );
        Ok(())
    }
    /// Bind registered custom input declarations. Preserve manually attached live observers for plain callback factories.
    pub fn bind_domain(&self, domain: &mut XRayDomain) -> Result<()> {
        if domain.config().projection_sampling.is_builtin() {
            return domain.set_sampler_input_provider(None);
        }
        let entry = self.entry(&domain.config().projection_sampling)?;
        match &entry.factory {
            SamplingFactory::Declared { inputs, .. } => {
                domain.set_sampler_input_provider(Some(inputs.clone()))
            }
            SamplingFactory::Plain(_) if domain.sampler_input_observer_live() => Ok(()),
            SamplingFactory::Plain(_) => domain.set_sampler_input_provider(None),
        }
    }
    /// Return compiled policy IDs and versions, including the two built-in policies, in name order.
    pub fn policies(&self) -> Vec<(&str, &str)> {
        let mut policies = vec![("uniform", "1"), ("latin_hypercube", "1")];
        policies.extend(
            self.entries
                .iter()
                .map(|(id, entry)| (id.as_str(), entry.version.as_str())),
        );
        policies.sort_unstable();
        policies
    }
    /// Create the exact configured native sampler. Reject missing IDs and mismatched versions before model calls.
    pub fn create(
        &self,
        configuration: &ProjectionSampling,
    ) -> Result<Box<dyn ProjectionSampler + Send>> {
        configuration.validate()?;
        if configuration.is_builtin() {
            return Ok(Box::new(BuiltinProjectionSampler));
        }
        let entry = self.entry(configuration)?;
        match &entry.factory {
            SamplingFactory::Plain(factory) => factory(configuration),
            SamplingFactory::Declared { inputs, factory } => {
                let inputs = inputs()?;
                inputs.validate()?;
                factory(configuration, &inputs)
            }
        }
    }
    /// Construct a custom policy from the domain's captured values. Plain factories keep their explicit unknown-state limit.
    pub fn create_for_domain(
        &self,
        domain: &XRayDomain,
    ) -> Result<Box<dyn ProjectionSampler + Send>> {
        let configuration = &domain.config().projection_sampling;
        configuration.validate()?;
        if configuration.is_builtin() {
            return Ok(Box::new(BuiltinProjectionSampler));
        }
        let entry = self.entry(configuration)?;
        match &entry.factory {
            SamplingFactory::Plain(factory) => factory(configuration),
            SamplingFactory::Declared { factory, .. } => {
                let inputs = domain.sampler_input_snapshot()?.ok_or_else(|| {
                    XRayError::InvalidInput(
                        "input-aware sampler requires its declaration bound to the domain".into(),
                    )
                })?;
                factory(configuration, &inputs)
            }
        }
    }
    /// Report whether a policy can create an independent sampler from a captured input record.
    pub(crate) fn clones_inputs(&self, configuration: &ProjectionSampling) -> Result<bool> {
        if configuration.is_builtin() {
            return Ok(true);
        }
        Ok(matches!(
            self.entry(configuration)?.factory,
            SamplingFactory::Declared { .. }
        ))
    }
    /// Resolve one exact custom sampler ID/version without constructing a callback.
    fn entry(&self, configuration: &ProjectionSampling) -> Result<&SamplerEntry> {
        let entry = self.entries.get(&configuration.id).ok_or_else(|| {
            XRayError::InvalidInput(format!(
                "projection sampler '{}' is not compiled and registered",
                configuration.id
            ))
        })?;
        if entry.version != configuration.version {
            return Err(XRayError::InvalidInput(
                "registered projection sampler version differs from configuration".into(),
            ));
        }
        Ok(entry)
    }
}

/// Reject malformed or out-of-box sampler output before any model batch can observe it.
pub(crate) fn validate_projection_samples(
    samples: &Array2<f64>,
    bounds: &DesignBox,
    count: usize,
) -> Result<()> {
    if samples.dim() != (count, bounds.dimension()) || samples.iter().any(|x| !x.is_finite()) {
        return Err(XRayError::InvalidInput(
            "projection sampler must return the requested finite sample rows and design width"
                .into(),
        ));
    }
    if bounds
        .contains(samples.view())?
        .iter()
        .any(|inside| !inside)
    {
        return Err(XRayError::InvalidInput(
            "projection sampler returned a design outside its projection/solution bounds".into(),
        ));
    }
    Ok(())
}

/// Preserve a sampler option failure as invalid declared configuration.
fn option_error(error: serde_json::Error) -> XRayError {
    XRayError::InvalidInput(format!("invalid projection sampler options: {error}"))
}
/// Describe count overflow without wrapping or allocating model arrays.
fn work_overflow() -> XRayError {
    XRayError::InvalidInput("reported sampling work overflows addressable counts".into())
}
