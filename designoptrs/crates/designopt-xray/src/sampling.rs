//! Projection samplers: the built-in policies, the custom-sampler interface, and its registry.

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

/// A projection sampler that this crate provides. Any other sampler ID names a registered custom sampler.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BuiltinSampler {
    /// Independent uniform draws in the box. The ID is `uniform`.
    Uniform,
    /// Latin hypercube draws that use every equal-width stratum once. The ID is `latin-hypercube`.
    LatinHypercube,
}

impl BuiltinSampler {
    /// Both built-in samplers, in the order that registries list them.
    pub const ALL: [Self; 2] = [Self::Uniform, Self::LatinHypercube];

    /// Return the sampler ID: `uniform` or `latin-hypercube`.
    pub const fn id(self) -> &'static str {
        match self {
            Self::Uniform => "uniform",
            Self::LatinHypercube => "latin-hypercube",
        }
    }

    /// Return the built-in sampler with this ID, or `None` for a custom sampler ID.
    pub fn from_id(id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|sampler| sampler.id() == id)
    }
}

/// The projection sampler of a configuration: its ID, version, and options.
///
/// A sampler changes the samples, so all three fields are numerical inputs. The record names compiled code; it
/// loads none. Default: `uniform`, version `1`, no options.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProjectionSampling {
    /// A built-in ID ([`BuiltinSampler::id`]) or the ID of a registered custom sampler. Not blank.
    pub id: String,
    /// The sampler version, compared exactly. The built-in samplers have version `1`.
    pub version: String,
    /// A JSON object of options. `uniform` takes none. `latin-hypercube` takes `scramble`: true (the default)
    /// draws a random point inside each stratum, false uses the stratum midpoints. A custom sampler defines its own.
    pub options: Value,
}

impl Default for ProjectionSampling {
    fn default() -> Self {
        Self {
            id: BuiltinSampler::Uniform.id().into(),
            version: "1".into(),
            options: serde_json::json!({}),
        }
    }
}

impl ProjectionSampling {
    /// Check the record and the options of a built-in sampler.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a blank ID or version, options that are not a JSON object, a built-in sampler with a
    /// version other than `1`, or built-in options that the sampler does not accept.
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
            match self.builtin() {
                Some(BuiltinSampler::Uniform)
                    if self
                        .options
                        .as_object()
                        .is_some_and(|options| !options.is_empty()) =>
                {
                    return Err(XRayError::InvalidInput(
                        "uniform projection sampling accepts an empty options object".into(),
                    ));
                }
                Some(BuiltinSampler::LatinHypercube) => {
                    let _: LatinProjectionOptions =
                        serde_json::from_value(self.options.clone()).map_err(option_error)?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Return whether the ID names a built-in sampler. Another ID needs a registered custom sampler.
    pub fn is_builtin(&self) -> bool {
        self.builtin().is_some()
    }

    /// Return the built-in sampler that the ID names, or `None` for a custom sampler.
    pub fn builtin(&self) -> Option<BuiltinSampler> {
        BuiltinSampler::from_id(&self.id)
    }
}

/// The options of the built-in Latin hypercube sampler. Every coordinate uses each equal-width stratum exactly once.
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

/// The completed predictor work inside a sampler, for a sampler that calls a predictor (for example a surrogate).
///
/// A sampler that cannot report its work returns `None` instead, never a zero count.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PredictionWork {
    /// The rows that the predictor evaluated.
    pub rows: usize,
    /// The predictor calls.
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

/// One sampler return. The run checks shape, finiteness, and bounds before the model sees a sample.
pub struct SamplingOutcome {
    /// The samples: the requested row count, one column per variable.
    pub samples: Array2<f64>,
    /// The predictor work of this call, or `None` when unknown.
    pub prediction_work: Option<PredictionWork>,
}
impl SamplingOutcome {
    /// Wrap samples whose predictor work is unknown. This does not claim that no predictor ran.
    pub fn untracked(samples: Array2<f64>) -> Self {
        Self {
            samples,
            prediction_work: None,
        }
    }
}

/// The sampler work of one projection run, separate from the model evaluations.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SamplingDiagnostics {
    /// The sampler calls that returned.
    pub calls: usize,
    /// The rows that the calls returned.
    pub returned_rows: usize,
    /// The sum of the predictor work, or `None` when some call did not report it.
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

/// A projection sampler: draw the samples of one pair inside its sampling box.
///
/// The sampling box of a pair spans the design space in the two shown coordinates and the box in every hidden
/// coordinate. A fixed coordinate (zero box width) must keep its exact value. The run draws the samples of a pair
/// before its first model call and rejects a return with the wrong shape, a nonfinite value, or a design outside the
/// sampling box. The random generator is stream 0 of the run seed, so a deterministic sampler replays its draws.
///
/// A sampler changes the evidence, so its ID, version, options, and declared inputs are numerical inputs. A long
/// custom sampler should call [`JobControl::check`]; X-Ray cannot interrupt it. A closure
/// `FnMut(&DesignBox, usize, &mut dyn RngCore, &ProjectionSampling, &JobControl) -> Result<Array2<f64>>` is also
/// a sampler, with unknown predictor work.
pub trait ProjectionSampler {
    /// Return exactly `count` rows and `bounds.dimension()` columns inside `bounds`.
    ///
    /// # Errors
    ///
    /// Any sampler failure, and the errors of `control`. The run stops and commits no result.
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
    /// Call the closure. The predictor work stays unknown.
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

/// The built-in samplers ([`BuiltinSampler`]). They call no predictor, so they report zero predictor work.
pub struct BuiltinProjectionSampler;
impl ProjectionSampler for BuiltinProjectionSampler {
    /// Draw `count` samples with the built-in sampler that `configuration` names.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for invalid options or a custom sampler ID, and the errors of `control`.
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
        let samples = match configuration.builtin() {
            Some(BuiltinSampler::Uniform) => sample_box(bounds, count, &mut rng)?,
            Some(BuiltinSampler::LatinHypercube) => {
                let selected: LatinProjectionOptions =
                    serde_json::from_value(configuration.options.clone()).map_err(option_error)?;
                let options = LatinHypercubeOptions {
                    scramble: selected.scramble,
                    optimization: Some(LatinOptimization::None),
                    ..Default::default()
                };
                sample_latin_hypercube_with_options(bounds, count, &mut rng, &options)?.samples
            }
            None => {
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

/// A factory of independent custom sampler instances, one per job.
pub type SamplerFactory =
    Arc<dyn Fn(&ProjectionSampling) -> Result<Box<dyn ProjectionSampler + Send>> + Send + Sync>;

/// A factory that builds an independent custom sampler from its options and a frozen input declaration.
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

/// A registry of custom projection samplers by ID and version. The built-in IDs are reserved.
#[derive(Clone, Default)]
pub struct ProjectionSamplerRegistry {
    entries: BTreeMap<String, SamplerEntry>,
}
impl ProjectionSamplerRegistry {
    /// Register a factory of independent sampler instances under `id` and `version`.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a blank ID or version, a built-in ID, or an ID that is already registered.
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
            || BuiltinSampler::from_id(&id).is_some()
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
    /// Register a live input observer and a factory that builds a sampler from a frozen declaration.
    ///
    /// # Errors
    ///
    /// As [`register`](Self::register), and the errors of one call of `inputs` and of
    /// [`InputSnapshot::validate`].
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
            || BuiltinSampler::from_id(&id).is_some()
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
    /// Attach the input observer of the selected custom sampler to `domain`.
    ///
    /// A built-in sampler removes any sampler observer. A plain entry keeps a live observer that the caller
    /// attached and removes an imported record.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for an unregistered custom ID or a version mismatch, and the errors of the observer.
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
    /// Return the sampler IDs and versions, the built-in samplers included, sorted by ID.
    pub fn policies(&self) -> Vec<(&str, &str)> {
        let mut policies: Vec<(&str, &str)> = BuiltinSampler::ALL
            .into_iter()
            .map(|sampler| (sampler.id(), "1"))
            .collect();
        policies.extend(
            self.entries
                .iter()
                .map(|(id, entry)| (id.as_str(), entry.version.as_str())),
        );
        policies.sort_unstable();
        policies
    }
    /// Build the sampler that `configuration` names. An input-aware entry builds it from the current inputs.
    ///
    /// # Errors
    ///
    /// The errors of [`ProjectionSampling::validate`], `InvalidInput` for an unregistered ID or a version mismatch,
    /// and the errors of the input observer and of the factory.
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
    /// Build the sampler of `domain` from the inputs that the domain holds, frozen or live.
    ///
    /// # Errors
    ///
    /// As [`create`](Self::create), and `InvalidInput` for an input-aware entry without bound inputs.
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
