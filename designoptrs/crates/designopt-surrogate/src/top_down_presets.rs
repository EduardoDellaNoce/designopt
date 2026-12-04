//! Top-down model-type presets: one value selects a matched default model and default regional selector.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{
    GaussianProcessSurrogate, LearningWorkflowSelection, NeuralNetworkSurrogate,
    OptimalSamplingOptions, Prediction, PredictionModel, RegionalPoolOptions, RegionalSamplingMode,
    ScheduledRegionalRequest, ScheduledRegionalSelector, SurrogateModel, TrainableModel,
    TrainingData, sample_exploration_optimal_acquisition, sample_exploration_random,
    sample_limit_optimal_acquisition, sample_limit_random,
};
use designopt_core::Result;
use ndarray::{Array2, ArrayView1, ArrayView2};
use rand::RngCore;

/// Family of the default model and the default regional selectors of a top-down run.
///
/// The interface names are `"gaussian"` and `"point-prediction"`, the DesignOptPy `model_type` values.
/// Behavior: [`TopDownModelType`] names one of two model families. [`TopDownModelType::default_model`] returns an
/// unfitted model of that family. [`TopDownModelType::default_selector`] returns the regional selector that matches
/// it. The caller installs one selector in each selector slot of [`crate::ScheduledTopDownStrategy`] and returns the
/// model from the factory of `train_learning_workflow`. A model or selector that the caller supplies replaces only its
/// own default. The presets do not change the schedule: [`crate::ScheduledTopDownStrategy::new`] keeps individual
/// limits on every third round and exploration off, as the DesignOptPy top-down defaults do.
///
/// | Model type | Default model | Limit requests | Exploration requests |
/// | --- | --- | --- | --- |
/// | `gaussian` | `GaussianProcessSurrogate::default()` | `sample_limit_optimal_acquisition`: 10 starts, exploration factor 0.5 | `sample_exploration_optimal_acquisition`: 10 starts, pure uncertainty under the region constraint |
/// | `point-prediction` | `NeuralNetworkSurrogate::cascade_forward(None)` | `sample_limit_random`: random pool, maximin selection | `sample_exploration_random`: random pool, maximin selection |
///
/// A random pool without an explicit size has `min(1_000_000, floor(53_687_091 / (3 d + 8)))` rows for design width `d`
/// ([`crate::default_candidate_count`]).
///
/// Theory: the optimal-acquisition samplers maximize an acquisition that weights the predictive deviation,
/// so they need a model that predicts a deviation. A Gaussian process predicts one. A neural network predicts
/// only a mean. Its random-pool samplers therefore read only predicted means. They draw a random pool and keep the
/// rows whose predicted mean is near a limit (limit requests) or inside the requested region (exploration requests).
/// Among these rows, they pick the row whose nearest training design is farthest away. This rule is maximin selection.
/// Each preset pairs a model with samplers that read only what that model predicts.
///
/// DesignOptPy selects the same pairs with `train_top_down_mapping(model_type=...)` and the same two exact names.
/// The native optimizers and random generators differ from SciPy and NumPy, so seeded runs of the two libraries
/// propose different designs. A preset is a starting choice. It does not certify the accuracy of the trained model.
///
/// The caller installs the preset, so each defining choice stays visible:
///
/// ```
/// use designopt_surrogate::*;
///
/// let model_type = TopDownModelType::PointPrediction;
/// let mut limit = model_type.default_selector();
/// let mut exploration = model_type.default_selector();
/// let mut strategy = ScheduledTopDownStrategy::new(ResponseLimits::broadcast(0.2, 0.6, 1)?);
/// strategy.limit_selector = Some(&mut limit);
/// strategy.exploration_selector = Some(&mut exploration);
/// // This closure is the model factory of `train_learning_workflow`.
/// let factory = || -> Result<TopDownModel> { Ok(model_type.default_model()) };
/// assert!(matches!(factory()?, TopDownModel::PointPrediction(_)));
/// # Ok::<(), DesignOptError>(())
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum TopDownModelType {
    /// Gaussian-process model. Requests optimize the acquisition from sampled starts.
    #[default]
    Gaussian,
    /// Cascade-forward neural network. Requests rank random regional pools by maximin distance.
    PointPrediction,
}

impl TopDownModelType {
    /// Return the exact interface name: `"gaussian"` or `"point-prediction"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gaussian => "gaussian",
            Self::PointPrediction => "point-prediction",
        }
    }

    /// Parse a name under the choice-name rule of `designopt_core::choice_names`, or return `None` for every other string.
    /// Accept `"gaussian"` and `"point-prediction"`. Short forms are not accepted.
    pub fn from_name(name: &str) -> Option<Self> {
        match designopt_core::choice!(name, ["gaussian", "point-prediction"]) {
            Some("gaussian") => Some(Self::Gaussian),
            Some("point-prediction") => Some(Self::PointPrediction),
            _ => None,
        }
    }

    /// Return a new unfitted default model of this family.
    ///
    /// Output: `TopDownModel::Gaussian(GaussianProcessSurrogate::default())` for `Gaussian`, or
    /// `TopDownModel::PointPrediction(NeuralNetworkSurrogate::cascade_forward(None))` for `PointPrediction`.
    /// Each call returns an independent model, so the call can serve as the workflow factory:
    /// `|| Ok(model_type.default_model())`. The model has the default options of its family. Set other options
    /// on the variant before the first fit when the default does not suit the response.
    pub fn default_model(self) -> TopDownModel {
        match self {
            Self::Gaussian => TopDownModel::Gaussian(GaussianProcessSurrogate::default()),
            Self::PointPrediction => {
                TopDownModel::PointPrediction(NeuralNetworkSurrogate::cascade_forward(None))
            }
        }
    }

    /// Return the default regional selector of this family, for one selector slot.
    ///
    /// Output: `TopDownSelector::optimal()` for `Gaussian`, or `TopDownSelector::regional_pool(None)` for
    /// `PointPrediction`. One selector serves both limit and exploration requests, so a caller can install one
    /// value from this call in `ScheduledTopDownStrategy::limit_selector` and another in `exploration_selector`.
    ///
    /// An installed selector owns its sampler settings. The strategy fields `candidate_count`,
    /// `exploration_factor`, `retain_candidates`, and `share_round_pool` configure only the built-in default
    /// selection, so they do not apply to a slot that holds this selector. Set the pool size and the other
    /// settings on the returned value instead.
    pub fn default_selector(self) -> TopDownSelector {
        match self {
            Self::Gaussian => TopDownSelector::optimal(),
            Self::PointPrediction => TopDownSelector::regional_pool(None),
        }
    }
}

/// Default model of a top-down preset, unfitted or fitted.
///
/// Every model trait method forwards to the variant, so each variant keeps its own prediction, fit, update,
/// and mean-equality behavior. The type is `Clone`, so `|model: &TopDownModel| Ok(model.clone())` is a
/// complete snapshot provider for `LearningSnapshotMode::FullModels`.
#[derive(Debug, Clone)]
pub enum TopDownModel {
    /// Gaussian-process regression model of the `gaussian` preset.
    Gaussian(GaussianProcessSurrogate),
    /// Cascade-forward neural network of the `point-prediction` preset.
    PointPrediction(NeuralNetworkSurrogate),
}

impl TopDownModel {
    /// Return the preset family of this model: `Gaussian` or `PointPrediction`.
    pub fn model_type(&self) -> TopDownModelType {
        match self {
            Self::Gaussian(_) => TopDownModelType::Gaussian,
            Self::PointPrediction(_) => TopDownModelType::PointPrediction,
        }
    }

    /// Borrow the variant model. Dynamic dispatch calls the variant's own implementation of each trait method.
    fn variant(&self) -> &dyn SurrogateModel {
        match self {
            Self::Gaussian(model) => model,
            Self::PointPrediction(model) => model,
        }
    }

    /// Borrow the variant model mutably, for fits and updates.
    fn variant_mut(&mut self) -> &mut dyn SurrogateModel {
        match self {
            Self::Gaussian(model) => model,
            Self::PointPrediction(model) => model,
        }
    }
}

impl PredictionModel for TopDownModel {
    /// Forward a prediction in the variant's ordinary uncertainty convention.
    fn predict(&self, samples: ArrayView2<'_, f64>) -> Result<Prediction> {
        self.variant().predict(samples)
    }
    /// Forward a latent prediction. The network has no deviation and keeps its ordinary prediction.
    fn predict_latent(&self, samples: ArrayView2<'_, f64>) -> Result<Prediction> {
        self.variant().predict_latent(samples)
    }
    /// Forward a mean-only prediction, so the Gaussian process skips its variance solves.
    fn predict_mean(&self, samples: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        self.variant().predict_mean(samples)
    }
    /// Forward a selected-output prediction, so only the requested outputs are computed where the variant can.
    fn predict_selected(
        &self,
        samples: ArrayView2<'_, f64>,
        indices: &[usize],
    ) -> Result<Prediction> {
        self.variant().predict_selected(samples, indices)
    }
    /// Forward a selected-output latent prediction.
    fn predict_latent_selected(
        &self,
        samples: ArrayView2<'_, f64>,
        indices: &[usize],
    ) -> Result<Prediction> {
        self.variant().predict_latent_selected(samples, indices)
    }
    /// Forward a selected-output mean-only prediction.
    fn predict_mean_selected(
        &self,
        samples: ArrayView2<'_, f64>,
        indices: &[usize],
    ) -> Result<Array2<f64>> {
        self.variant().predict_mean_selected(samples, indices)
    }
    /// Forward a selected-output latent mean-only prediction.
    fn predict_latent_mean_selected(
        &self,
        samples: ArrayView2<'_, f64>,
        indices: &[usize],
    ) -> Result<Array2<f64>> {
        self.variant()
            .predict_latent_mean_selected(samples, indices)
    }
    /// Forward the mean-equality declaration: true for the Gaussian process, false for the network.
    fn latent_mean_equals_mean(&self) -> bool {
        self.variant().latent_mean_equals_mean()
    }
}

impl TrainableModel for TopDownModel {
    /// Forward an unweighted fit of paired rows to the variant.
    fn fit(&mut self, samples: ArrayView2<'_, f64>, measures: ArrayView2<'_, f64>) -> Result<()> {
        self.variant_mut().fit(samples, measures)
    }
    /// Forward a weighted fit. A variant without weight support rejects supplied weights; none is dropped.
    fn fit_weighted(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        weights: Option<ArrayView1<'_, f64>>,
    ) -> Result<()> {
        self.variant_mut().fit_weighted(samples, measures, weights)
    }
    /// Forward the weight capability of the variant: false for the Gaussian process, true for the network.
    fn supports_sample_weights(&self) -> bool {
        self.variant().supports_sample_weights()
    }
    /// Forward a fit with a quadratic residual weight matrix, and the variant's unsupported-operation error.
    fn fit_generalized(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        weight_matrix: ArrayView2<'_, f64>,
    ) -> Result<()> {
        self.variant_mut()
            .fit_generalized(samples, measures, weight_matrix)
    }
    /// Return the variant's optional fitted predictor count.
    fn n_predictors(&self) -> Option<usize> {
        self.variant().n_predictors()
    }
}

impl SurrogateModel for TopDownModel {
    /// Borrow the accepted training rows of the variant.
    fn training_data(&self) -> Option<&TrainingData> {
        self.variant().training_data()
    }
    /// Forward an append update, so the variant keeps its own refit policy and warm start.
    fn update(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
    ) -> Result<()> {
        self.variant_mut().update(samples, measures)
    }
    /// Forward a weighted append update with one weight per combined row.
    fn update_weighted(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        combined_weights: ArrayView1<'_, f64>,
    ) -> Result<()> {
        self.variant_mut()
            .update_weighted(samples, measures, combined_weights)
    }
    /// Forward the selection carry-over when both models have the same variant. Otherwise do nothing,
    /// because a selection of one family does not describe a model of the other family.
    fn carry_selection_from(&mut self, previous: &Self) {
        match (self, previous) {
            (Self::Gaussian(model), Self::Gaussian(previous)) => {
                model.carry_selection_from(previous);
            }
            (Self::PointPrediction(model), Self::PointPrediction(previous)) => {
                model.carry_selection_from(previous);
            }
            _ => {}
        }
    }
}

/// Default regional selector of a top-down preset. It owns its sampler settings.
///
/// The selector dispatches on the request mode. A limit request calls the limit sampler of the variant, and an
/// exploration request calls its exploration sampler. Each call receives the request's model, box, ledger, and
/// target, the selector's options, no callbacks, and the round's random stream. The sampler result, with its
/// complete diagnostics, becomes the `LearningWorkflowSelection` evidence.
#[derive(Debug, Clone, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum TopDownSelector {
    /// Multistart optimal acquisition. Limit requests call `sample_limit_optimal_acquisition`, and exploration
    /// requests call `sample_exploration_optimal_acquisition`, both with these options.
    /// The exploration sampler always uses pure uncertainty and rejects `exploration_factor: Some(_)`.
    /// A selector that serves exploration requests therefore needs `exploration_factor: None`, which
    /// [`TopDownSelector::optimal`] gives. The limit sampler then uses the factor 0.5.
    Optimal(OptimalSamplingOptions),
    /// Random regional pool with maximin selection. Limit requests call `sample_limit_random`, and exploration
    /// requests call `sample_exploration_random`.
    RegionalPool {
        /// Pool rows per request. `None` uses [`crate::default_candidate_count`] of the design width.
        /// An explicit count must be positive.
        candidate_count: Option<usize>,
        /// Region growth, boundary cutoffs, distance metric, and candidate retention of both samplers.
        options: RegionalPoolOptions,
    },
}

impl TopDownSelector {
    /// Return the `gaussian` preset selector: `Optimal(OptimalSamplingOptions::default())`.
    /// The defaults are 10 trial starts, exploration factor `None` (0.5 for limits, pure uncertainty for
    /// exploration), the native pattern-search optimizer, and no retained candidates.
    pub fn optimal() -> Self {
        Self::Optimal(OptimalSamplingOptions::default())
    }

    /// Return the `point-prediction` preset selector with the default pool options.
    /// Input `candidate_count` is the pool size per request; `None` uses the dimension rule of
    /// [`crate::default_candidate_count`]. A zero count is rejected when a request runs, before any sampling.
    pub fn regional_pool(candidate_count: Option<usize>) -> Self {
        Self::RegionalPool {
            candidate_count,
            options: RegionalPoolOptions::default(),
        }
    }
}

impl ScheduledRegionalSelector for TopDownSelector {
    /// Run the sampler of this variant that matches the request mode and return its result with full evidence.
    /// Sampler validation errors, model errors, and numerical failures propagate unchanged.
    fn select(
        &mut self,
        request: &ScheduledRegionalRequest<'_, '_>,
        rng: &mut dyn RngCore,
    ) -> Result<LearningWorkflowSelection> {
        let (base, target) = (request.base, request.target);
        Ok(match (self, request.mode) {
            (Self::Optimal(options), RegionalSamplingMode::Limit) => {
                sample_limit_optimal_acquisition(base, target, options, None, rng)?.into()
            }
            (Self::Optimal(options), RegionalSamplingMode::Exploration) => {
                sample_exploration_optimal_acquisition(base, target, options, None, rng)?.into()
            }
            (
                Self::RegionalPool {
                    candidate_count,
                    options,
                },
                RegionalSamplingMode::Limit,
            ) => sample_limit_random(base, target, *candidate_count, options, None, rng)?.into(),
            (
                Self::RegionalPool {
                    candidate_count,
                    options,
                },
                RegionalSamplingMode::Exploration,
            ) => sample_exploration_random(base, target, *candidate_count, options, None, rng)?
                .into(),
        })
    }
}
