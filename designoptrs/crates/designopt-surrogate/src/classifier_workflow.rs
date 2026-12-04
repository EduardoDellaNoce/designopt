//! Native classifier learning through the shared scientific runner and full physical-channel facade.
//!
//! Boolean labels become exact zero/one numerical training targets for orchestration only.
//! Classifier decisions remain signed margins. They are neither physical response means nor calibrated error probabilities.
//!
//! Behavior: `train_classifier_workflow` labels the selected physical channel with inclusive response limits
//! and fits a [`TrainableClassifier`] on the Boolean labels; raw responses stay in the mapping result.
//! [`ClassifierWorkflowModel`] wraps the classifier for the shared runner. Its prediction column holds signed
//! decisions, and its predictive standard deviation is unavailable. [`ClassifierBoundaryStrategy`] predicts
//! a full candidate pool and proposes the novel rows with the smallest absolute decision margin.
//!
//! Theory: the smallest margin marks the candidates nearest the learned boundary, where a new label best
//! locates that boundary. A resumed classifier carries the [`ClassificationPredicate`] (channel and limits) that produced its
//! labels; a mismatched predicate fails before any sampling, because labels from other limits would mix two
//! different sets. Snapshot providers must copy every mutable state that later fits could change; external
//! callback effects and completed physical work cannot be rolled back.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::protocol::validate_query;
use crate::validation::validate_prediction_width;
use crate::{
    BoxSamplingFunction, CandidateRequest, CandidateSelection, ClassificationPredicate,
    ClassificationPrediction, ClassifierModel, LearningEvaluation, LearningMeasureSelector,
    LearningResponseChoice, LearningWorkflowOptions, LearningWorkflowSelection,
    LearningWorkflowStrategy, MappingLearningCallbacks, MappingLearningInitialization,
    MappingLearningResult, Prediction, PredictionModel, ResponseLimits, SurrogateModel,
    TrainableClassifier, TrainableModel, TrainingData, classify_designs, novel_rows,
    train_mapping_workflow, uniform_design_box_sampler,
};
use designopt_core::{DesignBox, DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use rand::RngCore;

/// A classifier plus its exact retained labels. This adapter gives the response runner finite targets and decision queries.
pub struct ClassifierWorkflowModel<M> {
    model: M,
    data: Option<TrainingData>,
    predicate: Option<ClassificationPredicate>,
}

impl<M> ClassifierWorkflowModel<M> {
    /// Wrap an unfitted classifier. A later workflow fit records accepted labels and their optional sample weights.
    pub fn new(model: M) -> Self {
        Self {
            model,
            data: None,
            predicate: None,
        }
    }
    /// Borrow the actual native classifier, including its one-class/two-class and numerical fit diagnostics.
    pub fn classifier(&self) -> &M {
        &self.model
    }
    /// Return the actual classifier without copying it. Retained orchestration data is released.
    pub fn into_classifier(self) -> M {
        self.model
    }
    /// Return an owned Boolean label vector, or None before successful fitting.
    pub fn labels(&self) -> Option<Array1<bool>> {
        self.data
            .as_ref()
            .map(|data| data.measures.column(0).mapv(|value| value == 1.0))
    }
    /// Borrow the labeling rule, or None when no workflow or resumed-label provenance was supplied.
    pub fn predicate(&self) -> Option<&ClassificationPredicate> {
        self.predicate.as_ref()
    }
    /// Copy a complete model checkpoint through an explicit independent classifier provider. No generic Clone bound is required.
    /// Known finite label arrays and weights are copied separately from the provider's classifier state.
    pub fn snapshot_with(&self, provider: &mut impl FnMut(&M) -> Result<M>) -> Result<Self> {
        Ok(Self {
            model: provider(&self.model)?,
            data: self.data.clone(),
            predicate: self.predicate.clone(),
        })
    }
    /// Reuse a fitted classifier with supplied finite historical designs and exact Boolean labels, without fitting it again.
    /// Historical rows may lie outside the current proposal domain. The caller owns consistency with the classifier's fitted state.
    pub fn from_fitted(
        model: M,
        samples: ArrayView2<'_, f64>,
        labels: ArrayView1<'_, bool>,
        predicate: ClassificationPredicate,
    ) -> Result<Self> {
        validate_query(samples, samples.ncols())?;
        if samples.nrows() != labels.len() {
            return Err(DesignOptError::InvalidInput(
                "resumed classifier labels must align with historical designs".into(),
            ));
        }
        let measures =
            Array2::from_shape_fn(
                (samples.nrows(), 1),
                |(row, _)| if labels[row] { 1.0 } else { 0.0 },
            );
        Ok(Self {
            model,
            data: Some(TrainingData::from_arrays(samples, measures.view(), None)?),
            predicate: Some(predicate),
        })
    }
}

impl<M: TrainableClassifier> ClassifierModel for ClassifierWorkflowModel<M> {
    /// Return actual signed decisions and optional classifier probabilities for finite fitted-width rows.
    fn classify(&self, samples: ArrayView2<'_, f64>) -> Result<ClassificationPrediction> {
        let data = self.data.as_ref().ok_or_else(crate::protocol::unfitted)?;
        validate_query(samples, data.samples.ncols())?;
        let prediction = self.model.classify(samples)?;
        if prediction.labels.len() != samples.nrows()
            || prediction.decision.len() != samples.nrows()
            || !prediction.decision.iter().all(|v| v.is_finite())
            || prediction.probability_true.as_ref().is_some_and(|values| {
                values.len() != samples.nrows()
                    || !values
                        .iter()
                        .all(|v| v.is_finite() && (0.0..=1.0).contains(v))
            })
        {
            return Err(DesignOptError::Numerical("classifier workflow predictions require aligned finite decisions and valid optional probabilities".into()));
        }
        Ok(prediction)
    }
}

impl<M: TrainableClassifier> PredictionModel for ClassifierWorkflowModel<M> {
    /// Expose one column of signed decision margins to native candidate strategies. Predictive standard deviation is unavailable.
    fn predict(&self, samples: ArrayView2<'_, f64>) -> Result<Prediction> {
        let predicted = self.classify(samples)?;
        Prediction::new(predicted.decision.insert_axis(Axis(1)), None, None)
    }
}

impl<M: TrainableClassifier> TrainableModel for ClassifierWorkflowModel<M> {
    /// Fit finite paired exact zero/one targets as Boolean classifier labels. Commit retained data after the classifier accepts the fit.
    fn fit(&mut self, x: ArrayView2<'_, f64>, y: ArrayView2<'_, f64>) -> Result<()> {
        self.fit_weighted(x, y, None)
    }
    /// Fit accepted labels with explicit nonnegative sample weights, preserving the paired finite-row mask.
    fn fit_weighted(
        &mut self,
        x: ArrayView2<'_, f64>,
        y: ArrayView2<'_, f64>,
        weights: Option<ArrayView1<'_, f64>>,
    ) -> Result<()> {
        let data = TrainingData::from_arrays(x, y, weights)?;
        if data.measures.ncols() != 1 || !data.measures.iter().all(|&v| v == 0.0 || v == 1.0) {
            return Err(DesignOptError::InvalidInput(
                "classifier workflow targets must be one exact zero/one label per design".into(),
            ));
        }
        let labels = data.measures.column(0).mapv(|value| value == 1.0);
        self.model.fit_labels(
            data.samples.view(),
            labels.view(),
            data.sample_weights.as_ref().map(|weights| weights.view()),
        )?;
        self.data = Some(data);
        Ok(())
    }
    /// Return true: `fit_weighted` applies supplied observation weights.
    fn supports_sample_weights(&self) -> bool {
        true
    }
}

impl<M: TrainableClassifier> SurrogateModel for ClassifierWorkflowModel<M> {
    /// Borrow finite designs and exact zero/one labels. Physical response channels remain in the mapping result.
    fn training_data(&self) -> Option<&TrainingData> {
        self.data.as_ref()
    }
}

/// Classifier boundary-pool controls. The bounded retry rule is fixed and full candidate evidence is retained.
#[derive(Debug, Clone, serde::Serialize)]
pub struct ClassifierBoundaryOptions {
    /// Positive first-pool size. Default 1000. A pool without novel rows triggers one retry of
    /// [`classifier_retry_count`] rows.
    pub candidate_count: usize,
    pub retain_candidates: bool,
}

impl Default for ClassifierBoundaryOptions {
    /// Use 1000 candidates and one 10000-row retry when the first pool has no novel design.
    fn default() -> Self {
        Self {
            candidate_count: 1000,
            retain_candidates: true,
        }
    }
}

/// Actual candidate work and optional aligned signed decisions. Selection uses absolute margin, not probability.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct ClassifierBoundaryDiagnostics {
    pub candidate_pools: usize,
    pub proposed_rows: usize,
    pub novel_rows: usize,
    pub skipped_known_rows: usize,
    pub predictor_calls: usize,
    pub predictor_rows: usize,
    pub used_retry: bool,
    pub proposals: Option<Array2<f64>>,
    pub candidates: Option<Array2<f64>>,
    pub signed_decisions: Option<Array1<f64>>,
    /// Signed decisions for every row of the retained proposal pool, before novelty filtering.
    pub proposal_decisions: Option<Array1<f64>>,
}

/// Boundary learning with a mutable bounded sampler. One-class classifiers can bootstrap before both labels are observed.
pub struct ClassifierBoundaryStrategy<'a> {
    pub options: ClassifierBoundaryOptions,
    pub sampler: Option<&'a mut dyn BoxSamplingFunction>,
    pub last_diagnostics: ClassifierBoundaryDiagnostics,
}

impl Default for ClassifierBoundaryStrategy<'_> {
    /// Use the source pool/retry defaults and the core uniform sampler.
    fn default() -> Self {
        Self {
            options: ClassifierBoundaryOptions::default(),
            sampler: None,
            last_diagnostics: ClassifierBoundaryDiagnostics::default(),
        }
    }
}

impl LearningWorkflowStrategy for ClassifierBoundaryStrategy<'_> {
    type RoundState = ClassifierBoundaryDiagnostics;
    /// Validate counts and reserve the enlarged retry count without integer overflow before candidate work.
    fn validate(&self, outputs: usize) -> Result<()> {
        if outputs != 1 || self.options.candidate_count == 0 {
            return Err(DesignOptError::InvalidInput("classifier boundary learning requires one label output and positive representable pool/retry counts".into()));
        }
        Ok(())
    }
    /// Copy only bounded numeric sampling evidence into the workflow record. The classifier is not cloned.
    fn snapshot_state(&self) -> Self::RoundState {
        self.last_diagnostics.clone()
    }
    /// Predict and validate each full pool, then rank novel candidates by smallest absolute signed margin.
    /// An all-known first pool triggers one bounded retry. Both pools contribute their actual prediction work.
    fn propose(
        &mut self,
        request: &CandidateRequest<'_>,
        _iteration: usize,
        rng: &mut dyn RngCore,
    ) -> Result<Vec<LearningWorkflowSelection>> {
        self.validate(1)?;
        let mut evidence = ClassifierBoundaryDiagnostics::default();
        let mut candidates = Array2::zeros((0, request.bounds.dimension()));
        let mut decisions = Array1::zeros(0);
        for count in [
            self.options.candidate_count,
            classifier_retry_count(self.options.candidate_count, request.bounds.dimension())?,
        ] {
            let pool = if let Some(sampler) = &mut self.sampler {
                sampler.sample(request.bounds, count, rng)?
            } else {
                uniform_design_box_sampler(request.bounds, count, rng)?
            };
            crate::regional_pool::validate_sampled_pool(pool.view(), request.bounds, count)?;
            evidence.candidate_pools += 1;
            evidence.proposed_rows += pool.nrows();
            let prediction = request.model.predict(pool.view())?;
            validate_prediction_width(&prediction, pool.nrows(), 1)?;
            evidence.predictor_calls += 1;
            evidence.predictor_rows += pool.nrows();
            let rows = novel_rows(
                pool.view(),
                request.evaluation_ledger,
                request.allow_repeated_evaluations,
            )?;
            evidence.skipped_known_rows += pool.nrows() - rows.len();
            candidates = pool.select(Axis(0), &rows);
            decisions = prediction.mean.column(0).select(Axis(0), &rows);
            evidence.proposal_decisions = self
                .options
                .retain_candidates
                .then(|| prediction.mean.column(0).to_owned());
            evidence.proposals = self.options.retain_candidates.then_some(pool);
            if candidates.nrows() > 0 {
                break;
            }
        }
        let mut order: Vec<usize> = (0..candidates.nrows()).collect();
        order.sort_by(|&left, &right| decisions[left].abs().total_cmp(&decisions[right].abs()));
        order.truncate(request.requested_count);
        let selection = CandidateSelection {
            designs: candidates.select(Axis(0), &order),
            acquisition: Some(decisions.select(Axis(0), &order).mapv(|value| -value.abs())),
            candidates: None,
            candidate_acquisition: None,
            optimizer_result: None,
            used_region_fallback: None,
        };
        evidence.novel_rows = candidates.nrows();
        evidence.used_retry = evidence.candidate_pools == 2;
        evidence.candidates = self.options.retain_candidates.then_some(candidates);
        evidence.signed_decisions = self.options.retain_candidates.then_some(decisions);
        self.last_diagnostics = evidence;
        Ok(vec![selection.into()])
    }
}

/// Train a native classifier with full physical-channel history, typed metadata, custom sampling, and all shared snapshot policies.
/// Physical responses may contain signed infinity, but not NaN. Inclusive limits convert the selected channel into Boolean labels.
/// The factory creates actual classifiers; callbacks operate on `ClassifierWorkflowModel` to keep labels and classifier state aligned.
/// Reuse a fitted classifier through `ClassifierWorkflowModel::from_fitted` and the mapping Model initialization route.
/// Classifier rounds retain empty requests and stop after the first exhausted retry. Fresh fits are the default.
/// Progress records: the run writes the records of [`crate::train_learning_workflow`] through
/// [`train_mapping_workflow`] (target `designopt_surrogate::learning_controls`).
#[allow(clippy::too_many_arguments)] // Physical labeling remains distinct from scientific work controls and model collaborators.
pub fn train_classifier_workflow<'a, M, F, E, P, D>(
    mut factory: F,
    evaluate: E,
    bounds: &DesignBox,
    limits: &ResponseLimits,
    initialization: MappingLearningInitialization<ClassifierWorkflowModel<M>, D>,
    strategy: &mut ClassifierBoundaryStrategy<'_>,
    options: &LearningWorkflowOptions,
    callbacks: MappingLearningCallbacks<
        'a,
        ClassifierWorkflowModel<M>,
        P,
        ClassifierBoundaryDiagnostics,
        D,
    >,
    choice: LearningResponseChoice,
    rng: &mut dyn RngCore,
) -> Result<MappingLearningResult<ClassifierWorkflowModel<M>, P, ClassifierBoundaryDiagnostics, D>>
where
    M: TrainableClassifier,
    F: FnMut() -> Result<M>,
    E: FnMut(ArrayView2<'_, f64>) -> Result<LearningEvaluation<D>>,
{
    limits.validate(limits.lower.len())?;
    strategy.validate(1)?;
    let predicate =
        ClassificationPredicate::new(choice, limits.lower.clone(), limits.upper.clone())?;
    if let MappingLearningInitialization::Model(model) = &initialization
        && !model
            .predicate()
            .is_some_and(|previous| previous.matches(&predicate))
    {
        return Err(DesignOptError::InvalidInput(
            "resumed classifier requires a matching labeling predicate".into(),
        ));
    }
    let mut selected_channel = choice;
    let mut classifier_options = options.clone();
    classifier_options.retain_empty_rounds = true;
    classifier_options.stop_without_progress = true;
    let mut labels = |evaluation: &LearningEvaluation<D>| -> Result<Array2<f64>> {
        let physical = selected_channel.select(evaluation)?;
        let labels = classify_designs(physical.view(), limits)?;
        Ok(labels
            .mapv(|label| if label { 1.0 } else { 0.0 })
            .insert_axis(Axis(1)))
    };
    let mut result = train_mapping_workflow(
        || {
            factory().map(|model| {
                let mut wrapped = ClassifierWorkflowModel::new(model);
                wrapped.predicate = Some(predicate.clone());
                wrapped
            })
        },
        evaluate,
        bounds,
        initialization,
        strategy,
        &classifier_options,
        callbacks,
        &mut labels,
        rng,
    )?;
    result.predicate = Some(predicate);
    Ok(result)
}

/// Return the one retry-pool size for positive candidate count and design width.
/// Tenfold growth is capped at two million rows and an estimated 512 MiB, but never below the first pool.
pub fn classifier_retry_count(candidate_count: usize, dimension: usize) -> Result<usize> {
    if candidate_count == 0 || dimension == 0 {
        return Err(DesignOptError::InvalidInput(
            "classifier retry needs positive count and design width".into(),
        ));
    }
    let denominator = dimension
        .checked_mul(3)
        .and_then(|value| value.checked_add(8));
    let memory_count = denominator.map_or(0, |value| 67_108_864 / value);
    Ok(candidate_count.max(
        candidate_count
            .saturating_mul(10)
            .min(2_000_000)
            .min(memory_count),
    ))
}
