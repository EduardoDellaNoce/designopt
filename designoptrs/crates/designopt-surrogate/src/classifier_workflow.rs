//! Classifier learning on the configurable learning loop: [`train_classifier_workflow`].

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

/// A classifier with its training labels, adapted to the response model traits of the learning loop.
///
/// The learning loop fits response models, so this adapter stores each label as an exact target of 0 or 1. Its
/// [`PredictionModel::predict`] returns one column of decision scores and no standard deviation. A decision score
/// is a signed margin, not a response mean or a calibrated error probability.
pub struct ClassifierWorkflowModel<M> {
    model: M,
    data: Option<TrainingData>,
    predicate: Option<ClassificationPredicate>,
}

impl<M> ClassifierWorkflowModel<M> {
    /// Wrap an unfitted classifier. Each later fit stores the accepted labels and their optional weights.
    pub fn new(model: M) -> Self {
        Self {
            model,
            data: None,
            predicate: None,
        }
    }
    /// Borrow the classifier, with its fit diagnostics.
    pub fn classifier(&self) -> &M {
        &self.model
    }
    /// Return the classifier without a copy. The stored labels are dropped.
    pub fn into_classifier(self) -> M {
        self.model
    }
    /// Return a copy of the training labels, or `None` before the first successful fit.
    pub fn labels(&self) -> Option<Array1<bool>> {
        self.data
            .as_ref()
            .map(|data| data.measures.column(0).mapv(|value| value == 1.0))
    }
    /// Borrow the predicate that produced the labels, or `None` if no workflow or resumed model supplied one.
    pub fn predicate(&self) -> Option<&ClassificationPredicate> {
        self.predicate.as_ref()
    }
    /// Copy the model: `provider` copies the classifier, and this method copies the labels, weights, and predicate.
    ///
    /// `provider` must return an independent copy of every state that a later fit can change. This method needs
    /// no `Clone` bound on `M`.
    ///
    /// # Errors
    ///
    /// An error of `provider`, unchanged.
    pub fn snapshot_with(&self, provider: &mut impl FnMut(&M) -> Result<M>) -> Result<Self> {
        Ok(Self {
            model: provider(&self.model)?,
            data: self.data.clone(),
            predicate: self.predicate.clone(),
        })
    }
    /// Wrap an already fitted classifier with its training designs and labels, without a new fit.
    ///
    /// The designs can lie outside the current design box. The caller must make sure that `samples` and `labels`
    /// are the data that `model` was fitted to.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] if a design is not finite, or if `labels` does not match the row count.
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
    /// Classify with the wrapped classifier and check its output.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] before the first fit or for an invalid query.
    /// [`DesignOptError::Numerical`] if the output is misaligned, a score is not finite, or a probability is
    /// outside `[0, 1]`.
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
    /// Return one column of decision scores as the mean, and no standard deviation.
    fn predict(&self, samples: ArrayView2<'_, f64>) -> Result<Prediction> {
        let predicted = self.classify(samples)?;
        Prediction::new(predicted.decision.insert_axis(Axis(1)), None, None)
    }
}

impl<M: TrainableClassifier> TrainableModel for ClassifierWorkflowModel<M> {
    /// Fit targets of exactly 0 or 1 as labels. Call [`TrainableModel::fit_weighted`] without weights.
    fn fit(&mut self, x: ArrayView2<'_, f64>, y: ArrayView2<'_, f64>) -> Result<()> {
        self.fit_weighted(x, y, None)
    }
    /// Fit targets of exactly 0 or 1 as labels, with optional nonnegative weights.
    ///
    /// Rows with nonfinite values are dropped. The stored labels change only after the classifier accepts the fit.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] if `y` has more than one column or a target other than 0 or 1, or for
    /// invalid weights. Errors of the classifier fit are returned unchanged.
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
    /// Borrow the training designs and the labels as targets of 0 or 1. The responses stay in the mapping result.
    fn training_data(&self) -> Option<&TrainingData> {
        self.data.as_ref()
    }
}

/// Options of [`ClassifierBoundaryStrategy`].
#[derive(Debug, Clone, serde::Serialize)]
pub struct ClassifierBoundaryOptions {
    /// Number of candidates in the first pool of each round, at least 1. Default: `1000`.
    /// A pool without new rows triggers one retry pool of [`classifier_retry_count`] rows.
    ///
    /// A larger pool finds candidates closer to the boundary, at a higher prediction cost.
    pub candidate_count: usize,
    /// Keep the pools and their decision scores in [`ClassifierBoundaryDiagnostics`]. Default: `true`.
    pub retain_candidates: bool,
}

impl Default for ClassifierBoundaryOptions {
    /// Return the defaults that the field docs state.
    fn default() -> Self {
        Self {
            candidate_count: 1000,
            retain_candidates: true,
        }
    }
}

/// Diagnostics of one proposal round of [`ClassifierBoundaryStrategy`].
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct ClassifierBoundaryDiagnostics {
    /// Pools drawn: 1, or 2 with the retry pool.
    pub candidate_pools: usize,
    /// Rows drawn over all pools.
    pub proposed_rows: usize,
    /// New rows in the last pool.
    pub novel_rows: usize,
    /// Rows dropped over all pools because they were already evaluated.
    pub skipped_known_rows: usize,
    /// Prediction calls (actual invocations).
    pub predictor_calls: usize,
    /// Rows predicted.
    pub predictor_rows: usize,
    /// True when the first pool held no new row and the retry pool was drawn.
    pub used_retry: bool,
    /// Last pool, before the novelty filter. `None` unless `retain_candidates` is set.
    pub proposals: Option<Array2<f64>>,
    /// New rows of the last pool. `None` unless `retain_candidates` is set.
    pub candidates: Option<Array2<f64>>,
    /// Decision score of each row of `candidates`. `None` unless `retain_candidates` is set.
    pub signed_decisions: Option<Array1<f64>>,
    /// Decision score of each row of `proposals`, before the novelty filter. `None` unless `retain_candidates`
    /// is set.
    pub proposal_decisions: Option<Array1<f64>>,
}

/// Learning strategy that proposes the new candidates nearest to the predicted decision boundary.
///
/// Each round samples a candidate pool, predicts its decision scores, drops the rows already evaluated, and
/// proposes the rows with the smallest absolute decision score. If the first pool holds no new row, one larger
/// retry pool follows. The proposal acquisition is the negative absolute decision score. A one-class classifier
/// can start the run before both labels exist.
pub struct ClassifierBoundaryStrategy<'a> {
    /// Options. Default: [`ClassifierBoundaryOptions::default`].
    pub options: ClassifierBoundaryOptions,
    /// Pool sampler. `None` selects [`uniform_design_box_sampler`].
    pub sampler: Option<&'a mut dyn BoxSamplingFunction>,
    /// Diagnostics of the last round.
    pub last_diagnostics: ClassifierBoundaryDiagnostics,
}

impl Default for ClassifierBoundaryStrategy<'_> {
    /// Use the default options and the uniform sampler.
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
    /// Require exactly one label output and a positive pool size, before any candidate work.
    fn validate(&self, outputs: usize) -> Result<()> {
        if outputs != 1 || self.options.candidate_count == 0 {
            return Err(DesignOptError::InvalidInput("classifier boundary learning requires one label output and positive representable pool/retry counts".into()));
        }
        Ok(())
    }
    /// Copy the diagnostics of the last round into the round record. The classifier is not cloned.
    fn snapshot_state(&self) -> Self::RoundState {
        self.last_diagnostics.clone()
    }
    /// Propose up to the requested count of new candidates nearest to the boundary, as
    /// [`ClassifierBoundaryStrategy`] describes. Both pools count toward the prediction work.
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

/// Train a classifier by boundary-focused active learning on the configurable learning loop.
///
/// The run labels the response channel `choice` with the inclusive `limits` ([`classify_designs`]) and fits a
/// classifier from `factory` on the labels. The raw responses, which can contain infinity but not NaN, stay in
/// the mapping result. A new label near the predicted boundary locates the boundary best, so
/// [`ClassifierBoundaryStrategy`] proposes the candidates with the smallest absolute decision score. Callbacks
/// receive the [`ClassifierWorkflowModel`] wrapper, which keeps labels and classifier aligned.
///
/// The run keeps empty rounds and stops after the first round without a new candidate, whatever `options`
/// say. To continue from a fitted classifier, wrap it with [`ClassifierWorkflowModel::from_fitted`] and pass
/// it as [`MappingLearningInitialization::Model`]. Its [`ClassificationPredicate`] must match `choice` and
/// `limits`, because labels from other limits would mix two different sets. A snapshot provider must copy
/// every state that a later fit can change; callback side effects and completed evaluations cannot be undone.
/// The run writes the progress records of [`train_mapping_workflow`].
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`] if `limits` or the strategy options are invalid, or if a resumed model has
/// no matching predicate; this check runs before any sampling. Other errors are those of
/// [`train_mapping_workflow`].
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

/// Return the size of the one retry pool: ten times `candidate_count`, capped at two million rows and at an
/// estimated 512 MiB of pool memory, but never below `candidate_count`.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`] if `candidate_count` or `dimension` is zero.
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
