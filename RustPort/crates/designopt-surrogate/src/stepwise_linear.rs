//! Independent sequential selection of raw linear predictors for each output.
//!
//! Compare candidate feature sets by mean held-out R-squared, then refit selected features on all accepted rows.
//! Forward selection adds one feature. Backward selection removes one feature. Greedy selection need not find the best subset.

use crate::gaussian_process::{location_scale, transform};
use crate::linalg::{array, least_squares};
use crate::protocol::{unfitted, validate_query};
use crate::{Prediction, PredictionModel, SurrogateModel, TrainableModel, TrainingData};
use designopt_core::{DesignOptError, Result};
use nalgebra::DMatrix;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use rand::{SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;
use std::time::Instant;

/// Number of raw features retained. `Auto` keeps half unless a score tolerance enables adaptive stopping.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StepwiseFeatureCount {
    Auto,
    Count(usize),
    Fraction(f64),
}

/// Greedy feature-search direction. Backward selection starts with every raw feature.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum StepwiseDirection {
    Forward,
    Backward,
}

/// Independent linear feature-selection settings. Standard linear and polynomial defaults remain unchanged.
#[derive(Debug, Clone)]
pub struct StepwiseLinearOptions {
    pub number_features: StepwiseFeatureCount,
    pub direction: StepwiseDirection,
    /// Used only by `Auto`. Stop before a move whose mean validation R-squared gain is below this value.
    /// Forward tolerance must be positive. Backward tolerance may be negative to permit a small score loss.
    pub tolerance: Option<f64>,
    pub folds: usize,
    pub shuffle: bool,
    pub seed: u64,
    pub standardize: bool,
    /// Maximum accepted moves per output. A budget stop can return fewer forward or more backward features than requested.
    pub maximum_iterations: usize,
    /// Total least-squares fits across outputs, including all fold fits and final refits.
    pub maximum_model_fits: usize,
    pub retain_history: bool,
}

impl Default for StepwiseLinearOptions {
    fn default() -> Self {
        Self {
            number_features: StepwiseFeatureCount::Auto,
            direction: StepwiseDirection::Forward,
            tolerance: None,
            folds: 5,
            shuffle: false,
            seed: 0,
            standardize: true,
            maximum_iterations: 100,
            maximum_model_fits: 10_000,
            retain_history: false,
        }
    }
}

/// Why one output's feature search stopped. Budget stops preserve a usable fit and remain explicit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum StepwiseTermination {
    AllFeaturesRequested,
    TargetReached,
    ScoreTolerance,
    IterationLimit,
    FitBudget,
    NoValidCandidates,
}

/// Evidence from one candidate subset. A numerical failure excludes this candidate without hiding its reason.
#[derive(Debug, Clone, serde::Serialize)]
pub struct StepwiseTrial {
    pub iteration: usize,
    pub changed_feature: usize,
    pub selected_features: Vec<usize>,
    pub mean_validation_r_squared: Option<f64>,
    pub numerical_failure: Option<String>,
    pub accepted: bool,
}

/// Selection evidence for one scalar output. Feature indices refer to original input columns.
#[derive(Debug, Clone, serde::Serialize)]
pub struct StepwiseOutputDiagnostics {
    pub selected_features: Vec<usize>,
    pub termination: StepwiseTermination,
    pub accepted_moves: usize,
    pub candidate_evaluations: usize,
    pub numerical_failures: usize,
    pub selected_validation_r_squared: Option<f64>,
    pub history: Option<Vec<StepwiseTrial>>,
}

/// Actual work counts from the last successful complete fit. Every scalar output receives a final all-data refit.
#[derive(Debug, Clone, serde::Serialize)]
pub struct StepwiseLinearDiagnostics {
    pub accepted_rows: usize,
    pub discarded_rows: usize,
    pub fold_fits: usize,
    pub final_fits: usize,
    pub validation_prediction_rows: usize,
    pub outputs: Vec<StepwiseOutputDiagnostics>,
    pub elapsed_seconds: f64,
}

#[derive(Debug, Clone)]
struct StepwiseFit {
    selected: Vec<usize>,
    coefficients: Array2<f64>,
}

/// Native per-output raw-feature selection followed by ordinary minimum-norm linear least squares.
/// Responses share fold membership but can select different features. Predictive uncertainty is unavailable.
/// The default criterion matches scikit-learn linear-regression selection: unweighted mean of fold R-squared scores.
/// Nonnegative sample weights are a native extension. They affect both fitting and each fold's R-squared score.
#[derive(Debug, Clone, Default)]
pub struct StepwiseLinearSurrogate {
    pub options: StepwiseLinearOptions,
    data: Option<TrainingData>,
    fitted: Vec<StepwiseFit>,
    x_mean: Array1<f64>,
    x_scale: Array1<f64>,
    pub diagnostics: Option<StepwiseLinearDiagnostics>,
}

impl StepwiseLinearSurrogate {
    /// Construct an unfitted selector. Validate numerical settings and data at fitting.
    pub fn new(options: StepwiseLinearOptions) -> Self {
        Self {
            options,
            ..Default::default()
        }
    }

    /// Return original selected input-column indices for one fitted output, or `None` before fitting or outside output range.
    pub fn selected_features(&self, output: usize) -> Option<&[usize]> {
        self.fitted.get(output).map(|fit| fit.selected.as_slice())
    }
}

impl PredictionModel for StepwiseLinearSurrogate {
    /// Predict finite rows with each output's last successfully fitted selected features. Reject arithmetic overflow.
    fn predict(&self, samples: ArrayView2<'_, f64>) -> Result<Prediction> {
        let data = self.data.as_ref().ok_or_else(unfitted)?;
        validate_query(samples, data.samples.ncols())?;
        let x = transform(samples, &self.x_mean, &self.x_scale)?;
        let mut means = Array2::zeros((x.nrows(), self.fitted.len()));
        for (output, fit) in self.fitted.iter().enumerate() {
            means.column_mut(output).assign(
                &features(x.view(), &fit.selected)
                    .dot(&fit.coefficients)
                    .column(0),
            );
        }
        Prediction::new(means, None, None)
    }
}

impl TrainableModel for StepwiseLinearSurrogate {
    /// Fit separate raw-feature selectors to each finite response column. Failed replacement fits preserve the previous model.
    fn fit(&mut self, samples: ArrayView2<'_, f64>, measures: ArrayView2<'_, f64>) -> Result<()> {
        self.fit_weighted(samples, measures, None)
    }

    /// Fit and score with optional finite nonnegative sample weights. Every used fold must have positive training and validation weight.
    /// Selection requires at least two validation rows per fold, because one-row R-squared is undefined.
    fn fit_weighted(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        weights: Option<ArrayView1<'_, f64>>,
    ) -> Result<()> {
        let start = Instant::now();
        let data = TrainingData::from_arrays(samples, measures, weights)?;
        let dimensions = data.samples.ncols();
        let outputs = data.measures.ncols();
        let (target, adaptive, direct) = selection_target(&self.options, dimensions)?;
        if self.options.maximum_model_fits < outputs {
            return Err(DesignOptError::InvalidInput(
                "stepwise fit budget must reserve one final fit per output".into(),
            ));
        }
        let (x_mean, x_scale) = location_scale(data.samples.view(), self.options.standardize)?;
        let x = transform(data.samples.view(), &x_mean, &x_scale)?;
        let groups = if direct {
            Vec::new()
        } else {
            fold_groups(&data, &self.options)?
        };
        let mut fitted = Vec::with_capacity(outputs);
        let mut diagnostics = StepwiseLinearDiagnostics {
            accepted_rows: x.nrows(),
            discarded_rows: data.discarded_rows,
            fold_fits: 0,
            final_fits: 0,
            validation_prediction_rows: 0,
            outputs: Vec::with_capacity(outputs),
            elapsed_seconds: 0.0,
        };
        for output in 0..outputs {
            let mut selected: Vec<usize> =
                if direct || self.options.direction == StepwiseDirection::Backward {
                    (0..dimensions).collect()
                } else {
                    Vec::new()
                };
            let mut record = StepwiseOutputDiagnostics {
                selected_features: Vec::new(),
                termination: if direct {
                    StepwiseTermination::AllFeaturesRequested
                } else {
                    StepwiseTermination::IterationLimit
                },
                accepted_moves: 0,
                candidate_evaluations: 0,
                numerical_failures: 0,
                selected_validation_r_squared: None,
                history: self.options.retain_history.then(Vec::new),
            };
            if !direct {
                'search: for iteration in 0..self.options.maximum_iterations {
                    if selected.len() == target {
                        record.termination = StepwiseTermination::TargetReached;
                        break;
                    }
                    let mut best: Option<(Vec<usize>, f64, usize)> = None;
                    let mut budget_stop = false;
                    for changed in 0..dimensions {
                        let present = selected.contains(&changed);
                        if present == (self.options.direction == StepwiseDirection::Forward) {
                            continue;
                        }
                        // Reserve all final output fits. Only complete cross-validation comparisons are started.
                        if diagnostics.fold_fits + outputs + self.options.folds
                            > self.options.maximum_model_fits
                        {
                            budget_stop = true;
                            break;
                        }
                        let mut candidate = selected.clone();
                        if present {
                            candidate.retain(|&j| j != changed);
                        } else {
                            candidate.push(changed);
                            candidate.sort_unstable();
                        }
                        record.candidate_evaluations += 1;
                        let score = candidate_score(
                            x.view(),
                            data.measures.column(output),
                            data.sample_weights.as_ref().map(|w| w.view()),
                            &candidate,
                            &groups,
                            self.options.folds,
                            &mut diagnostics,
                        );
                        let (score, failure) = match score {
                            Ok(score) => (Some(score), None),
                            Err(DesignOptError::Numerical(reason)) => {
                                record.numerical_failures += 1;
                                (None, Some(reason))
                            }
                            Err(error) => return Err(error),
                        };
                        let history_index = record.history.as_ref().map_or(0, Vec::len);
                        if let Some(history) = &mut record.history {
                            history.push(StepwiseTrial {
                                iteration,
                                changed_feature: changed,
                                selected_features: candidate.clone(),
                                mean_validation_r_squared: score,
                                numerical_failure: failure,
                                accepted: false,
                            });
                        }
                        if let Some(score) = score
                            && best
                                .as_ref()
                                .is_none_or(|(_, best_score, _)| score > *best_score)
                        {
                            best = Some((candidate, score, history_index));
                        }
                    }
                    // An incomplete sweep can favor low-index features. Keep the previous accepted subset instead.
                    if budget_stop {
                        record.termination = StepwiseTermination::FitBudget;
                        break;
                    }
                    let Some((candidate, score, history_index)) = best else {
                        record.termination = StepwiseTermination::NoValidCandidates;
                        break;
                    };
                    if adaptive
                        && let (Some(tolerance), Some(previous)) =
                            (self.options.tolerance, record.selected_validation_r_squared)
                        && score - previous < tolerance
                    {
                        record.termination = StepwiseTermination::ScoreTolerance;
                        break 'search;
                    }
                    selected = candidate;
                    record.accepted_moves += 1;
                    record.selected_validation_r_squared = Some(score);
                    if let Some(history) = &mut record.history {
                        history[history_index].accepted = true;
                    }
                    if selected.len() == target {
                        record.termination = StepwiseTermination::TargetReached;
                        break;
                    }
                }
            }
            diagnostics.final_fits += 1;
            let coefficients = fit_scalar(
                x.view(),
                data.measures.column(output),
                data.sample_weights.as_ref().map(|w| w.view()),
                &selected,
            )?;
            record.selected_features = selected.clone();
            fitted.push(StepwiseFit {
                selected,
                coefficients,
            });
            diagnostics.outputs.push(record);
        }
        diagnostics.elapsed_seconds = start.elapsed().as_secs_f64();
        self.data = Some(data);
        self.fitted = fitted;
        self.x_mean = x_mean;
        self.x_scale = x_scale;
        self.diagnostics = Some(diagnostics);
        Ok(())
    }

    /// Return a common feature count only when every fitted output selected the same number of predictors.
    fn n_predictors(&self) -> Option<usize> {
        self.fitted
            .first()
            .map(|fit| fit.selected.len())
            .filter(|count| self.fitted.iter().all(|fit| fit.selected.len() == *count))
    }
}

impl SurrogateModel for StepwiseLinearSurrogate {
    fn training_data(&self) -> Option<&TrainingData> {
        self.data.as_ref()
    }
}

/// Validate feature-count semantics and return the retained target, adaptive-tolerance flag, and direct-fit flag.
fn selection_target(
    options: &StepwiseLinearOptions,
    dimensions: usize,
) -> Result<(usize, bool, bool)> {
    if options.folds < 2
        || options.maximum_iterations == 0
        || options.tolerance.is_some_and(|t| {
            !t.is_finite() || (options.direction == StepwiseDirection::Forward && t <= 0.0)
        })
    {
        return Err(DesignOptError::InvalidInput("stepwise folds must be at least two; iteration cap and forward tolerance must be positive".into()));
    }
    let adaptive =
        options.number_features == StepwiseFeatureCount::Auto && options.tolerance.is_some();
    let target = match options.number_features {
        StepwiseFeatureCount::Auto => {
            if adaptive {
                if options.direction == StepwiseDirection::Forward {
                    dimensions.saturating_sub(1).max(1)
                } else {
                    1
                }
            } else {
                (dimensions / 2).max(1)
            }
        }
        StepwiseFeatureCount::Count(count) => {
            if count == 0 {
                return Err(DesignOptError::InvalidInput(
                    "stepwise feature count must be positive".into(),
                ));
            }
            count.min(dimensions)
        }
        StepwiseFeatureCount::Fraction(fraction) => {
            if !fraction.is_finite() || fraction <= 0.0 || fraction > 1.0 {
                return Err(DesignOptError::InvalidInput(
                    "stepwise feature fraction must be in (0, 1]".into(),
                ));
            }
            let count = (fraction * dimensions as f64).floor() as usize;
            if count == 0 {
                return Err(DesignOptError::InvalidInput(
                    "stepwise fraction selects zero features".into(),
                ));
            }
            count
        }
    };
    Ok((target, adaptive, dimensions == 1 || target == dimensions))
}

/// Partition accepted rows into balanced folds. Nonshuffled folds use contiguous rows like default scikit-learn K-fold selection.
fn fold_groups(data: &TrainingData, options: &StepwiseLinearOptions) -> Result<Vec<usize>> {
    let count = data.samples.nrows();
    if options.folds > count / 2 {
        return Err(DesignOptError::InvalidInput(
            "stepwise R-squared selection requires at least two validation rows per fold".into(),
        ));
    }
    let mut order: Vec<usize> = (0..count).collect();
    if options.shuffle {
        order.shuffle(&mut ChaCha8Rng::seed_from_u64(options.seed));
    }
    let mut groups = vec![0; count];
    let mut offset = 0;
    for fold in 0..options.folds {
        let size = count / options.folds + usize::from(fold < count % options.folds);
        for &row in &order[offset..offset + size] {
            groups[row] = fold;
        }
        offset += size;
        if let Some(weights) = &data.sample_weights {
            let test_positive = order[offset - size..offset]
                .iter()
                .any(|&i| weights[i] > 0.0);
            if !test_positive {
                return Err(DesignOptError::InvalidInput(
                    "every stepwise validation fold requires positive sample weight".into(),
                ));
            }
        }
    }
    if let Some(weights) = &data.sample_weights {
        for fold in 0..options.folds {
            if !(0..count).any(|i| groups[i] != fold && weights[i] > 0.0) {
                return Err(DesignOptError::InvalidInput(
                    "every stepwise training fold requires positive sample weight".into(),
                ));
            }
        }
    }
    Ok(groups)
}

/// Build a constant followed by selected raw feature columns. An empty set produces an intercept-only model.
fn features(x: ArrayView2<'_, f64>, selected: &[usize]) -> Array2<f64> {
    Array2::from_shape_fn((x.nrows(), selected.len() + 1), |(i, j)| {
        if j == 0 { 1.0 } else { x[[i, selected[j - 1]]] }
    })
}

/// Center one scalar weighted response and its selected features, then fit slopes by singular value decomposition.
/// Recover the unpenalized intercept from weighted means. This preserves ordinary linear-regression intercept semantics at deficient rank.
fn fit_scalar(
    x: ArrayView2<'_, f64>,
    y: ArrayView1<'_, f64>,
    weights: Option<ArrayView1<'_, f64>>,
    selected: &[usize],
) -> Result<Array2<f64>> {
    let maximum = weights.map_or(1.0, |w| w.iter().copied().fold(0.0_f64, f64::max));
    let relative = Array1::from_shape_fn(x.nrows(), |i| weights.map_or(1.0, |w| w[i] / maximum));
    let mass = relative.sum();
    let first_positive = (0..x.nrows())
        .find(|&i| weights.is_none_or(|w| w[i] > 0.0))
        .ok_or_else(|| {
            DesignOptError::InvalidInput("stepwise fitting requires positive sample weight".into())
        })?;
    let constant_target = (0..x.nrows())
        .filter(|&i| weights.is_none_or(|w| w[i] > 0.0))
        .all(|i| y[i] == y[first_positive]);
    // Preserve exact constant responses instead of perturbing them by summing rounded weighted fractions.
    let y_mean: f64 = if constant_target {
        y[first_positive]
    } else {
        (0..x.nrows()).map(|i| relative[i] / mass * y[i]).sum()
    };
    let x_mean = Array1::from_shape_fn(selected.len(), |j| {
        (0..x.nrows())
            .map(|i| relative[i] / mass * x[[i, selected[j]]])
            .sum::<f64>()
    });
    if !y_mean.is_finite() || !x_mean.iter().all(|v| v.is_finite()) {
        return Err(DesignOptError::Numerical(
            "stepwise weighted centering is not finite".into(),
        ));
    }
    if selected.is_empty() {
        return Ok(Array2::from_elem((1, 1), y_mean));
    }
    let a = DMatrix::from_fn(x.nrows(), selected.len(), |i, j| {
        if relative[i] == 0.0 {
            0.0
        } else {
            relative[i].sqrt() * (x[[i, selected[j]]] - x_mean[j])
        }
    });
    let b = DMatrix::from_fn(x.nrows(), 1, |i, _| {
        if relative[i] == 0.0 {
            0.0
        } else {
            relative[i].sqrt() * (y[i] - y_mean)
        }
    });
    let slopes = array(&least_squares(&a, &b, None)?.0);
    let intercept = y_mean
        - (0..selected.len())
            .map(|j| x_mean[j] * slopes[[j, 0]])
            .sum::<f64>();
    if !intercept.is_finite() {
        return Err(DesignOptError::Numerical(
            "stepwise intercept exceeds finite numerical range".into(),
        ));
    }
    Ok(Array2::from_shape_fn((selected.len() + 1, 1), |(j, _)| {
        if j == 0 {
            intercept
        } else {
            slopes[[j - 1, 0]]
        }
    }))
}

/// Average held-out R-squared across folds. Detect constant targets by exact equality among positive-weight responses.
/// Constant targets score one only when every positive-weight prediction is exact, and zero otherwise.
fn candidate_score(
    x: ArrayView2<'_, f64>,
    y: ArrayView1<'_, f64>,
    weights: Option<ArrayView1<'_, f64>>,
    selected: &[usize],
    groups: &[usize],
    folds: usize,
    diagnostics: &mut StepwiseLinearDiagnostics,
) -> Result<f64> {
    let mut total = 0.0;
    for fold in 0..folds {
        let train: Vec<usize> = (0..x.nrows()).filter(|&i| groups[i] != fold).collect();
        let test: Vec<usize> = (0..x.nrows()).filter(|&i| groups[i] == fold).collect();
        let train_x = x.select(Axis(0), &train);
        let train_y = y.select(Axis(0), &train);
        let train_w = weights.map(|w| w.select(Axis(0), &train));
        diagnostics.fold_fits += 1;
        let coefficients = fit_scalar(
            train_x.view(),
            train_y.view(),
            train_w.as_ref().map(|w| w.view()),
            selected,
        )?;
        let test_x = x.select(Axis(0), &test);
        let prediction = features(test_x.view(), selected).dot(&coefficients);
        diagnostics.validation_prediction_rows += test.len();
        let maximum = weights.map_or(1.0, |w| test.iter().map(|&i| w[i]).fold(0.0_f64, f64::max));
        let mass: f64 = test
            .iter()
            .map(|&i| weights.map_or(1.0, |w| w[i] / maximum))
            .sum();
        let first_positive = test
            .iter()
            .copied()
            .find(|&i| weights.is_none_or(|w| w[i] > 0.0))
            .ok_or_else(|| {
                DesignOptError::InvalidInput(
                    "stepwise validation requires positive sample weight".into(),
                )
            })?;
        let constant_target = test
            .iter()
            .copied()
            .filter(|&i| weights.is_none_or(|w| w[i] > 0.0))
            .all(|i| y[i] == y[first_positive]);
        if constant_target {
            // A rounded mean can create artificial variation. Exact equality establishes this branch without an epsilon threshold.
            if test.iter().enumerate().any(|(position, &i)| {
                weights.is_none_or(|w| w[i] > 0.0) && !prediction[[position, 0]].is_finite()
            }) {
                return Err(DesignOptError::Numerical(
                    "stepwise validation prediction is not finite".into(),
                ));
            }
            let perfect = test.iter().enumerate().all(|(position, &i)| {
                weights.is_some_and(|w| w[i] == 0.0)
                    || prediction[[position, 0]] == y[first_positive]
            });
            total += if perfect { 1.0 / folds as f64 } else { 0.0 };
            continue;
        }
        let mean: f64 = test
            .iter()
            .map(|&i| weights.map_or(1.0, |w| w[i] / maximum) / mass * y[i])
            .sum();
        let mut residual = 0.0_f64;
        let mut variation = 0.0_f64;
        for (position, &i) in test.iter().enumerate() {
            let root = (weights.map_or(1.0, |w| w[i] / maximum) / mass).sqrt();
            if root == 0.0 {
                continue;
            }
            residual = residual.hypot(root * (y[i] - prediction[[position, 0]]));
            variation = variation.hypot(root * (y[i] - mean));
        }
        if variation == 0.0 {
            return Err(DesignOptError::Numerical(
                "nonconstant stepwise validation variation is below finite numerical resolution"
                    .into(),
            ));
        }
        let score = 1.0 - (residual / variation).powi(2);
        if !mean.is_finite()
            || !residual.is_finite()
            || !variation.is_finite()
            || !score.is_finite()
        {
            return Err(DesignOptError::Numerical(
                "stepwise validation R-squared exceeds finite numerical range".into(),
            ));
        }
        total += score / folds as f64;
    }
    if !total.is_finite() {
        return Err(DesignOptError::Numerical(
            "stepwise mean validation score is not finite".into(),
        ));
    }
    Ok(total)
}
