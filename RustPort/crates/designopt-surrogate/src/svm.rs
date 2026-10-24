//! Native support-vector fitting with class-prior scaling and pooled cross-validation search.
//!
//! Each fold computes its own weighted center and sample scale. Validation rows never set these values.
//! The native dual solver retains its equality-preserving updates and explicit optimality evidence.

use crate::gaussian_process::transform;
use crate::protocol::{unfitted, validate_query};
use crate::{
    ClassificationPrediction, ClassifierModel, RegressionKernel, TrainingData, kernel_matrix,
};
use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use rand::{Rng, SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;

/// Native support-vector classification settings. Search uses an independent deterministic random stream.
#[derive(Debug, Clone)]
pub struct SvmClassifierOptions {
    pub kernel: RegressionKernel,
    /// Fixed-fit box constraint. Search requires the default value one.
    pub c: f64,
    /// Fixed-fit kernel coefficient. None selects `1 / design_width`, including constant coordinates.
    pub gamma: Option<f64>,
    pub degree: u32,
    pub coefficient: f64,
    pub standardize: bool,
    pub balance_classes: bool,
    /// Random `(C, kernel_scale)` trials. None selects one fixed fit. Each count must be positive.
    pub hyperparameter_trials: Option<usize>,
    /// Seed for each fit's independent search stream. It does not consume the workflow sampling stream.
    pub search_seed: u64,
    /// One-class error/support fraction in `(0, 1]`.
    pub nu: f64,
    pub tolerance: f64,
    pub maximum_iterations: usize,
    pub allow_nonconvergence: bool,
    pub retain_history: bool,
}

impl Default for SvmClassifierOptions {
    /// Use standardized equal-prior Gaussian classification and the target's 50-trial search budget.
    fn default() -> Self {
        Self {
            kernel: RegressionKernel::RadialBasis,
            c: 1.0,
            gamma: None,
            degree: 3,
            coefficient: 0.0,
            standardize: true,
            balance_classes: true,
            hyperparameter_trials: Some(50),
            search_seed: 0,
            nu: 0.05,
            tolerance: 1e-6,
            maximum_iterations: 100_000,
            allow_nonconvergence: false,
            retain_history: false,
        }
    }
}

/// Dual optimality and actual search work. Convergence is not predictive accuracy.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct SvmFitDiagnostics {
    pub converged: bool,
    pub iterations: usize,
    pub kkt_gap: f64,
    pub dual_objective: f64,
    pub equality_residual: f64,
    pub one_class_label: Option<bool>,
    pub gap_history: Option<Vec<f64>>,
    pub support_vectors: usize,
    pub box_constraint: Option<f64>,
    pub kernel_scale: Option<f64>,
    pub search_score: Option<f64>,
    pub search_trials: usize,
    /// Includes fold fits and the final refit. Learning `model_fits` still counts this trainer call once.
    pub estimator_fits: usize,
    /// Optional zero-based fold per supplied row, including zero-weight rows.
    pub folds: Option<Array1<usize>>,
}

#[derive(Debug, Clone)]
struct SvmFit {
    options: SvmClassifierOptions,
    centers: Array2<f64>,
    original_support: Array2<f64>,
    coefficients: Array1<f64>,
    offset: f64,
    gamma: f64,
    mean: Array1<f64>,
    scale: Array1<f64>,
    one_class_label: Option<bool>,
}

/// Native two-class classifier and one-class occupied-region bootstrap.
/// The backend uses native dual optimization and ChaCha8 search randomness, rather than LIBSVM and NumPy trajectories.
#[derive(Debug, Clone, Default)]
pub struct SvmClassifier {
    pub options: SvmClassifierOptions,
    fitted: Option<SvmFit>,
    pub diagnostics: Option<SvmFitDiagnostics>,
}

impl SvmClassifier {
    /// Construct an unfitted classifier with explicit numerical and search controls.
    pub fn new(options: SvmClassifierOptions) -> Self {
        Self {
            options,
            ..Self::default()
        }
    }

    /// Return original-coordinate support vectors, or None before successful fitting.
    pub fn support_vectors(&self) -> Option<&Array2<f64>> {
        self.fitted.as_ref().map(|fit| &fit.original_support)
    }

    /// Borrow the fitted weighted column center, or None before fitting.
    pub fn center(&self) -> Option<&Array1<f64>> {
        self.fitted.as_ref().map(|fit| &fit.mean)
    }

    /// Borrow the fitted positive column scale, or None before fitting.
    pub fn scale(&self) -> Option<&Array1<f64>> {
        self.fitted.as_ref().map(|fit| &fit.scale)
    }

    /// Fit finite nonempty sample-major designs and Boolean labels with optional nonnegative row weights.
    /// Every represented class needs positive total weight. Zero weights keep their search fold slots.
    /// Search draws C values, kernel scales, then one continuous stratified fold assignment.
    /// It pools weighted out-of-fold class recalls and keeps the first best pair before a full-data refit.
    /// Every fold computes its own class prior and preprocessing. Minority counts below two skip search.
    /// Failed validation or required convergence preserves the last successful fit.
    pub fn fit(
        &mut self,
        samples: ArrayView2<'_, f64>,
        labels: ArrayView1<'_, bool>,
        weights: Option<ArrayView1<'_, f64>>,
    ) -> Result<()> {
        validate_options(&self.options)?;
        validate_query(samples, samples.ncols())?;
        if samples.nrows() == 0 || samples.ncols() == 0 || labels.len() != samples.nrows() {
            return Err(DesignOptError::InvalidInput(
                "SVM requires finite nonempty designs and aligned labels".into(),
            ));
        }
        let responses = labels
            .mapv(|value| if value { 1.0 } else { -1.0 })
            .insert_axis(Axis(1));
        let data = TrainingData::from_arrays(samples, responses.view(), weights)?;
        let weights = data
            .sample_weights
            .unwrap_or_else(|| Array1::ones(samples.nrows()));
        class_prior_weights(labels, weights.view(), self.options.balance_classes)?;
        let positives = labels.iter().filter(|&&value| value).count();
        let minority = positives.min(labels.len() - positives);
        if minority > 0
            && self.options.hyperparameter_trials.is_some()
            && (self.options.c != 1.0 || self.options.gamma.is_some())
        {
            return Err(DesignOptError::InvalidInput(
                "fixed C or gamma requires hyperparameter_trials=None".into(),
            ));
        }
        let mut c = self.options.c;
        let mut gamma = self.options.gamma.unwrap_or(1.0 / samples.ncols() as f64);
        let mut score = None;
        let mut retained_folds = None;
        let mut estimator_fits = 1usize;
        let mut search_trials = 0;
        if minority >= 2
            && let Some(trials) = self.options.hyperparameter_trials
        {
            let count = labels.len().min(5);
            estimator_fits = trials
                .checked_mul(count)
                .and_then(|value| value.checked_add(1))
                .ok_or_else(|| {
                    DesignOptError::InvalidInput("SVM search fit count overflows".into())
                })?;
            let mut generator = ChaCha8Rng::seed_from_u64(self.options.search_seed);
            // Independent log-uniform vectors mirror the target's draw order and search space.
            let logarithms = (1e-3_f64.ln(), 1e3_f64.ln());
            let penalties: Vec<f64> = (0..trials)
                .map(|_| generator.random_range(logarithms.0..logarithms.1).exp())
                .collect();
            let scales: Vec<f64> = (0..trials)
                .map(|_| generator.random_range(logarithms.0..logarithms.1).exp())
                .collect();
            let folds = svm_stratified_folds(labels, &mut generator)?;
            let mut best = f64::NEG_INFINITY;
            for trial in 0..trials {
                let mut predicted = Array1::from_elem(labels.len(), false);
                let trial_gamma = scales[trial].powi(-2);
                for fold in 0..count {
                    let train: Vec<usize> = (0..labels.len())
                        .filter(|&row| folds[row] != fold)
                        .collect();
                    let valid: Vec<usize> = (0..labels.len())
                        .filter(|&row| folds[row] == fold)
                        .collect();
                    let train_x = samples.select(Axis(0), &train);
                    let train_y = labels.select(Axis(0), &train);
                    let train_w = weights.select(Axis(0), &train);
                    let (fit, _) = fit_fixed_svm(
                        train_x.view(),
                        train_y.view(),
                        train_w.view(),
                        &self.options,
                        penalties[trial],
                        trial_gamma,
                    )?;
                    let prediction = classify_svm(&fit, samples.select(Axis(0), &valid).view())?;
                    for (position, &row) in valid.iter().enumerate() {
                        predicted[row] = prediction.labels[position];
                    }
                }
                let trial_score =
                    pooled_balanced_accuracy(labels, predicted.view(), weights.view())?;
                if trial_score > best {
                    best = trial_score;
                    c = penalties[trial];
                    gamma = trial_gamma;
                }
            }
            score = Some(best);
            search_trials = trials;
            if self.options.retain_history {
                retained_folds = Some(folds);
            }
        }
        let (fit, mut diagnostics) =
            fit_fixed_svm(samples, labels, weights.view(), &self.options, c, gamma)?;
        diagnostics.box_constraint = fit.one_class_label.is_none().then_some(c);
        diagnostics.kernel_scale = Some(gamma.sqrt().recip());
        diagnostics.search_score = score;
        diagnostics.search_trials = search_trials;
        diagnostics.estimator_fits = estimator_fits;
        diagnostics.folds = retained_folds;
        self.fitted = Some(fit);
        self.diagnostics = Some(diagnostics);
        Ok(())
    }
}

impl ClassifierModel for SvmClassifier {
    /// Return finite positive-for-true margins and Boolean labels for finite query rows.
    /// A false one-class model labels an exact zero inlier margin false, as its represented class requires.
    fn classify(&self, samples: ArrayView2<'_, f64>) -> Result<ClassificationPrediction> {
        classify_svm(self.fitted.as_ref().ok_or_else(unfitted)?, samples)
    }
}

/// Fit and return the native boundary, selected hyperparameters, and numerical diagnostics.
pub fn train_svm_classifier(
    samples: ArrayView2<'_, f64>,
    labels: ArrayView1<'_, bool>,
    options: SvmClassifierOptions,
) -> Result<SvmClassifier> {
    let mut classifier = SvmClassifier::new(options);
    classifier.fit(samples, labels, None)?;
    Ok(classifier)
}

/// Assign nonempty Boolean labels to `min(5,n)` folds. Shuffle each class, concatenate, then deal continuously.
/// The sequence never restarts at a class boundary. Return zero-based folds, one per supplied row.
pub fn svm_stratified_folds(
    labels: ArrayView1<'_, bool>,
    rng: &mut impl rand::Rng,
) -> Result<Array1<usize>> {
    if labels.is_empty() {
        return Err(DesignOptError::InvalidInput(
            "SVM folds need nonempty labels".into(),
        ));
    }
    let mut order = Vec::with_capacity(labels.len());
    for label in [false, true] {
        let mut members: Vec<usize> = (0..labels.len())
            .filter(|&row| labels[row] == label)
            .collect();
        members.shuffle(rng);
        order.extend(members);
    }
    let mut folds = Array1::zeros(labels.len());
    for (position, row) in order.into_iter().enumerate() {
        folds[row] = position % labels.len().min(5);
    }
    Ok(folds)
}

/// Normalize nonnegative observation weights, giving each represented class equal total mass when balancing is enabled.
/// Return weights summing to one. Reject a represented class with no positive observation weight.
fn class_prior_weights(
    labels: ArrayView1<'_, bool>,
    weights: ArrayView1<'_, f64>,
    balanced: bool,
) -> Result<Array1<f64>> {
    let mut totals = [0.0_f64; 2];
    let mut present = [false; 2];
    let maximum = weights.iter().copied().fold(0.0_f64, f64::max);
    if !maximum.is_finite() || maximum <= 0.0 {
        return Err(DesignOptError::InvalidInput(
            "SVM sample weights must have positive finite mass".into(),
        ));
    }
    for row in 0..labels.len() {
        present[usize::from(labels[row])] = true;
        totals[usize::from(labels[row])] += weights[row] / maximum;
    }
    if (0..2).any(|class| present[class] && totals[class] <= 0.0) {
        return Err(DesignOptError::InvalidInput(
            "each label class needs a positive total sample weight".into(),
        ));
    }
    let classes = present.iter().filter(|&&value| value).count() as f64;
    let total = totals[0] + totals[1];
    Ok(Array1::from_shape_fn(labels.len(), |row| {
        let denominator = if balanced {
            classes * totals[usize::from(labels[row])]
        } else {
            total
        };
        (weights[row] / maximum) / denominator
    }))
}

/// Compute weighted sample centers and scales. Exactly constant columns use the actual constant and unit scale.
/// Reliability-weight variance divides by `1-sum(w^2)`. No weighted spread gives unit scale.
fn svm_location_scale(
    samples: ArrayView2<'_, f64>,
    prior: ArrayView1<'_, f64>,
    standardize: bool,
) -> Result<(Array1<f64>, Array1<f64>)> {
    if !standardize {
        return Ok((
            Array1::zeros(samples.ncols()),
            Array1::ones(samples.ncols()),
        ));
    }
    let mut mean = Array1::zeros(samples.ncols());
    let mut scale = Array1::ones(samples.ncols());
    let denominator = 1.0 - prior.iter().map(|weight| weight * weight).sum::<f64>();
    for column in 0..samples.ncols() {
        let constant = samples
            .column(column)
            .iter()
            .all(|&value| value == samples[[0, column]]);
        mean[column] = if constant {
            samples[[0, column]]
        } else {
            (0..samples.nrows())
                .map(|row| prior[row] * samples[[row, column]])
                .sum()
        };
        if !constant && denominator > 0.0 {
            let norm = (0..samples.nrows()).fold(0.0_f64, |norm, row| {
                norm.hypot(prior[row].sqrt() * (samples[[row, column]] - mean[column]))
            });
            let sigma = norm / denominator.sqrt();
            if sigma > 0.0 {
                scale[column] = sigma;
            }
        }
    }
    if !mean
        .iter()
        .chain(scale.iter())
        .all(|value| value.is_finite())
    {
        return Err(DesignOptError::Numerical(
            "SVM weighted standardization exceeds finite range".into(),
        ));
    }
    Ok((mean, scale))
}

/// Fit one fixed hyperparameter pair using fold-local prior/scaling and the existing native dual solvers.
/// Zero-weight rows do not enter the dual. Their supplied row count still sets the two-class penalty multiplier.
fn fit_fixed_svm(
    samples: ArrayView2<'_, f64>,
    labels: ArrayView1<'_, bool>,
    weights: ArrayView1<'_, f64>,
    options: &SvmClassifierOptions,
    c: f64,
    gamma: f64,
) -> Result<(SvmFit, SvmFitDiagnostics)> {
    let prior = class_prior_weights(labels, weights, options.balance_classes)?;
    let (mean, scale) = svm_location_scale(samples, prior.view(), options.standardize)?;
    let active: Vec<usize> = (0..weights.len())
        .filter(|&row| weights[row] > 0.0)
        .collect();
    let x = samples.select(Axis(0), &active);
    let target = labels.select(Axis(0), &active);
    let centers = transform(x.view(), &mean, &scale)?;
    let one_class_label = if labels.iter().all(|&value| value == labels[0]) {
        Some(labels[0])
    } else {
        None
    };
    let kernel = kernel_matrix(
        centers.view(),
        centers.view(),
        options.kernel,
        gamma,
        options.degree,
        options.coefficient,
    )?;
    let y = target.mapv(|value| if value { 1.0 } else { -1.0 });
    let (alpha, offset, mut diagnostics) = if one_class_label.is_some() {
        solve_one_class(
            kernel.view(),
            prior.select(Axis(0), &active).view(),
            options,
        )?
    } else {
        let upper = prior
            .select(Axis(0), &active)
            .mapv(|weight| c * samples.nrows() as f64 * weight);
        if !upper.iter().all(|value| value.is_finite() && *value > 0.0) {
            return Err(DesignOptError::InvalidInput(
                "SVM weighted penalties must be positive and finite".into(),
            ));
        }
        solve_two_class(kernel.view(), y.view(), upper.view(), options)?
    };
    if !diagnostics.converged && !options.allow_nonconvergence {
        return Err(DesignOptError::Numerical(format!(
            "SVM dual reached its iteration limit with KKT gap {}",
            diagnostics.kkt_gap
        )));
    }
    let support: Vec<usize> = (0..alpha.len()).filter(|&row| alpha[row] > 0.0).collect();
    let coefficients = Array1::from_iter(support.iter().map(|&row| {
        if one_class_label.is_some() {
            alpha[row]
        } else {
            alpha[row] * y[row]
        }
    }));
    diagnostics.one_class_label = one_class_label;
    diagnostics.support_vectors = support.len();
    Ok((
        SvmFit {
            options: options.clone(),
            centers: centers.select(Axis(0), &support),
            original_support: x.select(Axis(0), &support),
            coefficients,
            offset,
            gamma,
            mean,
            scale,
            one_class_label,
        },
        diagnostics,
    ))
}

/// Predict one fitted native boundary in original coordinates. Return owned labels and true-oriented finite margins.
fn classify_svm(fit: &SvmFit, samples: ArrayView2<'_, f64>) -> Result<ClassificationPrediction> {
    validate_query(samples, fit.mean.len())?;
    let x = transform(samples, &fit.mean, &fit.scale)?;
    let kernel = kernel_matrix(
        x.view(),
        fit.centers.view(),
        fit.options.kernel,
        fit.gamma,
        fit.options.degree,
        fit.options.coefficient,
    )?;
    let mut decision = kernel.dot(&fit.coefficients) + fit.offset;
    let labels = if fit.one_class_label == Some(false) {
        decision.mapv(|value| value < 0.0)
    } else {
        decision.mapv(|value| value >= 0.0)
    };
    if fit.one_class_label == Some(false) {
        decision.mapv_inplace(|value| -value);
    }
    if !decision.iter().all(|value| value.is_finite()) {
        return Err(DesignOptError::Numerical(
            "SVM decision scores are not finite".into(),
        ));
    }
    Ok(ClassificationPrediction {
        labels,
        decision,
        probability_true: None,
    })
}

/// Pool weighted validation recalls across every row, then average the two represented classes.
fn pooled_balanced_accuracy(
    labels: ArrayView1<'_, bool>,
    predicted: ArrayView1<'_, bool>,
    weights: ArrayView1<'_, f64>,
) -> Result<f64> {
    let prior = class_prior_weights(labels, weights, true)?;
    Ok((0..labels.len())
        .filter(|&row| labels[row] == predicted[row])
        .map(|row| prior[row])
        .sum())
}

/// Validate finite penalties, positive search/solver budgets, and positive-semidefinite kernel choices.
fn validate_options(options: &SvmClassifierOptions) -> Result<()> {
    if !options.c.is_finite()
        || options.c <= 0.0
        || options
            .gamma
            .is_some_and(|value| !value.is_finite() || value <= 0.0)
        || options.hyperparameter_trials == Some(0)
        || !options.nu.is_finite()
        || options.nu <= 0.0
        || options.nu > 1.0
        || !options.tolerance.is_finite()
        || options.tolerance <= 0.0
        || options.maximum_iterations == 0
        || !options.coefficient.is_finite()
        || options.degree > i32::MAX as u32
    {
        return Err(DesignOptError::InvalidInput(
            "invalid SVM penalty, search trials, kernel controls, nu, tolerance, or solver budget"
                .into(),
        ));
    }
    if options.kernel == RegressionKernel::Sigmoid
        || (options.kernel == RegressionKernel::Polynomial && options.coefficient < 0.0)
    {
        return Err(DesignOptError::InvalidInput("SVM requires a positive-semidefinite linear, radial, or nonnegative-offset polynomial kernel".into()));
    }
    Ok(())
}

/// Solve the binary C-SVM dual by equality-preserving pairwise working-set updates.
/// Feasible upward/downward sets yield a KKT violation gap. Bias comes from free variables or the remaining interval.
fn solve_two_class(
    kernel: ArrayView2<'_, f64>,
    labels: ArrayView1<'_, f64>,
    upper: ArrayView1<'_, f64>,
    options: &SvmClassifierOptions,
) -> Result<(Array1<f64>, f64, SvmFitDiagnostics)> {
    let n = labels.len();
    let mut alpha = Array1::zeros(n);
    let mut h = labels.to_owned(); // h_i = y_i - sum_j alpha_j y_j K_ij is a candidate bias.
    let mut history = options.retain_history.then(Vec::new);
    let mut iterations = 0;
    for _ in 0..options.maximum_iterations {
        let up = (0..n)
            .filter(|&i| {
                if labels[i] > 0.0 {
                    alpha[i] < upper[i]
                } else {
                    alpha[i] > 0.0
                }
            })
            .max_by(|&i, &j| h[i].total_cmp(&h[j]));
        let low = (0..n)
            .filter(|&i| {
                if labels[i] > 0.0 {
                    alpha[i] > 0.0
                } else {
                    alpha[i] < upper[i]
                }
            })
            .min_by(|&i, &j| h[i].total_cmp(&h[j]));
        let (Some(i), Some(j)) = (up, low) else {
            break;
        };
        let gap = (h[i] - h[j]).max(0.0);
        if let Some(history) = &mut history {
            history.push(gap);
        }
        if gap <= options.tolerance {
            break;
        }
        let cap_i = if labels[i] > 0.0 {
            upper[i] - alpha[i]
        } else {
            alpha[i]
        };
        let cap_j = if labels[j] > 0.0 {
            alpha[j]
        } else {
            upper[j] - alpha[j]
        };
        let curvature = (kernel[[i, i]] + kernel[[j, j]] - 2.0 * kernel[[i, j]]).max(0.0);
        let step = if curvature > 0.0 {
            (gap / curvature).min(cap_i).min(cap_j)
        } else {
            cap_i.min(cap_j)
        };
        if !step.is_finite() || step <= 0.0 {
            return Err(DesignOptError::Numerical(
                "SVM working-set step is not positive and finite".into(),
            ));
        }
        alpha[i] = (alpha[i] + labels[i] * step).clamp(0.0, upper[i]);
        alpha[j] = (alpha[j] - labels[j] * step).clamp(0.0, upper[j]);
        for k in 0..n {
            h[k] -= step * (kernel[[k, i]] - kernel[[k, j]]);
        }
        iterations += 1;
    }
    // Recompute from accepted coefficients. Incremental working gradients can accumulate rounding error.
    h = &labels - &kernel.dot(&(&alpha * &labels));
    let maximum_up = (0..n)
        .filter(|&i| {
            if labels[i] > 0.0 {
                alpha[i] < upper[i]
            } else {
                alpha[i] > 0.0
            }
        })
        .map(|i| h[i])
        .reduce(f64::max);
    let minimum_low = (0..n)
        .filter(|&i| {
            if labels[i] > 0.0 {
                alpha[i] > 0.0
            } else {
                alpha[i] < upper[i]
            }
        })
        .map(|i| h[i])
        .reduce(f64::min);
    let gap = maximum_up
        .zip(minimum_low)
        .map_or(0.0, |(high, low)| (high - low).max(0.0));
    let converged = gap <= options.tolerance;
    if let Some(history) = &mut history {
        history.push(gap);
    }
    let free: Vec<usize> = (0..n)
        .filter(|&i| {
            alpha[i] > 1e-10 * upper[i].max(1.0) && alpha[i] < upper[i] - 1e-10 * upper[i].max(1.0)
        })
        .collect();
    let offset = if free.is_empty() {
        let high = (0..n)
            .filter(|&i| {
                if labels[i] > 0.0 {
                    alpha[i] < upper[i]
                } else {
                    alpha[i] > 0.0
                }
            })
            .map(|i| h[i])
            .fold(f64::NEG_INFINITY, f64::max);
        let low = (0..n)
            .filter(|&i| {
                if labels[i] > 0.0 {
                    alpha[i] > 0.0
                } else {
                    alpha[i] < upper[i]
                }
            })
            .map(|i| h[i])
            .fold(f64::INFINITY, f64::min);
        if high.is_finite() && low.is_finite() {
            high / 2.0 + low / 2.0
        } else {
            0.0
        }
    } else {
        free.iter().map(|&i| h[i] / free.len() as f64).sum()
    };
    let norm: f64 = (0..n)
        .map(|i| alpha[i] * labels[i] * (labels[i] - h[i]))
        .sum();
    let objective = alpha.sum() - 0.5 * norm;
    let equality = alpha.dot(&labels).abs();
    if !objective.is_finite() || !offset.is_finite() || !equality.is_finite() {
        return Err(DesignOptError::Numerical(
            "SVM dual evidence is not finite".into(),
        ));
    }
    Ok((
        alpha,
        offset,
        SvmFitDiagnostics {
            converged,
            iterations,
            kkt_gap: gap,
            dual_objective: objective,
            equality_residual: equality,
            one_class_label: None,
            gap_history: history,
            support_vectors: 0,
            ..SvmFitDiagnostics::default()
        },
    ))
}

/// Solve the one-class dual with nonnegative coefficients summing to one and nu-dependent upper bounds.
/// Move mass from the largest gradient to the smallest feasible gradient until their gap meets tolerance.
fn solve_one_class(
    kernel: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
    options: &SvmClassifierOptions,
) -> Result<(Array1<f64>, f64, SvmFitDiagnostics)> {
    let mut alpha = &weights / weights.sum();
    let upper = &alpha / options.nu;
    let mut gradient = kernel.dot(&alpha);
    let mut iterations = 0;
    let mut history = options.retain_history.then(Vec::new);
    for _ in 0..options.maximum_iterations {
        let increase = (0..alpha.len())
            .filter(|&i| alpha[i] < upper[i])
            .min_by(|&i, &j| gradient[i].total_cmp(&gradient[j]));
        let decrease = (0..alpha.len())
            .filter(|&i| alpha[i] > 0.0)
            .max_by(|&i, &j| gradient[i].total_cmp(&gradient[j]));
        let (Some(i), Some(j)) = (increase, decrease) else {
            break;
        };
        let gap = (gradient[j] - gradient[i]).max(0.0);
        if let Some(history) = &mut history {
            history.push(gap);
        }
        if gap <= options.tolerance {
            break;
        }
        let curvature = (kernel[[i, i]] + kernel[[j, j]] - 2.0 * kernel[[i, j]]).max(0.0);
        let maximum = (upper[i] - alpha[i]).min(alpha[j]);
        let step = if curvature > 0.0 {
            (gap / curvature).min(maximum)
        } else {
            maximum
        };
        if !step.is_finite() || step <= 0.0 {
            return Err(DesignOptError::Numerical(
                "one-class SVM working-set step is not positive and finite".into(),
            ));
        }
        alpha[i] = (alpha[i] + step).min(upper[i]);
        alpha[j] = (alpha[j] - step).max(0.0);
        for k in 0..alpha.len() {
            gradient[k] += step * (kernel[[k, i]] - kernel[[k, j]]);
        }
        iterations += 1;
    }
    gradient = kernel.dot(&alpha);
    let minimum_increase = (0..alpha.len())
        .filter(|&i| alpha[i] < upper[i])
        .map(|i| gradient[i])
        .reduce(f64::min);
    let maximum_decrease = (0..alpha.len())
        .filter(|&i| alpha[i] > 0.0)
        .map(|i| gradient[i])
        .reduce(f64::max);
    let gap = minimum_increase
        .zip(maximum_decrease)
        .map_or(0.0, |(low, high)| (high - low).max(0.0));
    let converged = gap <= options.tolerance;
    if let Some(history) = &mut history {
        history.push(gap);
    }
    let free: Vec<usize> = (0..alpha.len())
        .filter(|&i| alpha[i] > 1e-10 && alpha[i] < upper[i] - 1e-10)
        .collect();
    let rho = if free.is_empty() {
        let low = (0..alpha.len())
            .filter(|&i| alpha[i] < upper[i])
            .map(|i| gradient[i])
            .fold(f64::INFINITY, f64::min);
        let high = (0..alpha.len())
            .filter(|&i| alpha[i] > 0.0)
            .map(|i| gradient[i])
            .fold(f64::NEG_INFINITY, f64::max);
        if low.is_finite() {
            low / 2.0 + high / 2.0
        } else {
            high
        }
    } else {
        free.iter().map(|&i| gradient[i] / free.len() as f64).sum()
    };
    let objective = 0.5 * alpha.dot(&gradient);
    let equality = (alpha.sum() - 1.0).abs();
    if !objective.is_finite() || !rho.is_finite() || !equality.is_finite() {
        return Err(DesignOptError::Numerical(
            "one-class SVM evidence is not finite".into(),
        ));
    }
    Ok((
        alpha,
        -rho,
        SvmFitDiagnostics {
            converged,
            iterations,
            kkt_gap: gap,
            dual_objective: objective,
            equality_residual: equality,
            one_class_label: None,
            gap_history: history,
            support_vectors: 0,
            ..SvmFitDiagnostics::default()
        },
    ))
}
