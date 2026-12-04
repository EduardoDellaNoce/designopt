//! Support-vector machine (SVM) classification with class-prior weights and a cross-validated hyperparameter search.

use crate::dual_certificate::{DualPoint, Verdict, certify, compensated_product};
use crate::gaussian_process::transform;
use crate::kernel_ridge::{
    KernelInput, finite_kernel, kernel_input, kernel_value, self_kernel_matrix,
    validate_kernel_arguments,
};
use crate::protocol::{unfitted, validate_query};
use crate::{
    ClassificationPrediction, ClassifierModel, RegressionKernel, TrainingData, kernel_matrix,
};
use designopt_core::parallel::{WorkerCount, map_ordered};
use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use rand::{Rng, SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// Settings of [`SvmClassifier`].
#[derive(Debug, Clone)]
pub struct SvmClassifierOptions {
    /// Kernel family. Default: `RadialBasis`. `Linear` and `Polynomial` are also accepted; the polynomial kernel
    /// needs a nonnegative `coefficient`. `Sigmoid` is an input error, because it can make the dual nonconvex.
    pub kernel: RegressionKernel,
    /// Box constraint `C` of a fixed fit, positive and finite. Default: `1`.
    /// A larger value fits the training labels more closely; a smaller value gives a wider margin.
    /// A search requires the default, because it draws its own values.
    pub c: f64,
    /// Kernel coefficient of a fixed fit, positive and finite. Default: `None`, `1 / design_width`, including
    /// constant coordinates. A search requires `None`, because it draws its own values.
    pub gamma: Option<f64>,
    /// Degree of the polynomial kernel, at most `i32::MAX`. Default: `3`. Other kernels ignore it.
    pub degree: u32,
    /// Additive constant of the polynomial kernel, finite. Default: `0`. Other kernels ignore it.
    pub coefficient: f64,
    /// Center and scale each coordinate with the class-prior weights before the kernel. Default: `true`.
    pub standardize: bool,
    /// Give each represented label half of the total observation weight. Default: `true`.
    /// With `false`, the weights are only normalized to sum to one, so the majority label dominates.
    pub balance_classes: bool,
    /// Number of random log-uniform `(C, kernel_scale)` trials of the search, both in `[1e-3, 1e3]`, positive.
    /// Default: `Some(50)`. `None` selects one fixed fit with `c` and `gamma`: cheaper, but it can classify worse.
    pub hyperparameter_trials: Option<usize>,
    /// Seed of the independent search stream of each fit. Default: `0`.
    /// The search does not consume the workflow sampling stream.
    pub search_seed: u64,
    /// One-class parameter in `(0, 1]`: an upper bound on the weight fraction outside the region and a lower
    /// bound on the weight fraction of the support vectors. Default: `0.05`. Two-class fits ignore it.
    pub nu: f64,
    /// Largest accepted maximal violating pair gap of the dual, positive and finite. Default: `1e-6`.
    pub tolerance: f64,
    /// Largest number of two-variable updates of one dual solve, positive. Default: `100_000`.
    pub maximum_iterations: usize,
    /// Keep an unconverged solve and report it with `converged: false`. Default: `false`, which returns a
    /// numerical error instead.
    pub allow_nonconvergence: bool,
    /// Keep the gap of every iteration of the final fit in [`SvmFitDiagnostics::gap_history`] and the search
    /// folds in [`SvmFitDiagnostics::folds`]. Default: `false`.
    pub retain_history: bool,
    /// Validation partition of the search. Default: five stratified folds, dealt once for all trials.
    /// It has an effect only when a search runs. A search fits at most `(F + 1) * trials` times, where `F` is the
    /// fold count of one partition (one for holdout). [`SvmSearchValidation`] has the rules and the tradeoff of
    /// `repartition`.
    pub search_validation: SvmSearchValidation,
    /// Threads of the search. Default: one, the serial search on the calling thread.
    ///
    /// With more workers, the search prepares the folds of a static partition in parallel and runs several trials
    /// at the same time.
    /// The selected pair, the search score, every count, and the first error do not depend on the worker count,
    /// because all random draws happen before the trials and the trial results are applied in trial order.
    /// Tradeoff: a trial cannot use the scores of earlier trials that are still running to skip folds, so a
    /// parallel search can fit more folds than it reports in `SvmFitDiagnostics::estimator_fits`. Each running
    /// trial also holds its own fold kernel matrix.
    pub workers: WorkerCount,
}

impl Default for SvmClassifierOptions {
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
            search_validation: SvmSearchValidation::default(),
            workers: WorkerCount::ONE,
        }
    }
}

/// Validation partition of the hyperparameter search of [`SvmClassifier`].
///
/// The search fits each trial on the training part of every fold of a partition, labels the validation
/// rows of that fold, and scores the pooled labels of all validated rows. The choices differ in which rows validate:
/// - `KFold` deals the rows to `K = min(fold_count, rows)` stratified folds. It shuffles the rows of each label,
///   places the label groups one after the other (`false`, then `true`), and deals the whole sequence to the folds
///   in one continuous modulo-K order. Every row validates once. Cost: at most `K * trials` fold fits.
/// - `Holdout` keeps `m_k = min(max(floor(fraction * n_k + 0.5), 1), n_k - 1)` shuffled rows of each label `k` with
///   `n_k` rows apart, in the order `false`, `true`. Only these rows validate, and each trial trains once on the other
///   rows. Both parts keep both labels, because a search needs at least two rows of each label.
///   Cost: at most `trials` fold fits, the cheapest choice, but each score rests on fewer rows than a k-fold score.
///   For example, `fraction = 0.25` with 8 `false` and 12 `true` rows validates 2 `false` and 3 `true` rows.
/// - `Partition` uses the zero-based fold of each training row that the caller supplies, and draws no random number.
///   Every fold validates once. Cost: at most `K * trials` fold fits for `K` folds. When a search runs, the fit checks
///   it before any fit: one fold per row, folds `0` to `K - 1` without an empty fold, `K >= 2`, and both labels in the
///   training part (the rows outside the fold) of every fold.
///
/// `repartition = false` draws one partition for all trials. `repartition = true` draws a new partition for every
/// trial, in trial order, after the trial pairs. With one trial, both choices draw the same partition.
///
/// Theory: one fixed partition favors the settings that suit its particular folds. A new partition for every trial
/// averages out this partition luck, so the selected setting is more robust. But each score then mixes the quality
/// of the setting with the luck of its partition, so a reliable choice needs more trials, about twice as many.
///
/// A supplied partition fits exactly one training set, with one row count. A learning run changes the row count at
/// every update, so [`crate::train_svm_active`] rejects a supplied partition before any evaluation. The serde tags
/// `"k-fold"`, `"holdout"`, and `"partition"` name the methods.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
#[serde(tag = "method", rename_all = "kebab-case")]
pub enum SvmSearchValidation {
    /// Stratified k-fold with `min(fold_count, rows)` folds. `fold_count >= 2`.
    KFold {
        fold_count: usize,
        repartition: bool,
    },
    /// Stratified holdout: `fraction` in (0, 1) of each label validates, the other rows train.
    Holdout { fraction: f64, repartition: bool },
    /// Caller assignment: zero-based fold of each training row; every fold validates once.
    Partition { folds: Array1<usize> },
}

impl Default for SvmSearchValidation {
    /// Five stratified folds, dealt once for all trials.
    fn default() -> Self {
        Self::KFold {
            fold_count: 5,
            repartition: false,
        }
    }
}

/// Dual-solve evidence of the final fit of [`SvmClassifier`] and the work of its search.
///
/// Convergence describes the dual solve, not predictive accuracy.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct SvmFitDiagnostics {
    /// True when the convergence certificate holds: a feasible point near the final coefficients has a
    /// Karush-Kuhn-Tucker (KKT) gap within the tolerance, after the rounding allowance of the recomputed scores and
    /// of `equality_residual`. See [`crate::SupportVectorSurrogate`] for the certificate.
    pub converged: bool,
    /// Two-variable updates of the final dual solve.
    pub iterations: usize,
    /// Final maximal violating pair gap of the stored coefficients, from scores recomputed with compensated sums.
    pub kkt_gap: f64,
    /// Final dual objective: `sum(alpha) - 0.5 alpha'Q alpha` (maximized) for two classes, and
    /// `0.5 alpha'K alpha` (minimized) for one class.
    pub dual_objective: f64,
    /// Size of the equality residual of the stored coefficients: `|sum(y alpha)|` for two classes, and
    /// `|sum(alpha) - sum(prior weights)|` for one class. The sum is exact and then rounded once, so zero means
    /// exactly zero.
    pub equality_residual: f64,
    /// The label of a one-class fit, or `None` for a two-class fit.
    pub one_class_label: Option<bool>,
    /// Gap before each update, after each feasibility repair, and at the end of the final dual solve.
    /// `None` unless [`SvmClassifierOptions::retain_history`] is set.
    pub gap_history: Option<Vec<f64>>,
    /// Training rows with a positive dual coefficient.
    pub support_vectors: usize,
    /// Box constraint `C` of the final fit, or `None` for a one-class fit.
    pub box_constraint: Option<f64>,
    /// Kernel scale `gamma^(-1/2)` of the final fit.
    pub kernel_scale: f64,
    /// Balanced accuracy of the selected pair in the search, in `[0, 1]`, or `None` when no search ran.
    pub search_score: Option<f64>,
    /// Balanced accuracy of the final fit on its training rows, weighted by the observation weights, in `[0, 1]`.
    /// A value below one shows a fit that does not reproduce every training label. `None` for a one-class fit.
    pub training_score: Option<f64>,
    /// Search trials that ran; zero when no search ran. It can be below the trial budget (see the early stops of
    /// [`SvmClassifier`]).
    pub search_trials: usize,
    /// Fold fits of the serial search, plus one fit on all rows per tied best pair (one fit without a search): at
    /// most `(F + 1) * trials`, where `F` is the fold count of one partition of
    /// [`SvmClassifierOptions::search_validation`] (one for holdout). Extra fold fits of a parallel search are not
    /// counted. A learning run counts this whole fit as one model fit.
    pub estimator_fits: usize,
    /// Optional fold per supplied row, including zero-weight rows, kept with `retain_history` when a search runs.
    /// A static k-fold or supplied partition gives the zero-based fold of each row. A static holdout gives `0` for a
    /// validation row and `1` for a training-only row. `repartition = true` gives `None`, because each trial has its
    /// own partition.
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

/// Support-vector machine (SVM) classifier of Boolean labels, with a one-class mode for rows of one label.
///
/// With both labels present, a fit solves the two-class C-SVM. With one label only, it solves a one-class SVM that
/// describes the region that the rows occupy, so a classifier exists before the other label appears.
///
/// # Theory
///
/// The two-class SVM finds the decision function `f(x) = sum_i y_i alpha_i K(x, x_i) + offset`, with `y_i = +1` for
/// true and `-1` for false, that separates the labels with the largest margin in the feature space of the kernel.
/// The box constraint `C` bounds each dual coefficient `alpha_i`, and so trades the margin width against training
/// errors. The one-class SVM (Schoelkopf et al. 2001) separates the rows from the origin in the feature space;
/// `nu` bounds the fraction of weight outside the region. Both duals are solved by sequential minimal optimization
/// (SMO) on maximal violating pairs, with the convergence certificate of [`crate::SupportVectorSurrogate`].
///
/// Class priors: by default each label receives half of the total observation weight, so a rare label is not
/// ignored. The two-class penalty of row `i` is `C * rows * prior_i`. The center and the sample variance of the
/// standardization use the prior weights, with the denominator `1 - sum(prior^2)`; an exactly constant coordinate
/// keeps its constant as center and unit scale. Each fit, including each search fold, computes its prior, center,
/// and scale from its training rows only, so validation rows never set these values.
///
/// # Hyperparameter search
///
/// The search draws `hyperparameter_trials` pairs of box constraint `C` and kernel scale `s = gamma^(-1/2)`,
/// log-uniform in `[1e-3, 1e3]`, from its own ChaCha8 stream. It scores each pair by balanced accuracy: the
/// average of the two pooled out-of-fold label recalls, weighted by the observation weights of the validated rows,
/// also when `balance_classes` is false. Balanced accuracy does not reward
/// predicting the majority label. The search runs only when the minority label has at least two rows.
///
/// Every pair whose score ties the best score (within `1e-12`) is refitted on all rows. The fit keeps the refit with
/// the best balanced accuracy on its training rows (the same tolerance), then the larger `C`, then the first trial.
/// With few rows, many pairs reach the same score, often 1, and some of them, such as a very small `C` with a large
/// kernel scale, label every row alike after the refit. The training accuracy exposes such a pair, and a larger `C`
/// follows the training labels more closely. Tradeoff: each tied pair costs one more fit, and the selected pair can
/// differ from the first best trial.
///
/// Two early stops save fits without changing the tied pairs or their scores. The search stops when no later trial
/// can reach a tie with the best score. With one partition for all trials, this happens only when the trials run
/// out. A trial stops before a fold when even correct labels on all its validated rows not yet labeled cannot reach
/// a tie; this is a true bound, because the score adds nonnegative weights. A skipped fold fit does not run, so it
/// cannot return an error.
///
/// # Examples
///
/// ```
/// use designopt_surrogate::{ClassifierModel, SvmClassifier, SvmClassifierOptions};
/// use ndarray::array;
///
/// let samples = array![[0.0], [0.1], [0.2], [0.8], [0.9], [1.0]];
/// let labels = array![false, false, false, true, true, true];
/// let options = SvmClassifierOptions { hyperparameter_trials: None, ..Default::default() };
/// let mut classifier = SvmClassifier::new(options);
/// classifier.fit(samples.view(), labels.view(), None)?;
/// let prediction = classifier.classify(array![[0.05], [0.95]].view())?;
/// assert_eq!(prediction.labels, array![false, true]);
/// # Ok::<(), designopt_surrogate::DesignOptError>(())
/// ```
#[derive(Debug, Clone, Default)]
pub struct SvmClassifier {
    /// Settings of the next fit.
    pub options: SvmClassifierOptions,
    fitted: Option<SvmFit>,
    /// Evidence of the last successful fit, or `None` before the first fit.
    pub diagnostics: Option<SvmFitDiagnostics>,
}

impl SvmClassifier {
    /// Return an unfitted classifier with these settings.
    pub fn new(options: SvmClassifierOptions) -> Self {
        Self {
            options,
            ..Self::default()
        }
    }

    /// Borrow the support vectors in original coordinates, one per row, or `None` before the first fit.
    pub fn support_vectors(&self) -> Option<&Array2<f64>> {
        self.fitted.as_ref().map(|fit| &fit.original_support)
    }

    /// Borrow the weighted center of each coordinate, or `None` before the first fit.
    pub fn center(&self) -> Option<&Array1<f64>> {
        self.fitted.as_ref().map(|fit| &fit.mean)
    }

    /// Borrow the positive scale of each coordinate, or `None` before the first fit.
    pub fn scale(&self) -> Option<&Array1<f64>> {
        self.fitted.as_ref().map(|fit| &fit.scale)
    }

    /// Return the `(C, gamma)` pair that the last fit selected by its hyperparameter search.
    /// Return None before fitting and after a fit without search (fixed pair, one class, or a minority below two).
    pub(crate) fn searched_pair(&self) -> Option<(f64, f64)> {
        let fit = self.fitted.as_ref()?;
        let diagnostics = self.diagnostics.as_ref()?;
        if diagnostics.search_trials == 0 {
            return None;
        }
        Some((diagnostics.box_constraint?, fit.gamma))
    }

    /// Fit designs and Boolean labels, with optional nonnegative row weights.
    ///
    /// Inputs: finite designs, one per row, with at least one row and one column; one label per row; and optional
    /// weights, one per row. Every represented label needs a positive total weight. A zero-weight row does not
    /// enter the dual, but it keeps its search fold slot and counts in `rows` of the two-class penalty.
    /// The search draws the C values, the kernel scales, and then the partitions of `options.search_validation`.
    /// A static partition prepares each fold once for all trials; it keeps the kernel inputs of all folds when they
    /// need at most 128 MiB. A failed fit leaves the last successful fit unchanged.
    ///
    /// # Errors
    ///
    /// - `InvalidInput` for an option outside its domain (see [`SvmClassifierOptions`]), empty or nonfinite designs,
    ///   misaligned labels, invalid weights, or a label without positive total weight. Also, when both labels are
    ///   present and `hyperparameter_trials` is set, for `c` other than 1 or `gamma` set, for a supplied partition
    ///   that breaks the rules of [`SvmSearchValidation::Partition`], for a fold whose training part or validated
    ///   rows give a label no positive weight, or for a fit count that overflows. These checks run before any fit.
    /// - `Numerical` when a dual solve does not converge and `allow_nonconvergence` is false, or when the
    ///   arithmetic is not finite.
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
        // The selected refit of a search, with its training accuracy.
        let mut refit = None;
        let mut retained_folds = None;
        let mut estimator_fits = 1usize;
        let mut search_trials = 0;
        if minority >= 2
            && let Some(trials) = self.options.hyperparameter_trials
        {
            let validation = &self.options.search_validation;
            // Validation folds of one partition: K for k-fold and supplied partitions, one for holdout.
            let count = match validation {
                SvmSearchValidation::KFold { fold_count, .. } => (*fold_count).min(labels.len()),
                SvmSearchValidation::Holdout { .. } => 1,
                SvmSearchValidation::Partition { folds } => supplied_fold_count(folds, labels)?,
            };
            // The budget must be representable, although early stops can leave part of it unused.
            trials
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
            // The partitions follow the trial pairs and precede every fit. Their label weights are checked here.
            let partitions = search_assignments(validation, labels, trials, &mut generator)
                .into_iter()
                .map(|assignment| SearchPartition::new(assignment, count, labels, weights.view()))
                .collect::<Result<Vec<_>>>()?;
            // One partition serves every trial, or each trial has its own.
            let partition_of = |trial: usize| match partitions.as_slice() {
                [partition] => partition,
                _ => &partitions[trial],
            };
            let later_largest = later_largest_scores(&partitions, trials);
            let inputs = SearchInputs {
                samples,
                labels,
                weights: weights.view(),
                options: &self.options,
            };
            let workers = self.options.workers;
            // A static partition prepares its folds once, for all trials. The folds share no state, so they are
            // prepared independently. A trial with its own partition prepares its folds itself.
            let prepared = match partitions.as_slice() {
                [partition] => {
                    let cache_inputs =
                        search_cache_bytes(&partition.assignment, weights.view(), partition.folds)
                            <= SVM_SEARCH_CACHE_BYTES;
                    let fold_indices: Vec<usize> = (0..partition.folds).collect();
                    Some(map_ordered(workers, &fold_indices, |_, &fold| {
                        SearchFold::new(&inputs, &partition.assignment, fold, cache_inputs)
                    }))
                }
                _ => None,
            };
            let mut fold_fits = 0_usize;
            let mut best = f64::NEG_INFINITY;
            // Every completed trial and its score, for the tie-break.
            let mut completed: Vec<(usize, f64)> = Vec::new();
            let mut first = 0;
            'search: while first < trials {
                // The trials only read the partitions and the prepared folds, so they are independent. Each trial
                // bounds its folds by the scores of the finished earlier trials. With one worker, this is the serial
                // search.
                let round = SearchRound::new(first, trials, best);
                let indices: Vec<usize> = (first..trials).collect();
                let outcomes = map_ordered(workers, &indices, |_, &trial| {
                    round.run(trial, |bound| {
                        run_search_trial(
                            &inputs,
                            partition_of(trial),
                            prepared.as_deref(),
                            penalties[trial],
                            scales[trial].powi(-2),
                            bound,
                        )
                    })
                });
                // Apply the trials in trial order with the bound of the serial search.
                for (&trial, outcome) in indices.iter().zip(outcomes) {
                    let Some(outcome) = outcome else {
                        // A failed earlier trial stopped this round. The serial search reaches this trial,
                        // so the failure was in a fold that the serial bound skips: start a new round here.
                        first = trial;
                        continue 'search;
                    };
                    search_trials += 1;
                    let (fits, trial_score) = outcome.replay(best)?;
                    fold_fits += fits;
                    if let Some(trial_score) = trial_score {
                        best = best.max(trial_score);
                        completed.push((trial, trial_score));
                    }
                    if later_largest[trial] < best - SVM_SCORE_TIE_TOLERANCE {
                        break 'search;
                    }
                }
                break;
            }
            // Refit the tied best pairs on all rows. Each entry: trial, training accuracy, and the refit.
            let mut refits = Vec::new();
            for &(trial, trial_score) in &completed {
                if trial_score >= best - SVM_SCORE_TIE_TOLERANCE {
                    let fitted = fit_fixed_svm(
                        samples,
                        labels,
                        weights.view(),
                        &self.options,
                        penalties[trial],
                        scales[trial].powi(-2),
                    )?;
                    let accuracy = training_score(&fitted.0, samples, labels, weights.view())?;
                    refits.push((trial, trial_score, accuracy, fitted));
                }
            }
            estimator_fits = fold_fits + refits.len();
            // Keep the best training accuracy (within the tie tolerance), then the larger C, then the first trial.
            let most_accurate = refits
                .iter()
                .map(|refit| refit.2)
                .fold(f64::NEG_INFINITY, f64::max);
            let mut selected: Option<(usize, f64, f64, (SvmFit, SvmFitDiagnostics))> = None;
            for candidate in refits {
                let accurate = candidate.2 >= most_accurate - SVM_SCORE_TIE_TOLERANCE;
                let larger_c = selected
                    .as_ref()
                    .is_none_or(|chosen| penalties[candidate.0] > penalties[chosen.0]);
                if accurate && larger_c {
                    selected = Some(candidate);
                }
            }
            let (trial, trial_score, accuracy, fitted) =
                selected.expect("a search completes at least the trial with the best score");
            score = Some(trial_score);
            c = penalties[trial];
            gamma = scales[trial].powi(-2);
            refit = Some((fitted, accuracy));
            let repartition = matches!(
                validation,
                SvmSearchValidation::KFold {
                    repartition: true,
                    ..
                } | SvmSearchValidation::Holdout {
                    repartition: true,
                    ..
                }
            );
            if self.options.retain_history && !repartition {
                retained_folds = partitions
                    .into_iter()
                    .next()
                    .map(|partition| partition.assignment);
            }
        }
        let ((fit, mut diagnostics), accuracy) = match refit {
            Some((fitted, accuracy)) => (fitted, Some(accuracy)),
            None => {
                let fitted =
                    fit_fixed_svm(samples, labels, weights.view(), &self.options, c, gamma)?;
                let accuracy = match fitted.0.one_class_label {
                    Some(_) => None,
                    None => Some(training_score(&fitted.0, samples, labels, weights.view())?),
                };
                (fitted, accuracy)
            }
        };
        diagnostics.box_constraint = fit.one_class_label.is_none().then_some(c);
        diagnostics.kernel_scale = gamma.sqrt().recip();
        diagnostics.search_score = score;
        diagnostics.training_score = accuracy;
        diagnostics.search_trials = search_trials;
        diagnostics.estimator_fits = estimator_fits;
        diagnostics.folds = retained_folds;
        self.fitted = Some(fit);
        self.diagnostics = Some(diagnostics);
        Ok(())
    }
}

impl ClassifierModel for SvmClassifier {
    /// Return the labels and finite decisions of finite query rows; a larger decision favors true.
    ///
    /// A two-class model labels a zero decision true. A one-class model gives its own label to the rows inside its
    /// region, boundary included, and the other label to the rest. The prediction has no probability.
    fn classify(&self, samples: ArrayView2<'_, f64>) -> Result<ClassificationPrediction> {
        classify_svm(self.fitted.as_ref().ok_or_else(unfitted)?, samples)
    }
}

/// Return a new [`SvmClassifier`] fitted to unweighted designs and labels.
///
/// # Errors
///
/// The errors of [`SvmClassifier::fit`].
pub fn train_svm_classifier(
    samples: ArrayView2<'_, f64>,
    labels: ArrayView1<'_, bool>,
    options: SvmClassifierOptions,
) -> Result<SvmClassifier> {
    let mut classifier = SvmClassifier::new(options);
    classifier.fit(samples, labels, None)?;
    Ok(classifier)
}

/// Assign `n` Boolean labels to `min(5, n)` stratified folds, the default partition of the SVM search.
///
/// The dealing rule is that of [`SvmSearchValidation::KFold`]. Output: the zero-based fold of each row.
///
/// # Errors
///
/// `InvalidInput` for empty labels.
pub fn svm_stratified_folds(
    labels: ArrayView1<'_, bool>,
    rng: &mut impl rand::Rng,
) -> Result<Array1<usize>> {
    if labels.is_empty() {
        return Err(DesignOptError::InvalidInput(
            "SVM folds need nonempty labels".into(),
        ));
    }
    Ok(deal_stratified_folds(labels, 5, rng))
}

/// Assign nonempty Boolean labels to `K = min(fold_count, n)` stratified folds, `fold_count >= 1`.
///
/// Behavior: shuffle the rows of each label (`false`, then `true`), concatenate the label groups, and deal the whole
/// sequence to the folds in one continuous modulo-K order. Output: the zero-based fold of each supplied row.
///
/// Theory: the rows of one label occupy consecutive positions, and the modulo-K dealing never gives two consecutive
/// positions to one fold when `K >= 2`. So when every label has at least two rows, no fold holds every row of a label,
/// and every training part keeps both labels. A label with fewer rows than folds is absent from some validation
/// folds; the pooled score of the search tolerates that.
fn deal_stratified_folds(
    labels: ArrayView1<'_, bool>,
    fold_count: usize,
    rng: &mut impl rand::Rng,
) -> Array1<usize> {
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
        folds[row] = position % labels.len().min(fold_count);
    }
    folds
}

/// Draw a stratified holdout split as a one-fold assignment: `0` for a validation row, `1` for a training-only row.
///
/// Behavior: for each label in the order `false`, `true`, shuffle the rows of that label and take the first
/// `m_k = min(max(floor(fraction * n_k + 0.5), 1), n_k - 1)` as validation rows, computed in `f64`.
/// Inputs: labels with at least two rows of each label, and `fraction` in `(0, 1)`. The bounds then keep at least one
/// validation row and one training row of each label, so both parts hold both labels.
fn stratified_holdout(
    labels: ArrayView1<'_, bool>,
    fraction: f64,
    rng: &mut impl rand::Rng,
) -> Array1<usize> {
    let mut assignment = Array1::ones(labels.len());
    for label in [false, true] {
        let mut members: Vec<usize> = (0..labels.len())
            .filter(|&row| labels[row] == label)
            .collect();
        members.shuffle(rng);
        let rounded = (fraction * members.len() as f64 + 0.5).floor() as usize;
        let count = rounded.clamp(1, members.len() - 1);
        for &row in &members[..count] {
            assignment[row] = 0;
        }
    }
    assignment
}

/// Draw the fold assignments of one search, after the trial pairs and before any fit.
///
/// Inputs: the validation choice, the labels (each label with at least two rows), the positive trial count, and the
/// search stream. Output: one assignment for all trials, or one per trial in trial order with `repartition = true`.
/// A supplied partition draws nothing. The default choice consumes the draws of one `svm_stratified_folds` call, so
/// the default search draws the folds of that function.
fn search_assignments(
    validation: &SvmSearchValidation,
    labels: ArrayView1<'_, bool>,
    trials: usize,
    rng: &mut impl rand::Rng,
) -> Vec<Array1<usize>> {
    let draws = |repartition: bool| if repartition { trials } else { 1 };
    match validation {
        SvmSearchValidation::KFold {
            fold_count,
            repartition,
        } => (0..draws(*repartition))
            .map(|_| deal_stratified_folds(labels, *fold_count, rng))
            .collect(),
        SvmSearchValidation::Holdout {
            fraction,
            repartition,
        } => (0..draws(*repartition))
            .map(|_| stratified_holdout(labels, *fraction, rng))
            .collect(),
        SvmSearchValidation::Partition { folds } => vec![folds.clone()],
    }
}

/// Check a supplied fold assignment when a search runs, and return its fold count `K`.
///
/// Rules, in this order: one fold per training row; folds numbered `0` to `K - 1` with every fold nonempty; `K >= 2`;
/// and both labels in the training part (the rows outside the fold) of every fold. Each broken rule returns
/// `InvalidInput` with the message of that rule.
fn supplied_fold_count(folds: &Array1<usize>, labels: ArrayView1<'_, bool>) -> Result<usize> {
    let invalid = |message: &str| Err(DesignOptError::InvalidInput(message.into()));
    if folds.len() != labels.len() {
        return invalid("search partition must hold one fold per training row");
    }
    let gaps = "search partition folds must be numbered from zero without gaps";
    // At most one fold per row can be nonempty, so a fold number at or above the row count leaves a gap.
    let largest = folds.iter().copied().max().unwrap_or(0);
    if largest >= folds.len() {
        return invalid(gaps);
    }
    // Rows of each label in each fold.
    let mut members = vec![[0_usize; 2]; largest + 1];
    for (row, &fold) in folds.iter().enumerate() {
        members[fold][usize::from(labels[row])] += 1;
    }
    if members.iter().any(|fold| fold[0] + fold[1] == 0) {
        return invalid(gaps);
    }
    if members.len() < 2 {
        return invalid("search partition needs at least two folds");
    }
    let positives = labels.iter().filter(|&&label| label).count();
    let totals = [labels.len() - positives, positives];
    // A training part lacks a label when its fold holds every row of that label.
    if members
        .iter()
        .any(|fold| fold[0] == totals[0] || fold[1] == totals[1])
    {
        return invalid("search partition must leave both labels in every training part");
    }
    Ok(members.len())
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

/// Fold-local preprocessing of one training row set. It does not depend on C or gamma.
struct PreparedRows {
    /// Normalized class-prior weights of all supplied rows.
    prior: Array1<f64>,
    /// Weighted column center and positive column scale.
    mean: Array1<f64>,
    scale: Array1<f64>,
    /// Supplied rows with positive weight. Only these rows enter the dual.
    active: Vec<usize>,
    /// Original and standardized coordinates of the active rows.
    x: Array2<f64>,
    centers: Array2<f64>,
    /// Labels of the active rows as +1 or -1.
    y: Array1<f64>,
    /// The label of a one-class fit, or None when both labels are present.
    one_class_label: Option<bool>,
    /// Count of supplied rows, including zero-weight rows. It sets the two-class penalty multiplier.
    rows: usize,
}

/// Compute the class prior, the weighted standardization, and the active rows of one training row set.
///
/// Inputs: finite rows, their labels, nonnegative weights, and the options. Output: the prepared rows, or the
/// errors of the prior and of the standardization. The two-class dual later needs C, and the kernel needs gamma.
fn prepare_rows(
    samples: ArrayView2<'_, f64>,
    labels: ArrayView1<'_, bool>,
    weights: ArrayView1<'_, f64>,
    options: &SvmClassifierOptions,
) -> Result<PreparedRows> {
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
    Ok(PreparedRows {
        prior,
        mean,
        scale,
        active,
        x,
        centers,
        y: target.mapv(|value| if value { 1.0 } else { -1.0 }),
        one_class_label,
        rows: samples.nrows(),
    })
}

/// Dual solution of prepared rows: the support rows among the active rows, their signed coefficients, and the offset.
struct SvmDual {
    support: Vec<usize>,
    coefficients: Array1<f64>,
    offset: f64,
    diagnostics: SvmFitDiagnostics,
}

/// Solve the one-class or two-class dual of prepared rows with their exactly symmetric kernel and box constraint `c`.
///
/// Inputs: prepared rows, the kernel matrix of their active rows, the options, and positive finite `c` (two-class only).
/// Output: support positions in the active rows, signed coefficients, the offset, and solver diagnostics.
fn solve_prepared(
    prepared: &PreparedRows,
    kernel: ArrayView2<'_, f64>,
    options: &SvmClassifierOptions,
    c: f64,
) -> Result<SvmDual> {
    let (alpha, offset, mut diagnostics) = if prepared.one_class_label.is_some() {
        solve_one_class(
            kernel,
            prepared.prior.select(Axis(0), &prepared.active).view(),
            options,
        )?
    } else {
        let upper = prepared
            .prior
            .select(Axis(0), &prepared.active)
            .mapv(|weight| c * prepared.rows as f64 * weight);
        if !upper.iter().all(|value| value.is_finite() && *value > 0.0) {
            return Err(DesignOptError::InvalidInput(
                "SVM weighted penalties must be positive and finite".into(),
            ));
        }
        solve_two_class(kernel, prepared.y.view(), upper.view(), options)?
    };
    let support: Vec<usize> = (0..alpha.len()).filter(|&row| alpha[row] > 0.0).collect();
    let coefficients = Array1::from_iter(support.iter().map(|&row| {
        if prepared.one_class_label.is_some() {
            alpha[row]
        } else {
            alpha[row] * prepared.y[row]
        }
    }));
    diagnostics.one_class_label = prepared.one_class_label;
    diagnostics.support_vectors = support.len();
    Ok(SvmDual {
        support,
        coefficients,
        offset,
        diagnostics,
    })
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
    let prepared = prepare_rows(samples, labels, weights, options)?;
    let kernel = self_kernel_matrix(
        prepared.centers.view(),
        options.kernel,
        gamma,
        options.degree,
        options.coefficient,
    )?;
    let dual = solve_prepared(&prepared, kernel.view(), options, c)?;
    Ok((
        SvmFit {
            options: options.clone(),
            centers: prepared.centers.select(Axis(0), &dual.support),
            original_support: prepared.x.select(Axis(0), &dual.support),
            coefficients: dual.coefficients,
            offset: dual.offset,
            gamma,
            mean: prepared.mean,
            scale: prepared.scale,
            one_class_label: prepared.one_class_label,
        },
        dual.diagnostics,
    ))
}

/// Largest difference of two balanced accuracies that the search treats as a tie. Equal accuracies can differ in the
/// last bits, because the pooled sums of different row sets round differently.
const SVM_SCORE_TIE_TOLERANCE: f64 = 1e-12;

/// Return the balanced accuracy of a two-class fit on its training rows, weighted by the observation weights.
///
/// Inputs: the fit, its training rows, labels, and nonnegative weights. Output: the pooled weight of the correctly
/// labeled rows, where each label has total weight one half, in `[0, 1]`. Only positive-weight rows are classified,
/// because zero-weight rows did not enter the fit. Errors: those of the classification.
fn training_score(
    fit: &SvmFit,
    samples: ArrayView2<'_, f64>,
    labels: ArrayView1<'_, bool>,
    weights: ArrayView1<'_, f64>,
) -> Result<f64> {
    let active: Vec<usize> = (0..labels.len())
        .filter(|&row| weights[row] > 0.0)
        .collect();
    let active_labels = labels.select(Axis(0), &active);
    let predicted = classify_svm(fit, samples.select(Axis(0), &active).view())?.labels;
    let pooled = class_prior_weights(
        active_labels.view(),
        weights.select(Axis(0), &active).view(),
        true,
    )?;
    let correct: Vec<bool> = (0..active.len())
        .map(|row| predicted[row] == active_labels[row])
        .collect();
    // The pooled sum can round just above one.
    Ok(pooled_score(pooled.view(), &correct).min(1.0))
}

/// Largest total byte count of the gamma-independent kernel inputs that one search keeps for all its folds: 128 MiB.
/// A larger search evaluates each fold kernel again for every trial, which needs the same values and less memory.
const SVM_SEARCH_CACHE_BYTES: usize = 128 << 20;

/// Estimate the bytes of the kernel inputs of all search folds: active training rows squared, plus validation
/// rows times active training rows, per fold. Saturating arithmetic reports an unrepresentable size as `usize::MAX`.
fn search_cache_bytes(folds: &Array1<usize>, weights: ArrayView1<'_, f64>, count: usize) -> usize {
    (0..count).fold(0_usize, |total, fold| {
        let valid = folds.iter().filter(|&&value| value == fold).count();
        let active = (0..folds.len())
            .filter(|&row| folds[row] != fold && weights[row] > 0.0)
            .count();
        let entries = active
            .saturating_mul(active)
            .saturating_add(valid.saturating_mul(active));
        total.saturating_add(entries.saturating_mul(std::mem::size_of::<KernelInput>()))
    })
}

/// Rows, labels, weights, and options that every trial of one search reads.
#[derive(Clone, Copy)]
struct SearchInputs<'a> {
    samples: ArrayView2<'a, f64>,
    labels: ArrayView1<'a, bool>,
    /// Nonnegative observation weights of all supplied rows (ones without caller weights).
    weights: ArrayView1<'a, f64>,
    options: &'a SvmClassifierOptions,
}

/// One validation partition of the search, with the score weights of its validated rows.
struct SearchPartition {
    /// Fold of each supplied row. Fold `f < folds` validates the rows with `assignment == f` and trains on all other
    /// rows. A holdout has one fold: `0` marks a validation row and `1` a training-only row.
    assignment: Array1<usize>,
    /// Number of validation folds `F`: `K` for k-fold and supplied partitions, one for holdout.
    folds: usize,
    /// True for each row that a fold validates.
    validated: Vec<bool>,
    /// Pooled score weights: the class-prior weights of the validated rows, so each label has total mass one half
    /// among them. Training-only rows have weight zero.
    pooled: Array1<f64>,
    /// Largest possible trial score: the sum of the pooled weights of all validated rows.
    largest_score: f64,
}

impl SearchPartition {
    /// Check the label weights of one drawn partition and compute its pooled score weights.
    ///
    /// Inputs: the fold of each row, the number of validation folds, the labels, and the nonnegative weights of all
    /// rows. Output: the partition. Error: `InvalidInput("each label class needs a positive total sample weight")`
    /// when the training part of a fold, or the validated rows together, give a label no positive weight.
    /// The search checks every partition before any fit, so such a partition never reaches a fit.
    ///
    /// A label has a positive total weight among some rows exactly when one of these rows has a positive weight,
    /// because the weights are finite and nonnegative. The check therefore counts positive-weight rows, without sums.
    fn new(
        assignment: Array1<usize>,
        folds: usize,
        labels: ArrayView1<'_, bool>,
        weights: ArrayView1<'_, f64>,
    ) -> Result<Self> {
        // Positive-weight rows of each label in each validation fold, and in all rows.
        let mut in_fold = vec![[0_usize; 2]; folds];
        let mut total = [0_usize; 2];
        for row in 0..labels.len() {
            if weights[row] > 0.0 {
                let label = usize::from(labels[row]);
                total[label] += 1;
                if assignment[row] < folds {
                    in_fold[assignment[row]][label] += 1;
                }
            }
        }
        let validated_count = in_fold
            .iter()
            .fold([0, 0], |sum, fold| [sum[0] + fold[0], sum[1] + fold[1]]);
        let training_lacks = in_fold
            .iter()
            .any(|fold| total[0] == fold[0] || total[1] == fold[1]);
        if training_lacks || validated_count.contains(&0) {
            return Err(DesignOptError::InvalidInput(
                "each label class needs a positive total sample weight".into(),
            ));
        }
        let validated: Vec<bool> = assignment.iter().map(|&fold| fold < folds).collect();
        let masked = Array1::from_shape_fn(labels.len(), |row| {
            if validated[row] { weights[row] } else { 0.0 }
        });
        let pooled = class_prior_weights(labels, masked.view(), true)?;
        let largest_score = pooled_score(pooled.view(), &validated);
        Ok(Self {
            assignment,
            folds,
            validated,
            pooled,
            largest_score,
        })
    }
}

/// Return, for each trial, the largest possible score of all later trials.
///
/// The search stops after trial `t` when this value lies below a tie with its best score, because no later trial can
/// then tie the best score. With one partition for all trials, every entry is the largest score of that partition, the stop
/// rule of a static search. With one partition per trial, the entry after the last trial is negative infinity.
fn later_largest_scores(partitions: &[SearchPartition], trials: usize) -> Vec<f64> {
    if let [partition] = partitions {
        return vec![partition.largest_score; trials];
    }
    let mut later = vec![f64::NEG_INFINITY; trials];
    for trial in (0..trials.saturating_sub(1)).rev() {
        later[trial] = later[trial + 1].max(partitions[trial + 1].largest_score);
    }
    later
}

/// Trial-independent data of one search fold. A static partition computes it once, before the first trial.
///
/// The prepared training rows and the gamma-independent kernel inputs ([`KernelInput`]) are the same for every
/// trial, because only C and gamma change between trials. [`kernel_value`] finishes each entry for the trial gamma
/// with the expression of [`kernel_matrix`], so every fit sees the kernel values of a fit without this cache.
/// The data is read-only during the trials, so several trials can share it.
struct SearchFold {
    /// Validation rows of the fold, in supplied-row order.
    valid: Vec<usize>,
    prepared: PreparedRows,
    /// Kernel inputs between active training rows, or None above the cache budget.
    training_inputs: Option<Array2<KernelInput>>,
    /// Standardized validation rows and their kernel inputs against the active training rows (None above the
    /// budget), or the error of their standardization. Each classification returns this error after its dual solve,
    /// as a fit without this cache does. This keeps the order of the errors.
    validation: Result<(Array2<f64>, Option<Array2<KernelInput>>)>,
}

impl SearchFold {
    /// Select and prepare the training rows of one fold, and compute their kernel inputs when `cache_inputs` is true.
    ///
    /// Inputs: all supplied rows, labels, weights, and options, the fold of each row, the fold index, and the cache
    /// decision. The fold validates the rows with `folds[row] == fold` and trains on all other rows. Output: the fold
    /// data, or the errors of [`prepare_rows`]. The fold data keeps the standardization error of its validation rows
    /// instead of returning it (see `SearchFold::validation`).
    fn new(
        inputs: &SearchInputs<'_>,
        folds: &Array1<usize>,
        fold: usize,
        cache_inputs: bool,
    ) -> Result<Self> {
        let SearchInputs {
            samples,
            labels,
            weights,
            options,
        } = *inputs;
        let train: Vec<usize> = (0..labels.len())
            .filter(|&row| folds[row] != fold)
            .collect();
        let valid: Vec<usize> = (0..labels.len())
            .filter(|&row| folds[row] == fold)
            .collect();
        let prepared = prepare_rows(
            samples.select(Axis(0), &train).view(),
            labels.select(Axis(0), &train).view(),
            weights.select(Axis(0), &train).view(),
            options,
        )?;
        let training_inputs = cache_inputs.then(|| {
            let centers = prepared.centers.view();
            let count = centers.nrows();
            // Exact symmetry: compute j <= i and copy the input to (j, i), as `self_kernel_matrix` does.
            let mut inputs = Array2::from_elem((count, count), KernelInput::Dot(0.0));
            for i in 0..count {
                for j in 0..=i {
                    let input = kernel_input(centers.row(i), centers.row(j), options.kernel);
                    inputs[[i, j]] = input;
                    inputs[[j, i]] = input;
                }
            }
            inputs
        });
        let validation = validation_rows(
            samples,
            &valid,
            &prepared,
            options,
            training_inputs.is_some(),
        );
        Ok(Self {
            valid,
            prepared,
            training_inputs,
            validation,
        })
    }

    /// Fit one trial pair on the training rows of the fold and label its validation rows.
    ///
    /// Inputs: the options and the trial C and gamma. Output: one label per validation row, or the errors of a fixed
    /// fit followed by its classification, in the same order.
    fn classify_trial(
        &self,
        options: &SvmClassifierOptions,
        c: f64,
        gamma: f64,
    ) -> Result<Array1<bool>> {
        let prepared = &self.prepared;
        let centers = prepared.centers.view();
        let kernel = match &self.training_inputs {
            Some(inputs) => {
                validate_kernel_arguments(
                    centers,
                    centers,
                    gamma,
                    options.degree,
                    options.coefficient,
                )?;
                finite_kernel(inputs.mapv(|input| {
                    kernel_value(
                        input,
                        options.kernel,
                        gamma,
                        options.degree,
                        options.coefficient,
                    )
                }))?
            }
            None => self_kernel_matrix(
                centers,
                options.kernel,
                gamma,
                options.degree,
                options.coefficient,
            )?,
        };
        let dual = solve_prepared(prepared, kernel.view(), options, c)?;
        let (standardized, inputs) = self.validation.as_ref().map_err(Clone::clone)?;
        let support = prepared.centers.select(Axis(0), &dual.support);
        let decision_kernel = match inputs {
            Some(inputs) => {
                validate_kernel_arguments(
                    standardized.view(),
                    support.view(),
                    gamma,
                    options.degree,
                    options.coefficient,
                )?;
                finite_kernel(Array2::from_shape_fn(
                    (standardized.nrows(), dual.support.len()),
                    |(v, s)| {
                        kernel_value(
                            inputs[[v, dual.support[s]]],
                            options.kernel,
                            gamma,
                            options.degree,
                            options.coefficient,
                        )
                    },
                ))?
            }
            None => kernel_matrix(
                standardized.view(),
                support.view(),
                options.kernel,
                gamma,
                options.degree,
                options.coefficient,
            )?,
        };
        Ok(svm_decision(
            decision_kernel,
            &dual.coefficients,
            dual.offset,
            prepared.one_class_label,
        )?
        .labels)
    }
}

/// Standardize the validation rows of one fold and compute their kernel inputs against the active training rows.
///
/// Inputs: all supplied rows, the validation rows, the prepared training rows, the options, and `with_inputs`, true
/// when the search keeps kernel inputs. Output: the standardized rows and their inputs (None without the cache), or
/// the error of the query check or of the standardization.
fn validation_rows(
    samples: ArrayView2<'_, f64>,
    valid: &[usize],
    prepared: &PreparedRows,
    options: &SvmClassifierOptions,
    with_inputs: bool,
) -> Result<(Array2<f64>, Option<Array2<KernelInput>>)> {
    let rows = samples.select(Axis(0), valid);
    validate_query(rows.view(), prepared.mean.len())?;
    let standardized = transform(rows.view(), &prepared.mean, &prepared.scale)?;
    let centers = prepared.centers.view();
    let inputs = with_inputs.then(|| {
        Array2::from_shape_fn((standardized.nrows(), centers.nrows()), |(v, t)| {
            kernel_input(standardized.row(v), centers.row(t), options.kernel)
        })
    });
    Ok((standardized, inputs))
}

/// The folds that one search trial reached, and how the trial ended.
struct SearchTrial {
    /// Largest possible trial score before each fold that the trial reached: the pooled weight of the rows that are
    /// not validated yet or validated with their correct label. The list includes the fold where a bound stopped it.
    reach: Vec<f64>,
    /// The trial score after the last fold, None when a bound stopped the trial, or the error of the last fold.
    end: Result<Option<f64>>,
}

impl SearchTrial {
    /// Apply the bound of the serial search to this trial.
    ///
    /// Input: `best`, the best score of all earlier trials. Output: the fold fits of the serial search for this trial,
    /// and the trial score when the serial search completes the trial, or the error that the serial search returns.
    ///
    /// The serial search skips the rest of a trial before the first fold whose largest possible score cannot reach a
    /// tie with `best`. A trial that ran with a lower bound stops at that fold or later, and every fold before its stop has the
    /// same labels as in the serial search. So the serial result of the trial is a prefix of the reached folds.
    fn replay(self, best: f64) -> Result<(usize, Option<f64>)> {
        if let Some(fold) = self
            .reach
            .iter()
            .position(|&largest| largest < best - SVM_SCORE_TIE_TOLERANCE)
        {
            return Ok((fold, None));
        }
        let score = self.end?;
        debug_assert!(
            score.is_some(),
            "a trial that a lower bound stopped is also stopped by the serial bound"
        );
        Ok((self.reach.len(), score))
    }
}

/// Shared progress of the trials of one search round, from trial `first` to the last trial.
///
/// Workers take the trials in increasing order. A trial reads the scores of the finished earlier trials of the round
/// as its bound, and a failed trial stops the trials after it from starting.
///
/// Theory: every finished trial score is at most the best score that the serial search has before any later trial.
/// The serial search either completes that earlier trial, and then its best includes the score, or skips it at a fold
/// where the largest possible score, and so the trial score, is at most its best. The bound of a trial is therefore
/// at most its serial bound, whatever the schedule. With one worker, the earlier trials are exactly those of the
/// serial search, so the bound equals the serial bound.
struct SearchRound {
    first: usize,
    /// Best score of the trials before the round.
    baseline: f64,
    /// Bits of the score of each finished trial of the round, or of negative infinity.
    scores: Vec<AtomicU64>,
    /// The lowest trial of the round that failed, or `usize::MAX`.
    failed: AtomicUsize,
}

impl SearchRound {
    /// Start a round at trial `first` of `trials` trials, after earlier trials with the best score `baseline`.
    fn new(first: usize, trials: usize, baseline: f64) -> Self {
        Self {
            first,
            baseline,
            scores: (first..trials)
                .map(|_| AtomicU64::new(f64::NEG_INFINITY.to_bits()))
                .collect(),
            failed: AtomicUsize::new(usize::MAX),
        }
    }

    /// Return the best score of the trials before `trial` that are known now: a lower bound of the serial bound.
    fn bound(&self, trial: usize) -> f64 {
        self.scores[..trial - self.first]
            .iter()
            .map(|score| f64::from_bits(score.load(Ordering::Acquire)))
            .fold(self.baseline, f64::max)
    }

    /// Run `trial` with the bound of this round and publish its score or its failure.
    ///
    /// Inputs: the trial index and `run`, which runs the trial with a bound function. Output: the trial, or None when
    /// a failed earlier trial stopped the round before this trial started. Every trial before the lowest failed
    /// trial runs, because the stop applies only to later trials.
    fn run(
        &self,
        trial: usize,
        run: impl FnOnce(&dyn Fn() -> f64) -> SearchTrial,
    ) -> Option<SearchTrial> {
        if trial > self.failed.load(Ordering::Acquire) {
            return None;
        }
        let outcome = run(&|| self.bound(trial));
        match outcome.end {
            Ok(Some(score)) => {
                self.scores[trial - self.first].store(score.to_bits(), Ordering::Release);
            }
            Err(_) => {
                self.failed.fetch_min(trial, Ordering::AcqRel);
            }
            Ok(None) => {}
        }
        Some(outcome)
    }
}

/// Run one search trial on the folds of its partition, in fold order, until a bound or an error stops it.
///
/// Inputs: the rows, labels, weights, and options of the search; the partition of the trial; the prepared folds of
/// a static partition (or their preparation errors), or `None` for a partition of this trial alone; the trial pair
/// `(c, gamma)`; and `bound`, which returns a lower bound of the best score of the earlier trials. Output: the largest
/// possible score before each reached fold, and the trial score, a bound stop, or the first error.
///
/// Before each fold, the trial stops when even correct labels on every validated row that it has not labeled yet
/// cannot reach a tie with the bound. This is the per-fold bound of [`SvmClassifier`]. Without prepared folds, the trial
/// prepares each fold when it reaches it, without kernel inputs, because no other trial reuses them. The trial only
/// reads shared data, so several trials can run at the same time.
fn run_search_trial(
    inputs: &SearchInputs<'_>,
    partition: &SearchPartition,
    prepared: Option<&[Result<SearchFold>]>,
    c: f64,
    gamma: f64,
    bound: &dyn Fn() -> f64,
) -> SearchTrial {
    let labels = inputs.labels;
    // A row is "possible" while it is either validated by a fold not reached yet or validated with its correct
    // label. A training-only row of a holdout is never possible; its pooled weight is zero.
    let mut possible = partition.validated.clone();
    let mut reach = Vec::with_capacity(partition.folds);
    for index in 0..partition.folds {
        let largest = pooled_score(partition.pooled.view(), &possible);
        reach.push(largest);
        if largest < bound() - SVM_SCORE_TIE_TOLERANCE {
            return SearchTrial {
                reach,
                end: Ok(None),
            };
        }
        let own;
        let fold = match prepared {
            Some(folds) => &folds[index],
            None => {
                own = SearchFold::new(inputs, &partition.assignment, index, false);
                &own
            }
        };
        // A preparation error belongs to the first fit of its fold.
        let labeled = match fold {
            Ok(fold) => fold
                .classify_trial(inputs.options, c, gamma)
                .map(|predicted| (fold, predicted)),
            Err(error) => Err(error.clone()),
        };
        let (fold, predicted) = match labeled {
            Ok(labeled) => labeled,
            Err(error) => {
                return SearchTrial {
                    reach,
                    end: Err(error),
                };
            }
        };
        for (position, &row) in fold.valid.iter().enumerate() {
            possible[row] = predicted[position] == labels[row];
        }
    }
    // Every validated row has its label now, so the possible rows are the correctly labeled validated rows.
    SearchTrial {
        reach,
        end: Ok(Some(pooled_score(partition.pooled.view(), &possible))),
    }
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
    svm_decision(kernel, &fit.coefficients, fit.offset, fit.one_class_label)
}

/// Turn query-to-support kernel values into labels and true-oriented finite margins.
///
/// Inputs: the `(queries, supports)` kernel matrix, the signed support coefficients, the offset, and the one-class
/// label. Output: the labels and margins. A false one-class model labels an exact zero inlier margin false.
fn svm_decision(
    kernel: Array2<f64>,
    coefficients: &Array1<f64>,
    offset: f64,
    one_class_label: Option<bool>,
) -> Result<ClassificationPrediction> {
    let mut decision = kernel.dot(coefficients) + offset;
    let labels = if one_class_label == Some(false) {
        decision.mapv(|value| value < 0.0)
    } else {
        decision.mapv(|value| value >= 0.0)
    };
    if one_class_label == Some(false) {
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

/// Pool weighted validation recalls: add the pooled weights of the selected rows in row order.
///
/// Inputs: pooled weights that give each represented class total mass one half among the validated rows (zero for
/// a training-only row), and one flag per row. Output: the sum of the weights of the flagged rows. With the correctly
/// labeled validated rows, this is the balanced accuracy of the pooled out-of-fold labels. With every validated row
/// flagged, it is the largest possible score.
fn pooled_score(pooled: ArrayView1<'_, f64>, selected: &[bool]) -> f64 {
    (0..pooled.len())
        .filter(|&row| selected[row])
        .map(|row| pooled[row])
        .sum()
}

/// Validate finite penalties, positive search/solver budgets, positive-semidefinite kernel choices, and the fields of
/// the search validation.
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
    validate_search_validation(&options.search_validation)
}

/// Check the fields of a search validation: `fold_count >= 2`, and a finite `fraction` in `(0, 1)`.
///
/// Output: `Ok(())`, or `InvalidInput` with `"search_validation fold_count must be at least two"` or
/// `"search_validation fraction must lie in (0, 1)"`. A supplied partition needs the labels, so the fit checks it
/// when a search runs. `train_svm_active` calls this check at its entry, before any draw or evaluation.
pub(crate) fn validate_search_validation(validation: &SvmSearchValidation) -> Result<()> {
    match validation {
        SvmSearchValidation::KFold { fold_count, .. } if *fold_count < 2 => {
            Err(DesignOptError::InvalidInput(
                "search_validation fold_count must be at least two".into(),
            ))
        }
        SvmSearchValidation::Holdout { fraction, .. }
            if !(fraction.is_finite() && 0.0 < *fraction && *fraction < 1.0) =>
        {
            Err(DesignOptError::InvalidInput(
                "search_validation fraction must lie in (0, 1)".into(),
            ))
        }
        _ => Ok(()),
    }
}

/// Solve the binary C-SVM dual by equality-preserving pairwise working-set updates.
///
/// Inputs: the exactly symmetric kernel matrix of the active rows, labels of +1 or -1, positive finite upper bounds,
/// and the options. The score update reads kernel rows in place of columns, which is exact only for a symmetric matrix.
/// [`self_kernel_matrix`] and the search cache build every training kernel this way.
/// Output: the dual coefficients `alpha`, the decision offset, and diagnostics. Without convergence and without
/// `options.allow_nonconvergence`, it returns a numerical error that reports the gap, the equality residual,
/// and the rounding allowance.
///
/// Behavior: each update moves the maximal violating pair by its optimal step within the boxes. The scores
/// `h_i = y_i - sum_j alpha_j y_j K_ij` change with the stored coefficient changes. When the gap reaches the stopping
/// gap (first `options.tolerance`), or after `options.maximum_iterations` updates, the solve recomputes `h` with
/// compensated sums and selects again. A certificate check ([`certify`]) then decides, as in the regression solver:
/// it converges, lowers the stopping gap by the rounding allowance, repairs the equality residual, or stops.
/// The offset is the mean score of the free variables, strictly inside their boxes. Without them, it is the score
/// of the variable that the certificate names, or, for a zero equality residual only, the middle of the interval that
/// the bounded variables allow, as in LIBSVM. With a nonzero residual, the feasible point near the stored one frees a
/// bounded variable, and that variable fixes the offset, often at one end of the interval.
///
/// Theory: the dual is `min 0.5 a'Qa - sum(a)` with `Q_ij = y_i y_j K_ij`, subject to `sum(y_i a_i) = 0` and
/// `0 <= a_i <= U_i`. The score of variable `i` is `-y_i df/da_i = h_i`, which is also the offset that row `i`
/// asks for. Moving `a_i` along `y_i` and `a_j` against `y_j` by `lambda` keeps the equality. The pair with the
/// largest `h_i - h_j` is the maximal violating pair (first-order working-set selection), and no positive gap
/// is the Karush-Kuhn-Tucker condition. Rounded updates leave a residual in `sum(y a) = 0`; [`certify`] explains
/// why a stored gap then needs a rounding allowance and a variable that can absorb the residual.
fn solve_two_class(
    kernel: ArrayView2<'_, f64>,
    labels: ArrayView1<'_, f64>,
    upper: ArrayView1<'_, f64>,
    options: &SvmClassifierOptions,
) -> Result<(Array1<f64>, f64, SvmFitDiagnostics)> {
    let n = labels.len();
    let mut alpha = vec![0.0; n];
    // The scores are exact while every coefficient is zero. Each update adds roundoff to them.
    let mut h = labels.to_vec();
    let mut scores_are_exact = true;
    let signs = labels.to_vec();
    let bounds = upper.to_vec();
    let largest_kernel = kernel
        .iter()
        .fold(0.0_f64, |largest, v| largest.max(v.abs()));
    // The pair curvature reads two diagonal entries per update. One copy avoids a strided walk of the matrix.
    let diagonal: Vec<f64> = (0..n).map(|i| kernel[[i, i]]).collect();
    // I_up holds the coefficients that can move along their label. I_low holds those that can move against it.
    let can_rise = |i: usize, value: f64| {
        if labels[i] > 0.0 {
            value < upper[i]
        } else {
            value > 0.0
        }
    };
    let can_fall = |i: usize, value: f64| {
        if labels[i] > 0.0 {
            value > 0.0
        } else {
            value < upper[i]
        }
    };
    let mut history = options.retain_history.then(Vec::new);
    let mut iterations = 0;
    let mut converged = false;
    let mut gap;
    let mut residual = 0.0_f64;
    let mut allowance = 0.0;
    // A gap at most this large triggers a certificate check: the tolerance, less the last rounding allowance.
    let mut stopping_gap = options.tolerance;
    // Residual size at the last feasibility repair. Each repair must reduce it, so repairs cannot cycle.
    let mut repaired_residual = f64::INFINITY;
    // A bounded variable whose score fixes the offset, when the certificate names one.
    let mut intercept_variable = None;
    loop {
        let up = (0..n)
            .filter(|&i| can_rise(i, alpha[i]))
            .max_by(|&i, &j| h[i].total_cmp(&h[j]));
        let low = (0..n)
            .filter(|&i| can_fall(i, alpha[i]))
            .min_by(|&i, &j| h[i].total_cmp(&h[j]));
        // With an empty I_up or I_low, no feasible pair exists, and the point is optimal.
        gap = match (up, low) {
            (Some(i), Some(j)) => (h[i] - h[j]).max(0.0),
            _ => 0.0,
        };
        let at_limit = iterations == options.maximum_iterations;
        let stopping = gap <= stopping_gap || at_limit;
        // Before the solve stops, recompute h from the stored coefficients and select again.
        if stopping && !scores_are_exact {
            h = two_class_scores(kernel, &alpha, labels);
            scores_are_exact = true;
            continue;
        }
        if let Some(history) = &mut history {
            history.push(gap);
        }
        // Only exact scores can certify convergence. Here the scores are exact.
        if stopping {
            let check = certify(
                &DualPoint {
                    values: &alpha,
                    upper: &bounds,
                    signs: &signs,
                    scores: &h,
                    constant: &[],
                    largest_kernel,
                },
                options.tolerance,
            );
            residual = check.residual;
            allowance = check.allowance;
            match check.verdict {
                Verdict::Certified { intercept } => {
                    converged = true;
                    intercept_variable = intercept;
                    break;
                }
                Verdict::Continue { target } => stopping_gap = target,
                Verdict::Repair { moves } if residual.abs() < repaired_residual => {
                    repaired_residual = residual.abs();
                    for (variable, value) in moves {
                        alpha[variable] = value;
                    }
                    h = two_class_scores(kernel, &alpha, labels);
                    continue;
                }
                Verdict::Repair { .. } | Verdict::Failed => break,
            }
        }
        if at_limit {
            break;
        }
        let (Some(i), Some(j)) = (up, low) else {
            return Err(DesignOptError::Numerical(
                "SVM found a violating gap without a working pair".into(),
            ));
        };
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
        let curvature = (diagonal[i] + diagonal[j] - 2.0 * kernel[[i, j]]).max(0.0);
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
        let (old_i, old_j) = (alpha[i], alpha[j]);
        alpha[i] = (alpha[i] + labels[i] * step).clamp(0.0, upper[i]);
        alpha[j] = (alpha[j] - labels[j] * step).clamp(0.0, upper[j]);
        // Incremental scores: h_k -= y_i dA_i K_ki + y_j dA_j K_kj. The changes dA are the stored ones:
        // rounding and the clamps can make them differ from the requested step.
        // The kernel is exactly symmetric, so rows i and j hold the columns K_.i and K_.j as contiguous reads.
        let change_i = labels[i] * (alpha[i] - old_i);
        let change_j = labels[j] * (alpha[j] - old_j);
        for ((score, &k_i), &k_j) in h.iter_mut().zip(kernel.row(i)).zip(kernel.row(j)) {
            *score -= change_i * k_i + change_j * k_j;
        }
        scores_are_exact = false;
        iterations += 1;
    }
    if !converged && !options.allow_nonconvergence {
        return Err(nonconvergence(
            iterations, gap, residual, allowance, options,
        ));
    }
    // Offset (LIBSVM `calculate_rho`): a free coefficient, strictly inside its box, satisfies h_i = offset.
    // These are the free coefficients of the certificate. Without them, a variable that the certificate names is free
    // at the certified feasible point, so its score is the offset. A certified solve has neither only with a zero
    // residual. Then every offset in the interval that the bounded coefficients allow is optimal, and the solve takes
    // its middle. An unconverged solve applies the same rule to its stored point, without a certificate.
    let free: Vec<usize> = (0..n)
        .filter(|&i| can_rise(i, alpha[i]) && can_fall(i, alpha[i]))
        .collect();
    let offset = if !free.is_empty() {
        free.iter().map(|&i| h[i] / free.len() as f64).sum()
    } else if let Some(t) = intercept_variable {
        h[t]
    } else {
        let high = (0..n)
            .filter(|&i| can_rise(i, alpha[i]))
            .map(|i| h[i])
            .fold(f64::NEG_INFINITY, f64::max);
        let low = (0..n)
            .filter(|&i| can_fall(i, alpha[i]))
            .map(|i| h[i])
            .fold(f64::INFINITY, f64::min);
        if high.is_finite() && low.is_finite() {
            high / 2.0 + low / 2.0
        } else {
            0.0
        }
    };
    let norm: f64 = (0..n)
        .map(|i| alpha[i] * labels[i] * (labels[i] - h[i]))
        .sum();
    let objective = alpha.iter().sum::<f64>() - 0.5 * norm;
    if !objective.is_finite() || !offset.is_finite() || !residual.is_finite() {
        return Err(DesignOptError::Numerical(
            "SVM dual evidence is not finite".into(),
        ));
    }
    Ok((
        Array1::from(alpha),
        offset,
        SvmFitDiagnostics {
            converged,
            iterations,
            kkt_gap: gap,
            dual_objective: objective,
            equality_residual: residual.abs(),
            one_class_label: None,
            gap_history: history,
            support_vectors: 0,
            ..SvmFitDiagnostics::default()
        },
    ))
}

/// Return the two-class scores `h = y - K (alpha * y)`, recomputed with compensated row sums.
///
/// Inputs: the `n` by `n` kernel matrix, `n` finite coefficients, and `n` labels of +1 or -1. Output: `n` scores.
fn two_class_scores(
    kernel: ArrayView2<'_, f64>,
    alpha: &[f64],
    labels: ArrayView1<'_, f64>,
) -> Vec<f64> {
    let signed: Vec<f64> = alpha.iter().zip(labels).map(|(a, y)| a * y).collect();
    compensated_product(kernel, &signed)
        .into_iter()
        .zip(labels)
        .map(|(product, label)| label - product)
        .collect()
}

/// Solve the one-class dual with nonnegative coefficients and nu-dependent upper bounds.
///
/// Inputs: the exactly symmetric kernel matrix of the rows, their positive normalized prior weights `w`, and the options.
/// The gradient update reads kernel rows in place of columns, which is exact only for a symmetric matrix.
/// Output: the coefficients `alpha`, the decision offset `-rho`, and diagnostics. Without convergence and without
/// `options.allow_nonconvergence`, it returns a numerical error that reports the gap, the equality residual,
/// and the rounding allowance.
///
/// Behavior: the coefficients start at `w`, inside the bounds `w / nu`. Each update moves mass from the variable
/// with the largest gradient that can decrease to the one with the smallest gradient that can increase.
/// The gradient `K alpha` changes with the stored coefficient changes. At the stopping gap or the iteration limit,
/// the solve recomputes it with compensated sums and certifies the gap ([`certify`]) as the two-class solver does.
/// `rho` follows the offset rule of the two-class solver: the mean gradient of the free coefficients, then the
/// gradient of the variable that the certificate names, and the middle of the allowed interval only for a zero residual.
///
/// Theory: the dual is `min 0.5 a'Ka` subject to `sum(a) = sum(w)` and `0 <= a_i <= w_i / nu`, the weighted form
/// of the one-class problem of Schoelkopf et al. (2001), scaled so that the mass is about one.
/// The equality constant is the exact sum of the stored weights, not 1. Then the start `a = w` meets it exactly.
/// With `nu = 1`, the bounds equal the weights, and `a = w` is the only feasible point. A constant of 1 could make
/// that problem infeasible: three weights of `fl(1/3)` sum to `1 - 2^-54`. The sum of the weights differs from one
/// only by rounding, and scaling the mass scales `alpha` and `rho` together, so the decisions do not depend on it.
fn solve_one_class(
    kernel: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
    options: &SvmClassifierOptions,
) -> Result<(Array1<f64>, f64, SvmFitDiagnostics)> {
    let n = weights.len();
    let mut alpha = weights.to_vec();
    let upper: Vec<f64> = weights.iter().map(|weight| weight / options.nu).collect();
    let constant: Vec<f64> = weights.iter().map(|weight| -weight).collect();
    let signs = vec![1.0; n];
    let largest_kernel = kernel
        .iter()
        .fold(0.0_f64, |largest, v| largest.max(v.abs()));
    // The pair curvature reads two diagonal entries per update. One copy avoids a strided walk of the matrix.
    let diagonal: Vec<f64> = (0..n).map(|i| kernel[[i, i]]).collect();
    // The first gradient comes from compensated sums, so it is exact for the certificate.
    let mut gradient = compensated_product(kernel, &alpha);
    let mut gradient_is_exact = true;
    let mut iterations = 0;
    let mut converged = false;
    let mut gap;
    let mut residual = 0.0_f64;
    let mut allowance = 0.0;
    // A gap at most this large triggers a certificate check: the tolerance, less the last rounding allowance.
    let mut stopping_gap = options.tolerance;
    // Residual size at the last feasibility repair. Each repair must reduce it, so repairs cannot cycle.
    let mut repaired_residual = f64::INFINITY;
    // A bounded variable whose score fixes the offset, when the certificate names one.
    let mut intercept_variable = None;
    let mut history = options.retain_history.then(Vec::new);
    loop {
        let increase = (0..n)
            .filter(|&i| alpha[i] < upper[i])
            .min_by(|&i, &j| gradient[i].total_cmp(&gradient[j]));
        let decrease = (0..n)
            .filter(|&i| alpha[i] > 0.0)
            .max_by(|&i, &j| gradient[i].total_cmp(&gradient[j]));
        // Without a coefficient that can increase or one that can decrease, no feasible pair exists.
        gap = match (increase, decrease) {
            (Some(i), Some(j)) => (gradient[j] - gradient[i]).max(0.0),
            _ => 0.0,
        };
        let at_limit = iterations == options.maximum_iterations;
        let stopping = gap <= stopping_gap || at_limit;
        if stopping && !gradient_is_exact {
            gradient = compensated_product(kernel, &alpha);
            gradient_is_exact = true;
            continue;
        }
        if let Some(history) = &mut history {
            history.push(gap);
        }
        if stopping {
            // All signs are +1, so the score of a coefficient is its negative gradient.
            let scores: Vec<f64> = gradient.iter().map(|value| -value).collect();
            let check = certify(
                &DualPoint {
                    values: &alpha,
                    upper: &upper,
                    signs: &signs,
                    scores: &scores,
                    constant: &constant,
                    largest_kernel,
                },
                options.tolerance,
            );
            residual = check.residual;
            allowance = check.allowance;
            match check.verdict {
                Verdict::Certified { intercept } => {
                    converged = true;
                    intercept_variable = intercept;
                    break;
                }
                Verdict::Continue { target } => stopping_gap = target,
                Verdict::Repair { moves } if residual.abs() < repaired_residual => {
                    repaired_residual = residual.abs();
                    for (variable, value) in moves {
                        alpha[variable] = value;
                    }
                    gradient = compensated_product(kernel, &alpha);
                    continue;
                }
                Verdict::Repair { .. } | Verdict::Failed => break,
            }
        }
        if at_limit {
            break;
        }
        let (Some(i), Some(j)) = (increase, decrease) else {
            return Err(DesignOptError::Numerical(
                "one-class SVM found a violating gap without a working pair".into(),
            ));
        };
        let curvature = (diagonal[i] + diagonal[j] - 2.0 * kernel[[i, j]]).max(0.0);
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
        let (old_i, old_j) = (alpha[i], alpha[j]);
        alpha[i] = (alpha[i] + step).min(upper[i]);
        alpha[j] = (alpha[j] - step).max(0.0);
        // Incremental gradient with the stored changes, which rounding and the bounds can make differ from the step.
        // The kernel is exactly symmetric, so rows i and j hold the columns K_.i and K_.j as contiguous reads.
        let change_i = alpha[i] - old_i;
        let change_j = alpha[j] - old_j;
        for ((value, &k_i), &k_j) in gradient.iter_mut().zip(kernel.row(i)).zip(kernel.row(j)) {
            *value += change_i * k_i + change_j * k_j;
        }
        gradient_is_exact = false;
        iterations += 1;
    }
    if !converged && !options.allow_nonconvergence {
        return Err(nonconvergence(
            iterations, gap, residual, allowance, options,
        ));
    }
    // Rho follows the offset rule of the two-class solve: the free coefficients, strictly inside their boxes, then the
    // variable that the certificate names, and the middle of the allowed interval only for a zero residual.
    let free: Vec<usize> = (0..n)
        .filter(|&i| alpha[i] > 0.0 && alpha[i] < upper[i])
        .collect();
    let rho = if !free.is_empty() {
        free.iter().map(|&i| gradient[i] / free.len() as f64).sum()
    } else if let Some(t) = intercept_variable {
        gradient[t]
    } else {
        let low = (0..n)
            .filter(|&i| alpha[i] < upper[i])
            .map(|i| gradient[i])
            .fold(f64::INFINITY, f64::min);
        let high = (0..n)
            .filter(|&i| alpha[i] > 0.0)
            .map(|i| gradient[i])
            .fold(f64::NEG_INFINITY, f64::max);
        if low.is_finite() {
            low / 2.0 + high / 2.0
        } else {
            high
        }
    };
    let objective = 0.5 * (0..n).map(|i| alpha[i] * gradient[i]).sum::<f64>();
    if !objective.is_finite() || !rho.is_finite() || !residual.is_finite() {
        return Err(DesignOptError::Numerical(
            "one-class SVM evidence is not finite".into(),
        ));
    }
    Ok((
        Array1::from(alpha),
        -rho,
        SvmFitDiagnostics {
            converged,
            iterations,
            kkt_gap: gap,
            dual_objective: objective,
            equality_residual: residual.abs(),
            one_class_label: None,
            gap_history: history,
            support_vectors: 0,
            ..SvmFitDiagnostics::default()
        },
    ))
}

/// Return the numerical error of a dual solve that did not certify convergence.
///
/// Inputs: the update count, the final stored gap, the signed equality residual, the rounding allowance, and the options.
/// Output: an error whose message reports these values and the tolerance.
fn nonconvergence(
    iterations: usize,
    gap: f64,
    residual: f64,
    allowance: f64,
    options: &SvmClassifierOptions,
) -> DesignOptError {
    DesignOptError::Numerical(format!(
        "SVM dual did not converge after {iterations} updates: KKT gap {gap}, equality residual {}, rounding allowance {allowance}, tolerance {}",
        residual.abs(),
        options.tolerance
    ))
}
