//! Per-output regression factory search with explicit automatic and one-fit policies.
//!
//! Automatic search draws 50 settings, evaluates five held-out folds, then refits the first lowest-MSE setting.
//! Direct native estimator constructors remain available. Candidate errors abort rather than becoming successful fits.

use crate::protocol::{appended_raw_rows, unfitted, validate_query};
use crate::random_feature_kernel::{
    RandomFeatureKernelOptions, RandomFeatureKernelSurrogate, interquartile_range,
};
use crate::{
    EnsembleTreeOptions, EnsembleTreeSurrogate, NeuralActivation, NeuralNetworkOptions,
    NeuralNetworkSurrogate, Prediction, PredictionModel, RegressionTreeOptions,
    RegressionTreeSurrogate, SupportVectorRegressionOptions, SupportVectorSurrogate,
    SurrogateModel, TrainableModel, TrainingData,
};
use designopt_core::parallel::{WorkerCount, try_map_ordered};
use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::time::Instant;

/// A direct native learner and its explicit base settings. Automatic search changes only the documented tunable fields.
#[derive(Debug, Clone)]
pub enum RegressionFactoryFamily {
    Tree(RegressionTreeOptions),
    Ensemble(EnsembleTreeOptions),
    Kernel(RandomFeatureKernelOptions),
    Network(NeuralNetworkOptions),
    /// Standardized epsilon-insensitive support-vector regression, the `svm` family of Python.
    Svm(SupportVectorRegressionOptions),
}

impl Default for RegressionFactoryFamily {
    fn default() -> Self {
        Self::Tree(RegressionTreeOptions::default())
    }
}

/// Factory policy. OneFit retains all explicit estimator settings without cross-validation.
#[derive(Debug, Clone, Default)]
pub enum RegressionFactorySearch {
    /// Draw `trials` settings per output and keep the first lowest mean fold MSE (original units, equal fold
    /// weights). Ranges, log-uniform unless stated, with `n` rows and `r` the response IQR / 1.349 (1 / 1.349 at zero spread):
    /// tree leaf size integers 1..max(2, n/2); ensemble tree count integers 10..500; kernel scale 1e-3..1e3,
    /// lambda 1e-3/n..1e3/n, epsilon 1e-3 r..1e2 r; `Svm` C 1e-3..1e3, gamma 1e-6..1e6, epsilon 1e-3 r..1e2 r;
    /// network one to three layers of integer widths 1..300, L2 penalty 1e-5/n..1e5/n, and a uniform activation.
    /// Other base settings stay as given. Changing to `OneFit` reduces work and can change prediction quality.
    #[default]
    Automatic,
    OneFit,
    /// Ordered complete native configurations. They may contain different supported families.
    Candidates(Vec<RegressionFactoryFamily>),
}

/// Automatic factory controls. The default performs 50 randomized trials and five contiguous validation folds per output.
#[derive(Debug, Clone)]
pub struct RegressionFactoryOptions {
    pub family: RegressionFactoryFamily,
    pub search: RegressionFactorySearch,
    pub trials: usize,
    pub folds: usize,
    pub seed: u64,
    /// Retain every trial's settings and original-unit validation MSE. Counts and selected settings always remain available.
    pub retain_history: bool,
    /// Positive interval of the hyperparameter search in a sequence of fits. Default: 1, a search in every fit.
    ///
    /// A fit continues a sequence when it is an append update (`SurrogateModel::update` or `update_weighted`),
    /// or a replacement fit that a learning loop prepared with `SurrogateModel::carry_selection_from`.
    /// With `k > 1`, such a fit searches only when `k - 1` fits without search have followed the last search.
    /// The other fits keep each output's previously selected setting and fit it once, without validation folds.
    /// A direct `fit` always searches. The `OneFit` policy has no search, so the interval does not change it.
    ///
    /// Tradeoff: a fit without search costs one fit per output instead of `trials * folds + 1`, but it does not
    /// test other settings on the new data. The kept setting can lag behind the data, so the model can be worse.
    /// Such a fit reports `reused_selection = true`, no validation fits, and no selected validation error.
    pub search_interval: usize,
    /// Threads for the validation fits of the candidates of each output. Default: one, the serial search.
    ///
    /// With more workers, several candidates fit their validation folds at the same time. The losses, the selection,
    /// every count, and the first error do not depend on the worker count: the candidates are drawn before the
    /// fits, each candidate model owns its seed, and the losses are compared in candidate order.
    /// Each running candidate holds its own fold models. Set `workers` at one level only: a candidate whose own
    /// options also ask for several workers, such as an ensemble, multiplies the thread count.
    pub workers: WorkerCount,
}

impl Default for RegressionFactoryOptions {
    fn default() -> Self {
        Self {
            family: RegressionFactoryFamily::default(),
            search: RegressionFactorySearch::Automatic,
            trials: 50,
            folds: 5,
            seed: 0,
            retain_history: false,
            search_interval: 1,
            workers: WorkerCount::ONE,
        }
    }
}

/// Tunable settings from one complete native candidate. Other configured estimator controls remain unchanged.
#[derive(Debug, Clone, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum RegressionFactoryParameters {
    Tree {
        minimum_samples_leaf: usize,
    },
    Ensemble {
        trees: usize,
        minimum_samples_leaf: usize,
    },
    Kernel {
        kernel_scale: f64,
        regularization: Option<f64>,
        epsilon: Option<f64>,
    },
    Network {
        hidden_layer_sizes: Vec<usize>,
        l2_regularization: f64,
        activation: String,
    },
    Svm {
        c: f64,
        /// None keeps the scale-dependent default of the base options.
        gamma: Option<f64>,
        epsilon: f64,
    },
}

/// Arithmetic mean of held-out original-unit fold MSE values for one candidate. Smaller is better; the first exact tie wins.
#[derive(Debug, Clone, serde::Serialize)]
pub struct RegressionFactoryTrial {
    pub parameters: RegressionFactoryParameters,
    pub mean_squared_error: f64,
}

/// Independent selected model, work counts, and optional complete trial records for one output.
#[derive(Debug, Clone, serde::Serialize)]
pub struct RegressionFactoryOutputDiagnostics {
    pub selected_index: usize,
    pub selected_parameters: RegressionFactoryParameters,
    /// None for an explicit one-fit policy, because no validation occurred.
    pub selected_mean_squared_error: Option<f64>,
    pub candidate_count: usize,
    pub validation_fits: usize,
    pub final_fits: usize,
    pub validation_prediction_rows: usize,
    pub trials: Option<Vec<RegressionFactoryTrial>>,
    /// True when the fit kept the setting of an earlier search (`RegressionFactoryOptions::search_interval`).
    /// Then `selected_index` and `selected_parameters` describe that earlier selection, and no validation ran.
    pub reused_selection: bool,
}

/// Complete factory fit counts and elapsed time. Each output receives its own final fitted scalar model.
#[derive(Debug, Clone, serde::Serialize)]
pub struct RegressionFactoryDiagnostics {
    pub accepted_rows: usize,
    pub discarded_rows: usize,
    pub model_fits: usize,
    pub outputs: Vec<RegressionFactoryOutputDiagnostics>,
    pub elapsed_seconds: f64,
}

#[derive(Debug, Clone)]
enum FittedRegression {
    Tree(RegressionTreeSurrogate),
    Ensemble(EnsembleTreeSurrogate),
    Kernel(RandomFeatureKernelSurrogate),
    Network(NeuralNetworkSurrogate),
    Svm(SupportVectorSurrogate),
}

impl FittedRegression {
    /// Borrow the shared protocol of a concrete independently owned scalar regression model.
    fn model(&self) -> &dyn SurrogateModel {
        match self {
            Self::Tree(m) => m,
            Self::Ensemble(m) => m,
            Self::Kernel(m) => m,
            Self::Network(m) => m,
            Self::Svm(m) => m,
        }
    }
    /// Borrow a scalar model mutably for a complete training attempt.
    fn model_mut(&mut self) -> &mut dyn SurrogateModel {
        match self {
            Self::Tree(m) => m,
            Self::Ensemble(m) => m,
            Self::Kernel(m) => m,
            Self::Network(m) => m,
            Self::Svm(m) => m,
        }
    }
}

/// Native high-level regression factory with automatic per-output model selection.
/// Search minimizes the unweighted arithmetic mean of fold MSE values in original response units. Supplied observation weights affect estimator fitting.
/// Native estimator algorithms and seeded draws do not reproduce sklearn trajectories. The selection policy and ranges are explicit.
/// Automatic search costs `outputs*(trials*folds+1)` fits; OneFit costs one fit per output and can select different-quality models.
#[derive(Debug, Clone, Default)]
pub struct RegressionFactorySurrogate {
    pub options: RegressionFactoryOptions,
    data: Option<TrainingData>,
    fitted: Vec<FittedRegression>,
    pub diagnostics: Option<RegressionFactoryDiagnostics>,
    /// Selected setting of each output in the last successful fit, for `RegressionFactoryOptions::search_interval`.
    selected: Vec<SelectedSetting>,
    /// Fits without search since the last fit that searched.
    fits_since_search: usize,
    /// The selection of a previous model, carried into the next fit by `carry_selection_from`.
    carried: Option<CarriedSelection>,
}

/// One output's selected complete candidate and its index in the search that selected it.
#[derive(Debug, Clone)]
struct SelectedSetting {
    index: usize,
    family: RegressionFactoryFamily,
}

/// The selection of an earlier fit in a sequence of fits, and the fits without search since its search.
#[derive(Debug, Clone)]
struct CarriedSelection {
    settings: Vec<SelectedSetting>,
    fits_since_search: usize,
}

impl RegressionFactorySurrogate {
    /// Construct an unfitted factory. The default search policy is automatic, even when a base learner has explicit settings.
    pub fn new(options: RegressionFactoryOptions) -> Self {
        Self {
            options,
            ..Self::default()
        }
    }

    /// Return the selection of the last successful fit as the start of the next fit in a sequence, or None before a fit.
    fn own_selection(&self) -> Option<CarriedSelection> {
        (!self.selected.is_empty()).then(|| CarriedSelection {
            settings: self.selected.clone(),
            fits_since_search: self.fits_since_search,
        })
    }
}

impl PredictionModel for RegressionFactorySurrogate {
    /// Predict finite aligned rows with independently selected scalar models. Uncertainty remains unavailable.
    fn predict(&self, samples: ArrayView2<'_, f64>) -> Result<Prediction> {
        let data = self.data.as_ref().ok_or_else(unfitted)?;
        validate_query(samples, data.samples.ncols())?;
        let mut mean = Array2::zeros((samples.nrows(), self.fitted.len()));
        if samples.nrows() > 0 {
            for (output, model) in self.fitted.iter().enumerate() {
                let prediction = model.model().predict(samples)?;
                if prediction.mean.dim() != (samples.nrows(), 1) {
                    return Err(DesignOptError::Numerical(
                        "factory scalar model returned an invalid prediction shape".into(),
                    ));
                }
                mean.column_mut(output).assign(&prediction.mean.column(0));
            }
        }
        Prediction::new(mean, None, None)
    }

    /// Predict only requested output models, preserving duplicates and empty selections without unrelated model calls.
    fn predict_selected(
        &self,
        samples: ArrayView2<'_, f64>,
        outputs: &[usize],
    ) -> Result<Prediction> {
        let data = self.data.as_ref().ok_or_else(unfitted)?;
        validate_query(samples, data.samples.ncols())?;
        if outputs.iter().any(|&j| j >= self.fitted.len()) {
            return Err(DesignOptError::InvalidInput(
                "prediction output index is out of range".into(),
            ));
        }
        let mut mean = Array2::zeros((samples.nrows(), outputs.len()));
        if samples.nrows() > 0 {
            for (column, &output) in outputs.iter().enumerate() {
                let prediction = self.fitted[output].model().predict(samples)?;
                mean.column_mut(column).assign(&prediction.mean.column(0));
            }
        }
        Prediction::new(mean, None, None)
    }
}

impl TrainableModel for RegressionFactorySurrogate {
    /// Select and refit independent scalar models with equal training weights.
    fn fit(&mut self, samples: ArrayView2<'_, f64>, measures: ArrayView2<'_, f64>) -> Result<()> {
        self.fit_weighted(samples, measures, None)
    }

    /// Fit each candidate on its training folds only. Any candidate error preserves the prior complete factory fit.
    /// Five-fold automatic validation uses contiguous balanced folds, as an unshuffled regression KFold does.
    /// A selection carried by `carry_selection_from` applies to this fit attempt only; see `search_interval`.
    fn fit_weighted(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        weights: Option<ArrayView1<'_, f64>>,
    ) -> Result<()> {
        let carried = self.carried.take();
        self.fit_in_sequence(samples, measures, weights, carried)
    }
    /// Return true: `fit_weighted` applies supplied observation weights.
    fn supports_sample_weights(&self) -> bool {
        true
    }
}

impl RegressionFactorySurrogate {
    /// Fit as `fit_weighted` describes. `carried` is the selection of the previous fit in a sequence of fits.
    ///
    /// The search runs unless all of these hold: a selection is carried, the policy searches, the carried
    /// selection has one setting per output, and fewer than `search_interval - 1` fits without search have
    /// followed its search. Otherwise each output fits its carried setting once, and no validation runs.
    /// Inputs are paired sample-major arrays and optional raw-row weights. State changes only on success.
    fn fit_in_sequence(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        weights: Option<ArrayView1<'_, f64>>,
        carried: Option<CarriedSelection>,
    ) -> Result<()> {
        let start = Instant::now();
        if self.options.search_interval == 0 {
            return Err(DesignOptError::InvalidInput(
                "regression factory search interval must be positive".into(),
            ));
        }
        let data = TrainingData::from_relative_weights(samples, measures, weights)?;
        let one_fit = matches!(self.options.search, RegressionFactorySearch::OneFit);
        if !one_fit && (self.options.folds < 2 || self.options.folds > data.samples.nrows()) {
            return Err(DesignOptError::InvalidInput(
                "regression factory folds must be between two and the retained row count".into(),
            ));
        }
        // Selection reuse: keep the carried settings while the search interval allows it.
        let reused = carried.filter(|carried| {
            !one_fit
                && carried.settings.len() == data.measures.ncols()
                && carried.fits_since_search + 1 < self.options.search_interval
        });
        if matches!(self.options.search, RegressionFactorySearch::Automatic)
            && self.options.trials == 0
        {
            return Err(DesignOptError::InvalidInput(
                "automatic regression factory trials must be positive".into(),
            ));
        }
        let candidate_count = match &self.options.search {
            RegressionFactorySearch::OneFit => 0,
            RegressionFactorySearch::Automatic => self.options.trials,
            RegressionFactorySearch::Candidates(candidates) => candidates.len(),
        };
        let work_count = candidate_count
            .checked_mul(if one_fit { 0 } else { self.options.folds })
            .and_then(|n| n.checked_add(1))
            .and_then(|n| n.checked_mul(data.measures.ncols()));
        let prediction_rows = candidate_count.checked_mul(data.samples.nrows());
        let candidate_bytes =
            candidate_count.checked_mul(std::mem::size_of::<RegressionFactoryFamily>());
        if work_count.is_none()
            || prediction_rows.is_none()
            || candidate_bytes.is_none_or(|bytes| bytes > isize::MAX as usize)
        {
            return Err(DesignOptError::InvalidInput(
                "regression factory work counts or candidate storage exceed the addressable range"
                    .into(),
            ));
        }
        let folds = if one_fit || reused.is_some() {
            Vec::new()
        } else {
            contiguous_folds(data.samples.nrows(), self.options.folds)
        };
        // The fold arrays depend only on the fold, not on the candidate or the output, so build them once.
        let fold_data: Vec<FoldRows> = folds
            .iter()
            .map(|validation| FoldRows::new(&data, validation))
            .collect();
        let mut fitted = Vec::new();
        let mut selected_settings = Vec::with_capacity(data.measures.ncols());
        let mut diagnostics = RegressionFactoryDiagnostics {
            accepted_rows: data.samples.nrows(),
            discarded_rows: data.discarded_rows,
            model_fits: 0,
            outputs: Vec::new(),
            elapsed_seconds: 0.0,
        };
        for output in 0..data.measures.ncols() {
            let response = data.measures.select(Axis(1), &[output]);
            if let Some(reused) = &reused {
                // A fit without search: refit the setting of the earlier search once on all rows.
                let setting = &reused.settings[output];
                let mut model = construct(&setting.family);
                model.model_mut().fit_weighted(
                    data.samples.view(),
                    response.view(),
                    data.sample_weights.as_ref().map(|w| w.view()),
                )?;
                diagnostics.model_fits += 1;
                diagnostics
                    .outputs
                    .push(RegressionFactoryOutputDiagnostics {
                        selected_index: setting.index,
                        selected_parameters: parameters(&setting.family),
                        selected_mean_squared_error: None,
                        candidate_count: 0,
                        validation_fits: 0,
                        final_fits: 1,
                        validation_prediction_rows: 0,
                        trials: self.options.retain_history.then(Vec::new),
                        reused_selection: true,
                    });
                selected_settings.push(setting.clone());
                fitted.push(model);
                continue;
            }
            // The training responses of a fold depend on the output only.
            let fold_responses: Vec<Array2<f64>> = fold_data
                .iter()
                .map(|fold| response.select(Axis(0), &fold.training))
                .collect();
            let candidates = match &self.options.search {
                RegressionFactorySearch::OneFit => vec![self.options.family.clone()],
                RegressionFactorySearch::Candidates(candidates) => {
                    if candidates.is_empty() {
                        return Err(DesignOptError::InvalidInput(
                            "regression factory candidates must be nonempty".into(),
                        ));
                    }
                    candidates.clone()
                }
                RegressionFactorySearch::Automatic => {
                    let mut rng = ChaCha8Rng::seed_from_u64(self.options.seed);
                    let mut candidates = Vec::with_capacity(self.options.trials);
                    let values: Vec<f64> = response.column(0).iter().copied().collect();
                    for _ in 0..self.options.trials {
                        candidates.push(automatic_candidate(
                            &self.options.family,
                            data.samples.nrows(),
                            &values,
                            &mut rng,
                        )?);
                    }
                    candidates
                }
            };
            let mut selected = 0;
            let mut best = f64::INFINITY;
            let mut trials = self.options.retain_history.then(Vec::new);
            let mut validation_fits = 0;
            if !one_fit {
                // Each candidate fits fresh models on the fixed fold arrays and owns its seed, so the candidates are
                // independent. The first error in candidate order is the error of the serial search.
                let losses = try_map_ordered(self.options.workers, &candidates, |_, candidate| {
                    validation_loss(
                        candidate,
                        &folds,
                        &fold_data,
                        &fold_responses,
                        response.view(),
                    )
                })?;
                for (index, (candidate, loss)) in candidates.iter().zip(losses).enumerate() {
                    validation_fits += folds.len();
                    if loss < best {
                        selected = index;
                        best = loss;
                    }
                    if let Some(trials) = &mut trials {
                        trials.push(RegressionFactoryTrial {
                            parameters: parameters(candidate),
                            mean_squared_error: loss,
                        });
                    }
                }
            }
            let mut model = construct(&candidates[selected]);
            model.model_mut().fit_weighted(
                data.samples.view(),
                response.view(),
                data.sample_weights.as_ref().map(|w| w.view()),
            )?;
            diagnostics.model_fits += validation_fits + 1;
            diagnostics
                .outputs
                .push(RegressionFactoryOutputDiagnostics {
                    selected_index: selected,
                    selected_parameters: parameters(&candidates[selected]),
                    selected_mean_squared_error: (!one_fit).then_some(best),
                    candidate_count: if one_fit { 0 } else { candidates.len() },
                    validation_fits,
                    final_fits: 1,
                    validation_prediction_rows: if one_fit {
                        0
                    } else {
                        candidates.len() * data.samples.nrows()
                    },
                    trials,
                    reused_selection: false,
                });
            selected_settings.push(SelectedSetting {
                index: selected,
                family: candidates[selected].clone(),
            });
            fitted.push(model);
        }
        diagnostics.elapsed_seconds = start.elapsed().as_secs_f64();
        self.fits_since_search = reused.map_or(0, |reused| reused.fits_since_search + 1);
        self.selected = selected_settings;
        self.fitted = fitted;
        self.data = Some(data);
        self.diagnostics = Some(diagnostics);
        Ok(())
    }
}

impl SurrogateModel for RegressionFactorySurrogate {
    fn training_data(&self) -> Option<&TrainingData> {
        self.data.as_ref()
    }

    /// Append observations and refit `[retained rows; new rows as passed]` without weights, as the default update does.
    /// The fit drops the nonfinite new rows, and the row record uses the coordinates of that combined matrix.
    /// The fit continues the sequence of this model, so `search_interval` decides whether it searches.
    fn update(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
    ) -> Result<()> {
        let (x, y) = appended_raw_rows(self.training_data(), samples, measures)?;
        let carried = self.own_selection();
        self.fit_in_sequence(x.view(), y.view(), None, carried)
    }

    /// Append raw observations and refit with weights for every combined row, as the default weighted update does.
    /// The fit continues the sequence of this model, so `search_interval` decides whether it searches.
    fn update_weighted(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        combined_weights: ArrayView1<'_, f64>,
    ) -> Result<()> {
        let (x, y) = appended_raw_rows(self.training_data(), samples, measures)?;
        let carried = self.own_selection();
        self.fit_in_sequence(x.view(), y.view(), Some(combined_weights), carried)
    }

    /// Carry the selection and the search schedule of `previous` into the next fit of this model.
    /// A previous model without a successful fit carries nothing, so the next fit searches.
    fn carry_selection_from(&mut self, previous: &Self) {
        self.carried = previous.own_selection();
    }
}

/// Construct one unfitted complete native candidate without retaining another candidate's fitted state.
fn construct(family: &RegressionFactoryFamily) -> FittedRegression {
    match family {
        RegressionFactoryFamily::Tree(o) => {
            FittedRegression::Tree(RegressionTreeSurrogate::new(o.clone()))
        }
        RegressionFactoryFamily::Ensemble(o) => {
            FittedRegression::Ensemble(EnsembleTreeSurrogate::new(o.clone()))
        }
        RegressionFactoryFamily::Kernel(o) => {
            FittedRegression::Kernel(RandomFeatureKernelSurrogate::new(o.clone()))
        }
        RegressionFactoryFamily::Network(o) => {
            FittedRegression::Network(NeuralNetworkSurrogate::new(o.clone()))
        }
        RegressionFactoryFamily::Svm(o) => {
            FittedRegression::Svm(SupportVectorSurrogate::new(o.clone()))
        }
    }
}

/// Draw the target automatic parameter ranges from retained data. Leave unrelated base settings unchanged.
fn automatic_candidate(
    base: &RegressionFactoryFamily,
    rows: usize,
    response: &[f64],
    rng: &mut ChaCha8Rng,
) -> Result<RegressionFactoryFamily> {
    let leaf_limit = (rows / 2).max(2);
    let family = match base {
        RegressionFactoryFamily::Tree(base) => {
            let mut o = base.clone();
            o.minimum_samples_leaf = integer_log_uniform(rng, 1, leaf_limit);
            RegressionFactoryFamily::Tree(o)
        }
        RegressionFactoryFamily::Ensemble(base) => {
            let mut o = base.clone();
            o.trees = integer_log_uniform(rng, 10, 500);
            o.tree.minimum_samples_leaf = integer_log_uniform(rng, 1, leaf_limit);
            RegressionFactoryFamily::Ensemble(o)
        }
        RegressionFactoryFamily::Kernel(base) => {
            let response_scale = response_scale(response)?;
            let mut o = base.clone();
            o.kernel_scale = log_uniform(rng, 1e-3, 1e3);
            o.regularization = Some(log_uniform(rng, 1e-3 / rows as f64, 1e3 / rows as f64));
            o.epsilon = Some(log_uniform(
                rng,
                1e-3 * response_scale,
                1e2 * response_scale,
            ));
            RegressionFactoryFamily::Kernel(o)
        }
        RegressionFactoryFamily::Svm(base) => {
            // The search draws the box constraint `c` and a kernel scale `s` log-uniformly on [1e-3, 1e3].
            // The gamma range [1e-6, 1e6] equals 1 / s^2 over that interval, as in the DesignOptPy `svm` family.
            let response_scale = response_scale(response)?;
            let mut o = base.clone();
            o.c = log_uniform(rng, 1e-3, 1e3);
            o.gamma = Some(log_uniform(rng, 1e-6, 1e6));
            o.epsilon = log_uniform(rng, 1e-3 * response_scale, 1e2 * response_scale);
            RegressionFactoryFamily::Svm(o)
        }
        RegressionFactoryFamily::Network(base) => {
            let mut o = base.clone();
            let layers = rng.random_range(1..=3);
            o.hidden_layer_sizes = (0..layers)
                .map(|_| integer_log_uniform(rng, 1, 300))
                .collect();
            // The search draws Lambda log-uniformly on [1e-5, 1e5] / n, with n the row count,
            // for the penalty Lambda/2 * ||W||^2 of the native objective.
            o.l2_regularization = log_uniform(rng, 1e-5 / rows as f64, 1e5 / rows as f64);
            o.activation = match rng.random_range(0..4) {
                0 => NeuralActivation::Relu,
                1 => NeuralActivation::Tanh,
                2 => NeuralActivation::Logistic,
                _ => NeuralActivation::Identity,
            };
            RegressionFactoryFamily::Network(o)
        }
    };
    Ok(family)
}

/// Estimate the response standard deviation as `iqr / 1.349`, or `1 / 1.349` when the range is zero.
fn response_scale(response: &[f64]) -> Result<f64> {
    let spread = interquartile_range(response);
    let scale = if spread > 0.0 { spread } else { 1.0 } / 1.349;
    if !scale.is_finite() {
        return Err(DesignOptError::Numerical(
            "automatic response scale is not finite".into(),
        ));
    }
    Ok(scale)
}

/// Draw a positive log-uniform variate over the supplied finite positive interval.
fn log_uniform(rng: &mut ChaCha8Rng, lower: f64, upper: f64) -> f64 {
    (lower.ln() + rng.random::<f64>() * (upper.ln() - lower.ln())).exp()
}

/// Draw floor(loguniform(lower,upper+1)), capped at the inclusive upper integer bound.
fn integer_log_uniform(rng: &mut ChaCha8Rng, lower: usize, upper: usize) -> usize {
    log_uniform(rng, lower as f64, upper as f64 + 1.0)
        .floor()
        .min(upper as f64) as usize
}

/// Fit one candidate on every training fold and return the mean of its held-out mean squared errors (MSE).
///
/// Inputs: one complete candidate, the validation rows of each fold, the fold arrays, the training responses of each
/// fold, and the response column of all retained rows. Output: the arithmetic mean of the fold MSE values in
/// original response units, or the first error in fold order: a fit or prediction error, a malformed or nonfinite
/// held-out prediction, or a nonfinite loss.
///
/// SearchCV gives every fold equal weight, including unequal fold sizes. The function builds fresh models and reads
/// only its inputs, so candidates can run at the same time.
fn validation_loss(
    candidate: &RegressionFactoryFamily,
    folds: &[Vec<usize>],
    fold_data: &[FoldRows],
    fold_responses: &[Array2<f64>],
    response: ArrayView2<'_, f64>,
) -> Result<f64> {
    let mut loss = 0.0;
    for ((validation, fold), y) in folds.iter().zip(fold_data).zip(fold_responses) {
        let mut model = construct(candidate);
        model.model_mut().fit_weighted(
            fold.samples.view(),
            y.view(),
            fold.weights.as_ref().map(|w| w.view()),
        )?;
        let values = model.model().predict(fold.validation_samples.view())?;
        if values.mean.dim() != (validation.len(), 1) || !values.mean.iter().all(|v| v.is_finite())
        {
            return Err(DesignOptError::Numerical(
                "factory held-out predictions must be finite scalar rows".into(),
            ));
        }
        let fold_loss = validation
            .iter()
            .enumerate()
            .map(|(local, &row)| (response[[row, 0]] - values.mean[[local, 0]]).powi(2))
            .sum::<f64>()
            / validation.len() as f64;
        if !fold_loss.is_finite() {
            return Err(DesignOptError::Numerical(
                "regression factory validation MSE is not finite".into(),
            ));
        }
        loss += fold_loss;
    }
    loss /= folds.len() as f64;
    if !loss.is_finite() {
        return Err(DesignOptError::Numerical(
            "regression factory validation MSE is not finite".into(),
        ));
    }
    Ok(loss)
}

/// Training rows, their designs and weights, and the validation designs of one validation fold.
struct FoldRows {
    /// Retained rows outside the fold, in increasing order.
    training: Vec<usize>,
    samples: Array2<f64>,
    weights: Option<Array1<f64>>,
    validation_samples: Array2<f64>,
}

impl FoldRows {
    /// Select the rows of one contiguous validation fold and of its complement from the retained data.
    ///
    /// Inputs: the retained data and the validation rows. Output: the fold arrays.
    fn new(data: &TrainingData, validation: &[usize]) -> Self {
        let mut in_fold = vec![false; data.samples.nrows()];
        for &row in validation {
            in_fold[row] = true;
        }
        let training: Vec<usize> = (0..data.samples.nrows())
            .filter(|&row| !in_fold[row])
            .collect();
        Self {
            samples: data.samples.select(Axis(0), &training),
            weights: data
                .sample_weights
                .as_ref()
                .map(|w| w.select(Axis(0), &training)),
            validation_samples: data.samples.select(Axis(0), validation),
            training,
        }
    }
}

/// Return balanced contiguous validation row groups. Every retained row belongs to exactly one fold.
fn contiguous_folds(rows: usize, folds: usize) -> Vec<Vec<usize>> {
    let mut cursor = 0;
    (0..folds)
        .map(|fold| {
            let count = rows / folds + usize::from(fold < rows % folds);
            let result = (cursor..cursor + count).collect();
            cursor += count;
            result
        })
        .collect()
}

/// Extract complete tuned settings for retained selection evidence.
fn parameters(family: &RegressionFactoryFamily) -> RegressionFactoryParameters {
    match family {
        RegressionFactoryFamily::Tree(o) => RegressionFactoryParameters::Tree {
            minimum_samples_leaf: o.minimum_samples_leaf,
        },
        RegressionFactoryFamily::Ensemble(o) => RegressionFactoryParameters::Ensemble {
            trees: o.trees,
            minimum_samples_leaf: o.tree.minimum_samples_leaf,
        },
        RegressionFactoryFamily::Kernel(o) => RegressionFactoryParameters::Kernel {
            kernel_scale: o.kernel_scale,
            regularization: o.regularization,
            epsilon: o.epsilon,
        },
        RegressionFactoryFamily::Network(o) => RegressionFactoryParameters::Network {
            hidden_layer_sizes: o.hidden_layer_sizes.clone(),
            l2_regularization: o.l2_regularization,
            activation: match o.activation {
                NeuralActivation::Relu => "relu",
                NeuralActivation::Tanh => "tanh",
                NeuralActivation::Logistic => "logistic",
                NeuralActivation::Identity => "identity",
            }
            .into(),
        },
        RegressionFactoryFamily::Svm(o) => RegressionFactoryParameters::Svm {
            c: o.c,
            gamma: o.gamma,
            epsilon: o.epsilon,
        },
    }
}
