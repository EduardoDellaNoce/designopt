//! Feed-forward and cascade-forward neural network regression: [`NeuralNetworkSurrogate`].

use crate::gaussian_process::{location_scale, transform};
use crate::linalg::{dense, least_squares};
use crate::protocol::{appended_raw_rows, unfitted, validate_query};
use crate::{Prediction, PredictionModel, SurrogateModel, TrainableModel, TrainingData};
use designopt_core::{DesignOptError, Result};
use nalgebra::DMatrix;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::borrow::Cow;
use std::collections::VecDeque;
use std::time::Instant;

/// Activation function of the hidden units. The output units are always linear.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NeuralActivation {
    /// Hyperbolic tangent `tanh(z)`, in `(-1, 1)`.
    Tanh,
    /// Logistic sigmoid `1 / (1 + exp(-z))`, in `(0, 1)`.
    Logistic,
    /// Rectified linear unit `max(z, 0)`. Its derivative at zero is taken as zero.
    Relu,
    /// Identity `z`: the network is then linear in its inputs.
    Identity,
}

/// Connections between original inputs and hidden layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NeuralConnections {
    /// Each layer receives the preceding layer. The first layer receives original coordinates.
    FeedForward,
    /// Each layer receives original coordinates and every earlier hidden output.
    CascadeForward,
}

/// Options of [`NeuralNetworkSurrogate`].
///
/// Larger networks and larger budgets cost more work and can change the fit quality. In an untuned comparison on
/// four smooth responses (1 to 8 variables, 20 to 200 rows), the defaults (10 hyperbolic-tangent units on
/// standardized inputs and outputs) gave a lower holdout error than rectified linear units on raw outputs in 10
/// of 12 cases, often by a factor of 3 to 10.
#[derive(Debug, Clone)]
pub struct NeuralNetworkOptions {
    /// Width of each hidden layer, in input-to-output order, each at least 1. Default: `[10]`.
    /// An empty list gives a linear model.
    pub hidden_layer_sizes: Vec<usize>,
    /// Activation of the hidden units. Default: [`NeuralActivation::Tanh`].
    pub activation: NeuralActivation,
    /// Connections between the inputs and the layers. Default: [`NeuralConnections::FeedForward`].
    pub connections: NeuralConnections,
    /// Scale each design column to zero mean and unit population standard deviation. Default: `true`.
    /// A constant column keeps unit scale.
    pub standardize_inputs: bool,
    /// Scale each response column like `standardize_inputs`, so the losses and `l2_regularization` are in
    /// standardized response units. Default: `true`.
    pub standardize_outputs: bool,
    /// Coefficient `lambda` of the penalty `0.5 lambda sum(W^2)` on the weights, finite and nonnegative. Biases are
    /// not penalized. Default: `0.0`, the unpenalized mean squared error.
    pub l2_regularization: f64,
    /// Largest number of accepted optimizer steps, at least 1. Default: `1000`.
    /// More iterations can lower the training loss, at a proportional cost.
    pub maximum_iterations: usize,
    /// Training stops when the largest absolute derivative of the training loss is at or below this finite
    /// positive value. Default: `1e-8`.
    pub gradient_tolerance: f64,
    /// Training stops when an accepted step lowers the training loss by at most
    /// `loss_tolerance * max(|old loss|, |new loss|, 1)`, finite and positive. Default: `1e-10`.
    pub loss_tolerance: f64,
    /// Positive multiplier of the Glorot (Xavier) uniform bound `sqrt(6 / (fan_in + fan_out))`. Default: `1.0`.
    /// Every weight and bias of a layer starts uniform on `[-bound, bound]`.
    ///
    /// Theory: for hyperbolic-tangent units, this bound keeps the variance of activations and
    /// back-propagated derivatives about equal between layers. Units then start in their nonlinear
    /// range. Random biases give each unit its own offset. A small start with zero biases makes every
    /// unit an almost linear, odd function of the standardized inputs. The units are then almost
    /// interchangeable, and L-BFGS needs many iterations to separate them.
    pub initial_weight_scale: f64,
    /// Seed of the random stream of the validation division and the Glorot start. Default: `0`.
    pub seed: u64,
    /// Number of curvature pairs that the limited-memory BFGS directions keep, at least 1. Default: `10`.
    pub memory: usize,
    /// After a seeded start, solve the output weights by ridge-regularized weighted least squares, with the hidden
    /// weights fixed. Default: `true`. A warm start skips this solve.
    pub initialize_output_least_squares: bool,
    /// Accept a fit that stops at `maximum_iterations`; it reports `converged: false`. `false` makes such a fit a
    /// [`DesignOptError::Numerical`] error and keeps the previous fit. Default: `true`.
    pub allow_nonconvergence: bool,
    /// Keep one [`NeuralTrainingStep`] per accepted step in [`NeuralFitDiagnostics::history`]. Default: `false`.
    pub retain_history: bool,
    /// Start [`SurrogateModel::update`] from the previous fitted parameters instead of the seeded Glorot start.
    /// Default: `false`. The warm start applies when a fit exists and the layer sizes, connections, activation,
    /// and input and output widths are unchanged; otherwise the update starts from the seed.
    /// The previous parameters are first mapped exactly (in exact arithmetic) to the new standardization of all
    /// rows, so the start keeps the previous response in original units. The output layer is not solved again.
    /// `fit`, `fit_weighted`, and `update_weighted` always start from the seed.
    ///
    /// Tradeoff: one added row moves the optimum only a little, so a warm start usually needs far fewer iterations.
    /// But the loss is not convex. A warm-started fit can stay in the basin of the earlier fit, and the model then
    /// depends on its update history, not only on its data and seed. Seeded parameters, `iterations`, and
    /// `objective_evaluations` differ from a cold start. [`NeuralNetworkSurrogate::warm_started`] reports the start.
    pub warm_start_updates: bool,
    /// Share of the accepted rows held out for validation early stopping, finite in `[0, 1)`. Default: `0.0`:
    /// every accepted row trains, and nothing is drawn before the Glorot start.
    ///
    /// With `n` accepted rows and a positive fraction `f`, each fit and each update hold out
    /// `n_validation = max(1, floor(f n + 0.5))` rows, drawn uniformly without replacement from the generator of
    /// `seed` before the Glorot start. `n_validation >= n` is an input error. The other rows train the network;
    /// standardization still uses every accepted row. The fit evaluates the validation loss
    /// `0.5 * sum_i w_i * sum_k r_ik^2` (validation weights `w_i` renormalized to sum 1; without observation weights
    /// `w_i = 1 / n_validation`) in standardized response coordinates, without the L2 penalty, at the start and after
    /// each accepted step. It returns the parameters with the lowest validation loss, and `validation_patience`
    /// decides when training stops. Zero observation-weight mass in the training or validation rows is an input
    /// error. Both connection modes use the division.
    ///
    /// Tradeoff: the held-out rows do not train the weights, and the result depends on the random division.
    pub validation_fraction: f64,
    /// Count of recorded iterates in a row without a new lowest validation loss that ends training, a positive
    /// integer. Default: `6`. Only a finite loss strictly lower than the best counts as a new best, so an equal loss (a
    /// plateau) and a nonfinite loss each count as one failure; a new best resets the count. The start entry can
    /// count as a failure, but the rule is tested only after accepted steps. Used only when `validation_fraction` is
    /// positive, but always validated.
    pub validation_patience: usize,
}

impl Default for NeuralNetworkOptions {
    /// Return the defaults that the field docs state.
    fn default() -> Self {
        Self {
            hidden_layer_sizes: vec![10],
            activation: NeuralActivation::Tanh,
            connections: NeuralConnections::FeedForward,
            standardize_inputs: true,
            standardize_outputs: true,
            l2_regularization: 0.0,
            maximum_iterations: 1000,
            gradient_tolerance: 1e-8,
            loss_tolerance: 1e-10,
            initial_weight_scale: 1.0,
            seed: 0,
            memory: 10,
            initialize_output_least_squares: true,
            allow_nonconvergence: true,
            retain_history: false,
            warm_start_updates: false,
            validation_fraction: 0.0,
            validation_patience: 6,
        }
    }
}

impl NeuralNetworkOptions {
    /// Return the defaults with [`NeuralConnections::CascadeForward`] and `maximum_iterations = 500`.
    pub fn cascade_forward() -> Self {
        Self {
            connections: NeuralConnections::CascadeForward,
            l2_regularization: 0.0,
            maximum_iterations: 500,
            ..Self::default()
        }
    }
}

/// The numerical stopping condition of neural training.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum NeuralTrainingTermination {
    /// The largest absolute training-loss derivative reached `gradient_tolerance`.
    GradientTolerance,
    /// One accepted step decreased the training loss by at most `loss_tolerance` (relative).
    LossTolerance,
    /// Training reached `maximum_iterations` accepted steps.
    IterationLimit,
    /// `validation_patience` recorded iterates in a row brought no new lowest validation loss.
    /// This is a regular stop, not a nonconvergence, but it does not claim a stationary point of the training loss.
    ValidationPatience,
}

/// One accepted training step.
#[derive(Debug, Clone, serde::Serialize)]
pub struct NeuralTrainingStep {
    /// One-based step number.
    pub iteration: usize,
    /// Training loss after the step.
    pub loss: f64,
    /// Largest absolute derivative of the training loss after the step.
    pub gradient_norm: f64,
    /// Accepted line-search factor of the search direction, in `(0, 1]`.
    pub step_length: f64,
}

/// Diagnostics of a [`NeuralNetworkSurrogate`] fit.
#[derive(Debug, Clone, serde::Serialize)]
pub struct NeuralFitDiagnostics {
    /// Training ended by a tolerance or by the validation patience rule, not by the iteration limit.
    /// A patience stop does not claim a stationary point of the training loss.
    pub converged: bool,
    /// The condition that ended training.
    pub termination: NeuralTrainingTermination,
    /// Accepted optimizer steps.
    pub iterations: usize,
    /// Training-objective evaluations, including rejected line-search trials and the final evaluation.
    pub objective_evaluations: usize,
    /// Training loss of the returned parameters (training rows only when validation is on).
    pub loss: f64,
    /// Largest absolute training-loss derivative at the returned parameters.
    pub gradient_norm: f64,
    /// Count of network weights and biases.
    pub parameter_count: usize,
    /// One record per accepted step. `None` unless [`NeuralNetworkOptions::retain_history`] is set.
    pub history: Option<Vec<NeuralTrainingStep>>,
    /// Wall-clock time of the fit, in seconds.
    pub elapsed_seconds: f64,
    /// Ascending zero-based indices of the held-out rows into the accepted rows (`TrainingData` order).
    /// `None` without validation.
    pub validation_rows: Option<Vec<usize>>,
    /// Validation loss of each recorded iterate: index 0 is the start, then one entry per accepted step.
    /// Kept whenever validation is on, independently of `retain_history`, so it has at most
    /// `maximum_iterations + 1` values. NaN or infinity marks a nonfinite network output. `None` without validation.
    pub validation_losses: Option<Vec<f64>>,
    /// Index into `validation_losses` of the lowest finite validation loss, the iterate of the returned parameters.
    /// `None` without validation.
    pub best_validation_iteration: Option<usize>,
    /// The lowest finite validation loss, equal to `validation_losses[best_validation_iteration]`.
    /// `None` without validation.
    pub best_validation_loss: Option<f64>,
    /// True when the validation patience rule ended training. `None` without validation.
    pub validation_stopped: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct LayerLayout {
    input_start: usize,
    input_count: usize,
    width: usize,
    feature_start: usize,
    parameter_start: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct NetworkLayout {
    hidden: Vec<LayerLayout>,
    output: LayerLayout,
    feature_count: usize,
    parameter_count: usize,
}

#[derive(Debug, Clone)]
struct NetworkFit {
    options: NeuralNetworkOptions,
    layout: NetworkLayout,
    parameters: Array1<f64>,
    x_mean: Array1<f64>,
    x_scale: Array1<f64>,
    y_mean: Array1<f64>,
    y_scale: Array1<f64>,
}

/// Neural network regression surrogate with one linear output unit per response column.
///
/// A neural network composes affine maps and nonlinear activations, so it can follow nonlinear responses with
/// many rows. A cascade-forward layer receives the original inputs and every earlier hidden output; a feed-forward
/// layer receives only the layer before it. The fit minimizes half the weighted mean squared residual plus the
/// weight penalty. The back-propagated (chain-rule) gradient is exact, and limited-memory
/// Broyden-Fletcher-Goldfarb-Shanno (L-BFGS) directions with an Armijo backtracking line search follow it. L-BFGS
/// approximates the inverse curvature from recent parameter and gradient changes. The loss is not convex, so the
/// result is a local minimum that depends on the seeded start. The model predicts a mean only.
///
/// Validation early stopping is optional. The training loss keeps decreasing while the network starts to fit
/// noise, but the loss on held-out rows then rises. A positive
/// [`validation_fraction`](NeuralNetworkOptions::validation_fraction) holds out a random subset of the accepted
/// rows, records their loss at the start and after each accepted step, stops after
/// [`validation_patience`](NeuralNetworkOptions::validation_patience) iterates without a new lowest loss, and
/// returns the parameters of the lowest validation loss. This is a form of regularization.
#[derive(Debug, Clone, Default)]
pub struct NeuralNetworkSurrogate {
    /// Options of the next fit.
    pub options: NeuralNetworkOptions,
    data: Option<TrainingData>,
    fitted: Option<NetworkFit>,
    /// Diagnostics of the last successful fit. `None` before the first fit.
    pub diagnostics: Option<NeuralFitDiagnostics>,
    /// True when the last fit started from the previous fitted parameters.
    warm_started: bool,
}

impl NeuralNetworkSurrogate {
    /// Create an unfitted network. The fit validates the options.
    pub fn new(options: NeuralNetworkOptions) -> Self {
        Self {
            options,
            ..Self::default()
        }
    }

    /// Create an unfitted cascade-forward network.
    ///
    /// `None` uses [`NeuralNetworkOptions::cascade_forward`]. Supplied options keep their values, except that
    /// `connections` becomes [`NeuralConnections::CascadeForward`].
    pub fn cascade_forward(options: Option<NeuralNetworkOptions>) -> Self {
        let mut options = options.unwrap_or_else(NeuralNetworkOptions::cascade_forward);
        options.connections = NeuralConnections::CascadeForward;
        Self::new(options)
    }

    /// Return the fitted weights and biases as one flat vector, or `None` before the first fit.
    ///
    /// Each layer stores its weights input-major (`W_jk` at `j * width + k`), then its biases.
    pub fn parameters(&self) -> Option<&Array1<f64>> {
        self.fitted.as_ref().map(|fit| &fit.parameters)
    }
}

impl PredictionModel for NeuralNetworkSurrogate {
    /// Predict the mean at finite query rows. The standard deviation is `None`.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] before the first fit or for an invalid query.
    /// [`DesignOptError::Numerical`] if a prediction is not finite.
    fn predict(&self, samples: ArrayView2<'_, f64>) -> Result<Prediction> {
        let fit = self.fitted.as_ref().ok_or_else(unfitted)?;
        validate_query(samples, fit.x_mean.len())?;
        let x = transform(samples, &fit.x_mean, &fit.x_scale)?;
        let mut means = Array2::zeros((samples.nrows(), fit.y_mean.len()));
        let parameters = fit.parameters.view();
        let parameters = contiguous(&parameters);
        let mut features = vec![0.0; fit.layout.feature_count];
        let mut outputs = vec![0.0; fit.layout.output.width];
        for i in 0..x.nrows() {
            forward_features(
                x.row(i),
                &fit.layout,
                &parameters,
                fit.options.activation,
                &mut features,
            );
            layer_values(&features, &fit.layout.output, &parameters, &mut outputs);
            for j in 0..means.ncols() {
                means[[i, j]] = outputs[j] * fit.y_scale[j] + fit.y_mean[j];
            }
        }
        Prediction::new(means, None, None)
    }
}

impl TrainableModel for NeuralNetworkSurrogate {
    /// Fit without weights. See [`TrainableModel::fit_weighted`].
    fn fit(&mut self, samples: ArrayView2<'_, f64>, measures: ArrayView2<'_, f64>) -> Result<()> {
        self.fit_weighted(samples, measures, None)
    }

    /// Fit from the seeded start, with observation weights normalized to sum 1.
    ///
    /// Rows with a nonfinite value are dropped. A failed fit leaves the model unchanged.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] for invalid options or data, or for a validation division without a
    /// training row or with zero weight on one side. [`DesignOptError::Numerical`] if the training loss is not
    /// finite at the start, the line search finds no finite improving step, no validation loss is finite, or the
    /// fit stops at the iteration limit with `allow_nonconvergence = false`.
    fn fit_weighted(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        weights: Option<ArrayView1<'_, f64>>,
    ) -> Result<()> {
        self.train(samples, measures, weights, false)
    }
    /// Return true: `fit_weighted` applies supplied observation weights.
    fn supports_sample_weights(&self) -> bool {
        true
    }
}

impl SurrogateModel for NeuralNetworkSurrogate {
    fn training_data(&self) -> Option<&TrainingData> {
        self.data.as_ref()
    }

    /// Append observations and refit `[retained rows; new rows as passed]` without weights.
    /// The fit drops the nonfinite new rows, and the row record uses the coordinates of that combined matrix.
    /// With `options.warm_start_updates`, training starts from the previous fitted parameters when the network
    /// layout is unchanged. Otherwise this is the append-and-refit update of every model.
    fn update(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
    ) -> Result<()> {
        let (x, y) = appended_raw_rows(self.training_data(), samples, measures)?;
        self.train(x.view(), y.view(), None, self.options.warm_start_updates)
    }
}

impl NeuralNetworkSurrogate {
    /// Return true when the last fit started from the previous fitted parameters, false for a seeded start,
    /// and None before fitting.
    pub fn warm_started(&self) -> Option<bool> {
        self.fitted.as_ref().map(|_| self.warm_started)
    }

    /// Fit finite paired observations with optional weights, from the seeded start or, when `warm` is true and the
    /// previous fit has the same layout and activation, from its parameters mapped to the new standardization.
    /// With a positive `validation_fraction`, first hold out a sorted random subset of the accepted rows for
    /// validation early stopping (see `NeuralNetworkOptions::validation_fraction`); every accepted row still sets the
    /// standardization. Commit the fit only after successful training under the configured convergence policy.
    /// Errors: invalid options, no finite row, a division without a training row or with zero weight mass on one
    /// side (all before training), and numerical training failures.
    fn train(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        weights: Option<ArrayView1<'_, f64>>,
        warm: bool,
    ) -> Result<()> {
        let started = Instant::now();
        validate_options(&self.options)?;
        let data = TrainingData::from_arrays(samples, measures, weights)?;
        let layout = network_layout(samples.ncols(), measures.ncols(), &self.options)?;
        let accepted = data.samples.nrows();
        // The division size is checked before the generator exists, so a rejected division draws nothing.
        let validation_count = (self.options.validation_fraction > 0.0).then(|| {
            ((self.options.validation_fraction * accepted as f64 + 0.5).floor() as usize).max(1)
        });
        if let Some(count) = validation_count
            && count >= accepted
        {
            return Err(DesignOptError::InvalidInput(format!(
                "validation_fraction leaves no training row: {accepted} accepted rows and {count} validation rows"
            )));
        }
        let (x_mean, x_scale) =
            location_scale(data.samples.view(), self.options.standardize_inputs)?;
        let (y_mean, y_scale) =
            location_scale(data.measures.view(), self.options.standardize_outputs)?;
        let x = transform(data.samples.view(), &x_mean, &x_scale)?;
        let y = transform(data.measures.view(), &y_mean, &y_scale)?;
        let weights = data
            .sample_weights
            .clone()
            .unwrap_or_else(|| Array1::ones(x.nrows()));
        let weights = &weights / weights.sum();
        // One generator draws the division, then the Glorot start. With the default fraction 0 nothing is drawn
        // before the start, so seeded default fits keep their parameters.
        let mut rng = ChaCha8Rng::seed_from_u64(self.options.seed);
        let validation_rows = validation_count.map(|count| {
            let mut rows = rand::seq::index::sample(&mut rng, accepted, count).into_vec();
            rows.sort_unstable();
            rows
        });
        let division = match &validation_rows {
            None => None,
            Some(held_out) => {
                let training_rows: Vec<usize> = (0..accepted)
                    .filter(|row| held_out.binary_search(row).is_err())
                    .collect();
                Some((
                    WeightedRows::select(&x, &y, &weights, &training_rows)?,
                    WeightedRows::select(&x, &y, &weights, held_out)?,
                ))
            }
        };
        let (train_x, train_y, train_weights) = match &division {
            None => (&x, &y, weights.view()),
            Some((training, _)) => (&training.x, &training.y, training.weights.view()),
        };
        let validation = division.as_ref().map(|(_, validation)| validation);
        let warm_start = self
            .fitted
            .as_ref()
            .filter(|previous| {
                warm && previous.layout == layout
                    && previous.options.activation == self.options.activation
            })
            .map(|previous| {
                restandardized_parameters(previous, &x_mean, &x_scale, &y_mean, &y_scale)
            })
            .filter(|parameters| parameters.iter().all(|value| value.is_finite()));
        let warm_started = warm_start.is_some();
        let parameters = match warm_start {
            Some(parameters) => parameters,
            None => {
                // Glorot (Xavier) uniform start: every weight and bias of a layer is uniform on [-b, b] with
                // b = initial_weight_scale * sqrt(6 / (fan_in + fan_out)). Random biases give each unit its own offset.
                let mut parameters = Array1::zeros(layout.parameter_count);
                for layer in layout.hidden.iter().chain(std::iter::once(&layout.output)) {
                    let bound = self.options.initial_weight_scale
                        * (6.0 / (layer.input_count + layer.width) as f64).sqrt();
                    for k in 0..(layer.input_count + 1) * layer.width {
                        parameters[layer.parameter_start + k] =
                            bound * (2.0 * rng.random::<f64>() - 1.0);
                    }
                }
                if self.options.initialize_output_least_squares {
                    initialize_output(
                        train_x,
                        train_y,
                        train_weights,
                        &layout,
                        &mut parameters,
                        self.options.activation,
                        self.options.l2_regularization,
                    )?;
                }
                parameters
            }
        };
        let (parameters, mut diagnostics) = train_network(
            train_x,
            train_y,
            train_weights,
            &layout,
            parameters,
            &self.options,
            validation,
        )?;
        diagnostics.validation_rows = validation_rows;
        if !diagnostics.converged && !self.options.allow_nonconvergence {
            return Err(DesignOptError::Numerical(format!(
                "neural training reached its iteration limit with gradient norm {}",
                diagnostics.gradient_norm
            )));
        }
        diagnostics.elapsed_seconds = started.elapsed().as_secs_f64();
        self.fitted = Some(NetworkFit {
            options: self.options.clone(),
            layout,
            parameters,
            x_mean,
            x_scale,
            y_mean,
            y_scale,
        });
        self.data = Some(data);
        self.diagnostics = Some(diagnostics);
        self.warm_started = warm_started;
        Ok(())
    }
}

/// Map fitted parameters to a new input and output standardization without changing the original-unit response.
///
/// Inputs: the previous fit and the new input center and scale and output center and scale (positive scales).
/// Output: parameters for the same layout. They can be nonfinite when a scale ratio overflows; the caller then
/// uses the seeded start.
///
/// Theory: the previous network reads `u = (x - m) / s`, and the new one reads `v = (x - m') / s'`.
/// So `u = (s'/s) v + (m' - m)/s`, and a weight `W_jk` on an original input becomes `W_jk s'_j / s_j` while its unit
/// bias gains `W_jk (m'_j - m_j) / s_j`. This applies to every layer that reads original inputs. The previous output
/// `o` gives `y = o t + c`, and the new output must give `y = o' t' + c'`. So `o' = o (t/t') + (c - c')/t'`:
/// every output weight and bias is scaled by `t/t'`, and the bias gains `(c - c')/t'`.
/// The map is exact in exact arithmetic; rounding changes the start by a few units of roundoff.
fn restandardized_parameters(
    previous: &NetworkFit,
    x_mean: &Array1<f64>,
    x_scale: &Array1<f64>,
    y_mean: &Array1<f64>,
    y_scale: &Array1<f64>,
) -> Array1<f64> {
    let layout = &previous.layout;
    let mut parameters = previous.parameters.clone();
    for layer in layout.hidden.iter().chain(std::iter::once(&layout.output)) {
        let bias_start = layer.parameter_start + layer.input_count * layer.width;
        for j in 0..layer.input_count {
            let feature = layer.input_start + j;
            if feature >= x_mean.len() {
                continue;
            }
            let ratio = x_scale[feature] / previous.x_scale[feature];
            let shift = (x_mean[feature] - previous.x_mean[feature]) / previous.x_scale[feature];
            for k in 0..layer.width {
                let index = layer.parameter_start + j * layer.width + k;
                parameters[bias_start + k] += parameters[index] * shift;
                parameters[index] *= ratio;
            }
        }
    }
    let output = &layout.output;
    let bias_start = output.parameter_start + output.input_count * output.width;
    for k in 0..output.width {
        let ratio = previous.y_scale[k] / y_scale[k];
        for j in 0..output.input_count {
            parameters[output.parameter_start + j * output.width + k] *= ratio;
        }
        parameters[bias_start + k] =
            parameters[bias_start + k] * ratio + (previous.y_mean[k] - y_mean[k]) / y_scale[k];
    }
    parameters
}

/// Validate finite regularization, initialization scale, positive optimization budgets, and the validation division.
fn validate_options(options: &NeuralNetworkOptions) -> Result<()> {
    if options.hidden_layer_sizes.contains(&0)
        || !options.l2_regularization.is_finite()
        || options.l2_regularization < 0.0
        || [
            options.gradient_tolerance,
            options.loss_tolerance,
            options.initial_weight_scale,
        ]
        .iter()
        .any(|&v| !v.is_finite() || v <= 0.0)
        || options.maximum_iterations == 0
        || options.memory == 0
    {
        return Err(DesignOptError::InvalidInput("invalid neural layer sizes, regularization, tolerances, initialization scale, or budgets".into()));
    }
    if !(options.validation_fraction.is_finite()
        && (0.0..1.0).contains(&options.validation_fraction))
    {
        return Err(DesignOptError::InvalidInput(
            "validation_fraction must be finite and lie in [0, 1)".into(),
        ));
    }
    if options.validation_patience == 0 {
        return Err(DesignOptError::InvalidInput(
            "validation_patience must be positive".into(),
        ));
    }
    Ok(())
}

/// Build explicit flat parameter offsets and feature ranges, rejecting counts that overflow `usize`.
fn network_layout(
    inputs: usize,
    outputs: usize,
    options: &NeuralNetworkOptions,
) -> Result<NetworkLayout> {
    let mut hidden = Vec::new();
    let mut feature_count = inputs;
    let mut parameter_count = 0_usize;
    let mut previous_start = 0;
    let mut previous_width = inputs;
    for &width in &options.hidden_layer_sizes {
        let (input_start, input_count) = if options.connections == NeuralConnections::CascadeForward
        {
            (0, feature_count)
        } else {
            (previous_start, previous_width)
        };
        let count = input_count
            .checked_add(1)
            .and_then(|n| n.checked_mul(width))
            .ok_or_else(|| {
                DesignOptError::InvalidInput("neural parameter count overflows".into())
            })?;
        hidden.push(LayerLayout {
            input_start,
            input_count,
            width,
            feature_start: feature_count,
            parameter_start: parameter_count,
        });
        parameter_count = parameter_count.checked_add(count).ok_or_else(|| {
            DesignOptError::InvalidInput("neural parameter count overflows".into())
        })?;
        previous_start = feature_count;
        previous_width = width;
        feature_count = feature_count
            .checked_add(width)
            .ok_or_else(|| DesignOptError::InvalidInput("neural feature count overflows".into()))?;
    }
    let (input_start, input_count) = if options.connections == NeuralConnections::CascadeForward {
        (0, feature_count)
    } else {
        (previous_start, previous_width)
    };
    let output = LayerLayout {
        input_start,
        input_count,
        width: outputs,
        feature_start: 0,
        parameter_start: parameter_count,
    };
    parameter_count = parameter_count
        .checked_add(
            input_count
                .checked_add(1)
                .and_then(|n| n.checked_mul(outputs))
                .ok_or_else(|| {
                    DesignOptError::InvalidInput("neural output size overflows".into())
                })?,
        )
        .ok_or_else(|| DesignOptError::InvalidInput("neural output size overflows".into()))?;
    Ok(NetworkLayout {
        hidden,
        output,
        feature_count,
        parameter_count,
    })
}

/// Evaluate a hidden activation with stable logistic arithmetic.
fn activation(value: f64, kind: NeuralActivation) -> f64 {
    match kind {
        NeuralActivation::Tanh => value.tanh(),
        NeuralActivation::Logistic => {
            if value >= 0.0 {
                1.0 / (1.0 + (-value).exp())
            } else {
                let e = value.exp();
                e / (1.0 + e)
            }
        }
        NeuralActivation::Relu => value.max(0.0),
        NeuralActivation::Identity => value,
    }
}

/// Differentiate a hidden activation using its already calculated output. ReLU uses derivative zero at its kink.
fn activation_derivative(value: f64, kind: NeuralActivation) -> f64 {
    match kind {
        NeuralActivation::Tanh => 1.0 - value * value,
        NeuralActivation::Logistic => value * (1.0 - value),
        NeuralActivation::Relu => {
            if value > 0.0 {
                1.0
            } else {
                0.0
            }
        }
        NeuralActivation::Identity => 1.0,
    }
}

/// Start value of `Iterator::sum` for `f64`: negative zero. Adding a value to it returns that value unchanged,
/// also for positive zero. The layer loops start from it, so that each unit sum equals the per-unit `sum()`.
const SUM_START: f64 = -0.0;

/// Borrow parameters as one contiguous slice. Copy them only when the view is strided.
fn contiguous<'a>(values: &'a ArrayView1<'_, f64>) -> Cow<'a, [f64]> {
    match values.as_slice() {
        Some(slice) => Cow::Borrowed(slice),
        None => Cow::Owned(values.to_vec()),
    }
}

/// Write original inputs followed by every hidden output for one finite query into `features`.
///
/// Inputs: one query row, the layout, the flattened parameters, the activation, and a buffer of
/// `layout.feature_count` values. Every entry of the buffer is overwritten, so callers can reuse it.
fn forward_features(
    sample: ArrayView1<'_, f64>,
    layout: &NetworkLayout,
    parameters: &[f64],
    kind: NeuralActivation,
    features: &mut [f64],
) {
    for (feature, &value) in features.iter_mut().zip(sample) {
        *feature = value;
    }
    for layer in &layout.hidden {
        // A layer reads only features before its own range, so the two ranges never overlap.
        let (inputs, outputs) = features.split_at_mut(layer.feature_start);
        let units = &mut outputs[..layer.width];
        layer_values(inputs, layer, parameters, units);
        for unit in units.iter_mut() {
            *unit = activation(*unit, kind);
        }
    }
}

/// Write the affine value `b_k + sum_j f_j W_jk` of every unit `k` of one layer into `values`.
///
/// Inputs: the features (at least up to the end of the layer input range), the layer, the flattened parameters,
/// and a buffer of `layer.width` values. Weights are stored input-major: `W_jk` is at
/// `parameter_start + j * width + k`, and the biases follow all weights.
///
/// The loop reads the inputs `j` in the outer loop and the units `k` in the inner loop. Each pass then reads
/// one contiguous weight row, which the compiler can vectorize. Each unit still adds its terms in the order
/// `j = 0..input_count`, from the start value of `Iterator::sum`, and then adds its bias. So every value equals
/// the per-unit dot product `b_k + sum_j f_j W_jk` bit for bit.
fn layer_values(features: &[f64], layer: &LayerLayout, parameters: &[f64], values: &mut [f64]) {
    values.fill(SUM_START);
    for j in 0..layer.input_count {
        let input = features[layer.input_start + j];
        let start = layer.parameter_start + j * layer.width;
        for (value, &weight) in values
            .iter_mut()
            .zip(&parameters[start..start + layer.width])
        {
            *value += input * weight;
        }
    }
    let bias_start = layer.parameter_start + layer.input_count * layer.width;
    // Floating-point addition is commutative, so `sum + bias` has the bits of `bias + sum`.
    for (value, &bias) in values
        .iter_mut()
        .zip(&parameters[bias_start..bias_start + layer.width])
    {
        *value += bias;
    }
}

/// Initialize output weights by ridge-regularized weighted least squares. Keep hidden weights unchanged and do not penalize biases.
fn initialize_output(
    x: &Array2<f64>,
    y: &Array2<f64>,
    weights: ArrayView1<'_, f64>,
    layout: &NetworkLayout,
    parameters: &mut Array1<f64>,
    kind: NeuralActivation,
    regularization: f64,
) -> Result<()> {
    let mut features = Array2::ones((x.nrows(), layout.output.input_count + 1));
    let mut row = vec![0.0; layout.feature_count];
    let start = parameters.view();
    let start = contiguous(&start);
    for i in 0..x.nrows() {
        forward_features(x.row(i), layout, &start, kind, &mut row);
        for j in 0..layout.output.input_count {
            features[[i, j]] = row[layout.output.input_start + j];
        }
        features.row_mut(i).mapv_inplace(|v| v * weights[i].sqrt());
    }
    let target = DMatrix::from_fn(y.nrows(), y.ncols(), |i, j| weights[i].sqrt() * y[[i, j]]);
    let mut design = DMatrix::zeros(x.nrows() + layout.output.input_count, features.ncols());
    design
        .view_mut((0, 0), features.dim())
        .copy_from(&dense(features.view()));
    let mut response = DMatrix::zeros(design.nrows(), y.ncols());
    response.view_mut((0, 0), target.shape()).copy_from(&target);
    for j in 0..layout.output.input_count {
        design[(x.nrows() + j, j)] = regularization.sqrt();
    }
    let beta = least_squares(&design, &response, None)?.0;
    for j in 0..layout.output.input_count + 1 {
        for k in 0..y.ncols() {
            parameters[layout.output.parameter_start + j * y.ncols() + k] = beta[(j, k)];
        }
    }
    Ok(())
}

/// Return the weighted squared-error objective and its exact chain-rule gradient for every parameter.
///
/// Inputs: standardized rows and responses, normalized nonnegative row weights, the layout, and the flattened
/// parameters. Output: the loss and its gradient, or a numerical error when either is not finite.
/// Behavior: for each row with positive weight, the forward pass computes every feature, the output layer gives
/// the residuals, and back-propagation (the chain rule in reverse layer order) adds the parameter derivatives.
/// The per-row buffers are allocated once per call and reused for every row.
fn network_objective(
    x: &Array2<f64>,
    y: &Array2<f64>,
    weights: ArrayView1<'_, f64>,
    layout: &NetworkLayout,
    parameters: ArrayView1<'_, f64>,
    options: &NeuralNetworkOptions,
) -> Result<(f64, Array1<f64>)> {
    let parameters = contiguous(&parameters);
    let mut loss = 0.0;
    let mut gradient = vec![0.0; parameters.len()];
    let widest = layout
        .hidden
        .iter()
        .map(|layer| layer.width)
        .chain(std::iter::once(layout.output.width))
        .max()
        .unwrap_or(0);
    let mut features = vec![0.0; layout.feature_count];
    let mut feature_gradient = vec![0.0; layout.feature_count];
    let mut deltas = vec![0.0; widest];
    for i in 0..x.nrows() {
        if weights[i] == 0.0 {
            continue;
        }
        forward_features(
            x.row(i),
            layout,
            &parameters,
            options.activation,
            &mut features,
        );
        feature_gradient.fill(0.0);
        let outputs = &mut deltas[..layout.output.width];
        layer_values(&features, &layout.output, &parameters, outputs);
        for (k, value) in outputs.iter_mut().enumerate() {
            let residual = *value - y[[i, k]];
            loss += 0.5 * weights[i] * residual * residual;
            *value = weights[i] * residual;
        }
        accumulate_layer_gradient(
            &features,
            &mut feature_gradient,
            &layout.output,
            &parameters,
            &mut gradient,
            outputs,
            x.ncols(),
        );
        for layer in layout.hidden.iter().rev() {
            let units = &mut deltas[..layer.width];
            for (k, delta) in units.iter_mut().enumerate() {
                *delta = feature_gradient[layer.feature_start + k]
                    * activation_derivative(features[layer.feature_start + k], options.activation);
            }
            accumulate_layer_gradient(
                &features,
                &mut feature_gradient,
                layer,
                &parameters,
                &mut gradient,
                units,
                x.ncols(),
            );
        }
    }
    for layer in layout.hidden.iter().chain(std::iter::once(&layout.output)) {
        for j in 0..layer.input_count * layer.width {
            let index = layer.parameter_start + j;
            loss += 0.5 * options.l2_regularization * parameters[index] * parameters[index];
            gradient[index] += options.l2_regularization * parameters[index];
        }
    }
    if !loss.is_finite() || !gradient.iter().all(|v| v.is_finite()) {
        return Err(DesignOptError::Numerical(
            "neural objective or gradient is not finite".into(),
        ));
    }
    Ok((loss, Array1::from(gradient)))
}

/// Add one layer's parameter derivatives and propagate its unit derivatives to its hidden inputs.
///
/// Inputs: the row features, the feature derivatives so far, the layer, the parameters, the gradient, the unit
/// derivatives `delta_k = dL/dz_k`, and the count of original network inputs.
/// For each input `j`, the weight derivatives `f_j delta_k` fill one contiguous gradient row, and the feature
/// derivative gains `sum_k W_jk delta_k` with `k` in increasing order, as a loop over units adds it.
/// Each bias derivative gains `delta_k`.
/// The loss does not need derivatives with respect to the original inputs, so features below `original_inputs`
/// receive no propagation. For a feed-forward network, the first hidden layer then propagates nothing.
fn accumulate_layer_gradient(
    features: &[f64],
    feature_gradient: &mut [f64],
    layer: &LayerLayout,
    parameters: &[f64],
    gradient: &mut [f64],
    deltas: &[f64],
    original_inputs: usize,
) {
    for j in 0..layer.input_count {
        let feature = layer.input_start + j;
        let input = features[feature];
        let start = layer.parameter_start + j * layer.width;
        for (derivative, &delta) in gradient[start..start + layer.width].iter_mut().zip(deltas) {
            *derivative += input * delta;
        }
        if feature >= original_inputs {
            let mut propagated = feature_gradient[feature];
            for (&weight, &delta) in parameters[start..start + layer.width].iter().zip(deltas) {
                propagated += weight * delta;
            }
            feature_gradient[feature] = propagated;
        }
    }
    let bias_start = layer.parameter_start + layer.input_count * layer.width;
    for (derivative, &delta) in gradient[bias_start..bias_start + layer.width]
        .iter_mut()
        .zip(deltas)
    {
        *derivative += delta;
    }
}

/// Standardized rows of one side of a validation division, with observation weights renormalized to sum 1.
struct WeightedRows {
    /// Standardized inputs, one row per observation.
    x: Array2<f64>,
    /// Standardized responses, one row per observation.
    y: Array2<f64>,
    /// Nonnegative observation weights that sum to 1.
    weights: Array1<f64>,
}

impl WeightedRows {
    /// Select `rows` of the standardized inputs, responses, and weights, and renormalize the selected weights.
    ///
    /// Inputs: standardized matrices and nonnegative weights of every accepted row, and ascending row indices.
    /// Output: the selected rows. Errors: `InvalidInput` when the selected weights have zero mass.
    fn select(
        x: &Array2<f64>,
        y: &Array2<f64>,
        weights: &Array1<f64>,
        rows: &[usize],
    ) -> Result<Self> {
        let selected = weights.select(Axis(0), rows);
        let mass = selected.sum();
        if !mass.is_finite() || mass <= 0.0 {
            return Err(DesignOptError::InvalidInput(
                "validation_fraction leaves zero observation weight in the training or validation rows"
                    .into(),
            ));
        }
        Ok(Self {
            x: x.select(Axis(0), rows),
            y: y.select(Axis(0), rows),
            weights: selected / mass,
        })
    }
}

/// Return the validation loss `0.5 * sum_i w_i * sum_k r_ik^2` of one parameter vector, without the L2 penalty.
///
/// Inputs: the validation rows, the layout, the flattened parameters, and the activation. Output: the loss in
/// standardized response coordinates. It uses the forward pass only. A nonfinite network output gives a NaN or
/// infinite loss instead of an error, so the caller can count it as a validation failure. Rows with zero weight
/// are skipped, as in the training objective.
fn validation_loss(
    rows: &WeightedRows,
    layout: &NetworkLayout,
    parameters: &Array1<f64>,
    kind: NeuralActivation,
) -> f64 {
    let parameters = parameters.view();
    let parameters = contiguous(&parameters);
    let mut features = vec![0.0; layout.feature_count];
    let mut outputs = vec![0.0; layout.output.width];
    let mut loss = 0.0;
    for i in 0..rows.x.nrows() {
        if rows.weights[i] == 0.0 {
            continue;
        }
        forward_features(rows.x.row(i), layout, &parameters, kind, &mut features);
        layer_values(&features, &layout.output, &parameters, &mut outputs);
        for (k, &value) in outputs.iter().enumerate() {
            let residual = value - rows.y[[i, k]];
            loss += 0.5 * rows.weights[i] * residual * residual;
        }
    }
    loss
}

/// Record of validation early stopping during one training run.
///
/// Behavior: `record` evaluates and appends the validation loss of one iterate. A finite loss strictly lower than
/// the best so far becomes the new best: the record keeps a copy of its parameters and resets the failure count.
/// Every other loss, also an equal loss (a plateau) and a nonfinite loss, adds one failure. The caller stops
/// training when the count reaches the patience. Keeping the best iterate and stopping after `patience` failures
/// is validation early stopping.
struct ValidationMonitor<'a> {
    /// Held-out rows of the division.
    rows: &'a WeightedRows,
    /// Validation loss of each recorded iterate; index 0 is the start.
    losses: Vec<f64>,
    /// Index into `losses` of the lowest finite loss, or `None` while no recorded loss is finite.
    best_iteration: Option<usize>,
    /// Copy of the parameters of `best_iteration`.
    best_parameters: Option<Array1<f64>>,
    /// Recorded iterates since the last new lowest loss.
    failures: usize,
}

impl<'a> ValidationMonitor<'a> {
    /// Start an empty record for the held-out `rows`.
    fn new(rows: &'a WeightedRows) -> Self {
        Self {
            rows,
            losses: Vec::new(),
            best_iteration: None,
            best_parameters: None,
            failures: 0,
        }
    }

    /// Evaluate and record one iterate, then update the best iterate and the failure count.
    fn record(&mut self, parameters: &Array1<f64>, layout: &NetworkLayout, kind: NeuralActivation) {
        let value = validation_loss(self.rows, layout, parameters, kind);
        self.losses.push(value);
        let best = self.best_iteration.map(|index| self.losses[index]);
        if value.is_finite() && best.is_none_or(|best| value < best) {
            self.best_iteration = Some(self.losses.len() - 1);
            self.best_parameters = Some(parameters.clone());
            self.failures = 0;
        } else {
            self.failures += 1;
        }
    }
}

/// Minimize the network objective by limited-memory BFGS directions and an Armijo backtracking line search.
/// Keep only curvature pairs with positive resolvable inner products, as required for a descent approximation.
///
/// Inputs: the standardized training rows, their normalized weights, the layout, the start, the options, and the
/// optional held-out validation rows. With validation rows, the run records the validation loss at the start and
/// after each accepted step. It tests the patience rule right after each step's record, before the loss-tolerance
/// test and before the iteration limit can end the loop, so a patience stop wins at the same iterate.
/// Output: the returned parameters and the diagnostics. With validation, the returned parameters are those of the
/// lowest validation loss, whatever ended training, and the final objective evaluation reports their training loss
/// and gradient norm. Errors: a nonfinite training objective at the start, a failed line search, or, with
/// validation, no finite validation loss at any recorded iterate (`Numerical`).
fn train_network(
    x: &Array2<f64>,
    y: &Array2<f64>,
    weights: ArrayView1<'_, f64>,
    layout: &NetworkLayout,
    mut parameters: Array1<f64>,
    options: &NeuralNetworkOptions,
    validation: Option<&WeightedRows>,
) -> Result<(Array1<f64>, NeuralFitDiagnostics)> {
    let (mut loss, mut gradient) =
        network_objective(x, y, weights, layout, parameters.view(), options)?;
    let mut evaluations = 1;
    let mut iterations = 0;
    let mut termination = NeuralTrainingTermination::IterationLimit;
    let mut history = options.retain_history.then(Vec::new);
    let mut pairs: VecDeque<(Array1<f64>, Array1<f64>, f64)> = VecDeque::new();
    // The start entry is recorded, but the patience rule is tested only after accepted steps.
    let mut monitor = validation.map(ValidationMonitor::new);
    if let Some(monitor) = &mut monitor {
        monitor.record(&parameters, layout, options.activation);
    }
    for iteration in 0..options.maximum_iterations {
        let norm = gradient.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if norm <= options.gradient_tolerance {
            termination = NeuralTrainingTermination::GradientTolerance;
            break;
        }
        let mut q = gradient.clone();
        let mut alphas = vec![0.0; pairs.len()];
        for (k, (s, y, rho)) in pairs.iter().enumerate().rev() {
            alphas[k] = rho * s.dot(&q);
            q -= &(y * alphas[k]);
        }
        let gamma = pairs.back().map_or(1.0, |(s, y, _)| s.dot(y) / y.dot(y));
        let mut direction = q * gamma;
        for (k, (s, y, rho)) in pairs.iter().enumerate() {
            let beta = rho * y.dot(&direction);
            direction += &(s * (alphas[k] - beta));
        }
        direction.mapv_inplace(|v| -v);
        let mut slope = gradient.dot(&direction);
        if !slope.is_finite() || slope >= 0.0 {
            direction = -&gradient;
            slope = -gradient.dot(&gradient);
            pairs.clear();
        }
        let mut step = 1.0;
        let mut accepted = None;
        for _ in 0..50 {
            let trial = &parameters + &(&direction * step);
            evaluations += 1;
            match network_objective(x, y, weights, layout, trial.view(), options) {
                Ok((candidate, derivative)) if candidate <= loss + 1e-4 * step * slope => {
                    accepted = Some((trial, candidate, derivative));
                    break;
                }
                Ok(_) | Err(DesignOptError::Numerical(_)) => {
                    step *= 0.5;
                }
                Err(error) => return Err(error),
            }
        }
        let (trial, candidate, derivative) = accepted.ok_or_else(|| {
            DesignOptError::Numerical(
                "neural line search could not find a finite improving step".into(),
            )
        })?;
        let s = &trial - &parameters;
        let difference = &derivative - &gradient;
        let curvature = s.dot(&difference);
        if curvature > f64::EPSILON * s.dot(&s).sqrt() * difference.dot(&difference).sqrt() {
            if pairs.len() == options.memory {
                pairs.pop_front();
            }
            pairs.push_back((s, difference, 1.0 / curvature));
        }
        let decrease = loss - candidate;
        let old_loss = loss;
        parameters = trial;
        loss = candidate;
        gradient = derivative;
        iterations = iteration + 1;
        if let Some(history) = &mut history {
            history.push(NeuralTrainingStep {
                iteration: iterations,
                loss,
                gradient_norm: gradient.iter().map(|v| v.abs()).fold(0.0_f64, f64::max),
                step_length: step,
            });
        }
        if let Some(monitor) = &mut monitor {
            monitor.record(&parameters, layout, options.activation);
            if monitor.failures >= options.validation_patience {
                termination = NeuralTrainingTermination::ValidationPatience;
                break;
            }
        }
        if decrease <= options.loss_tolerance * old_loss.abs().max(loss.abs()).max(1.0) {
            termination = NeuralTrainingTermination::LossTolerance;
            break;
        }
    }
    let mut validation_record = None;
    if let Some(monitor) = monitor {
        let (Some(best_iteration), Some(best_parameters)) =
            (monitor.best_iteration, monitor.best_parameters)
        else {
            return Err(DesignOptError::Numerical(
                "neural validation loss is not finite at any recorded iterate".into(),
            ));
        };
        parameters = best_parameters;
        let best_loss = monitor.losses[best_iteration];
        validation_record = Some((monitor.losses, best_iteration, best_loss));
    }
    let (final_loss, final_gradient) =
        network_objective(x, y, weights, layout, parameters.view(), options)?;
    evaluations += 1;
    loss = final_loss;
    gradient = final_gradient;
    // With validation, the returned parameters can be an earlier iterate, so a small gradient there does not
    // replace the condition that ended the loop.
    if validation_record.is_none()
        && gradient.iter().map(|v| v.abs()).fold(0.0_f64, f64::max) <= options.gradient_tolerance
    {
        termination = NeuralTrainingTermination::GradientTolerance;
    }
    let validation_stopped = termination == NeuralTrainingTermination::ValidationPatience;
    let (validation_losses, best_validation_iteration, best_validation_loss) =
        match validation_record {
            Some((losses, iteration, best)) => (Some(losses), Some(iteration), Some(best)),
            None => (None, None, None),
        };
    Ok((
        parameters,
        NeuralFitDiagnostics {
            converged: termination != NeuralTrainingTermination::IterationLimit,
            termination,
            iterations,
            objective_evaluations: evaluations,
            loss,
            gradient_norm: gradient.iter().map(|v| v.abs()).fold(0.0_f64, f64::max),
            parameter_count: layout.parameter_count,
            history,
            elapsed_seconds: 0.0,
            validation_rows: None,
            validation_stopped: best_validation_iteration.map(|_| validation_stopped),
            validation_losses,
            best_validation_iteration,
            best_validation_loss,
        },
    ))
}
