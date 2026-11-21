//! Native feed-forward and cascade-forward neural response models.
//!
//! Cascade layers receive original inputs and every preceding hidden activation.
//! The analytic gradient follows these same connections in reverse using the chain rule.
//! A limited-memory quasi-Newton search minimizes weighted squared error plus squared-weight regularization.

use crate::gaussian_process::{location_scale, transform};
use crate::linalg::{dense, least_squares};
use crate::protocol::{appended_training, unfitted, validate_query};
use crate::{Prediction, PredictionModel, SurrogateModel, TrainableModel, TrainingData};
use designopt_core::{DesignOptError, Result};
use nalgebra::DMatrix;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::borrow::Cow;
use std::collections::VecDeque;
use std::time::Instant;

/// Hidden-unit response functions. Output units remain linear for regression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NeuralActivation {
    Tanh,
    Logistic,
    Relu,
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

/// Native neural training controls. Larger networks and budgets increase work and can change fit quality.
#[derive(Debug, Clone)]
pub struct NeuralNetworkOptions {
    pub hidden_layer_sizes: Vec<usize>,
    pub activation: NeuralActivation,
    pub connections: NeuralConnections,
    pub standardize_inputs: bool,
    pub standardize_outputs: bool,
    pub l2_regularization: f64,
    pub maximum_iterations: usize,
    pub gradient_tolerance: f64,
    pub loss_tolerance: f64,
    /// Positive multiplier of the Glorot (Xavier) uniform bound `sqrt(6 / (fan_in + fan_out))`.
    /// Every weight and bias of a layer starts uniform on `[-bound, bound]`. The default 1 is the
    /// rule of scikit-learn `MLPRegressor`.
    ///
    /// Theory: for hyperbolic-tangent units, this bound keeps the variance of activations and
    /// back-propagated derivatives about equal between layers. Units then start in their nonlinear
    /// range. Random biases give each unit its own offset. A small start with zero biases makes every
    /// unit an almost linear, odd function of the standardized inputs. The units are then almost
    /// interchangeable, and L-BFGS needs many iterations to separate them.
    pub initial_weight_scale: f64,
    pub seed: u64,
    pub memory: usize,
    pub initialize_output_least_squares: bool,
    pub allow_nonconvergence: bool,
    pub retain_history: bool,
    /// Start `SurrogateModel::update` from the previous fitted parameters instead of the seeded Glorot start.
    /// Default false. The warm start applies when a fit exists and the layer sizes, connections, activation,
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
}

impl Default for NeuralNetworkOptions {
    /// Return the network base: 10 hidden hyperbolic-tangent units, zero L2, L-BFGS, and 1000 iterations.
    ///
    /// Inputs and outputs are standardized, so L2 acts in standardized output units.
    /// An untuned comparison on four smooth responses (1 to 8 variables, 20 to 200 rows) favored this
    /// base in 10 of 12 cases, often by a factor of 3 to 10 in holdout error against ReLU units on
    /// raw outputs. Tradeoff: 1000 iterations cost more than a smaller limit.
    /// The start is the Glorot uniform rule with random biases (`initial_weight_scale = 1`), followed by a
    /// least-squares solve of the output layer.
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
        }
    }
}

impl NeuralNetworkOptions {
    /// Return cascade-forward defaults with unpenalized mean squared error on every accepted training row.
    /// The L2 default of zero gives the unpenalized mean squared error, as in DesignOptPy.
    /// An explicit positive coefficient remains available.
    /// The cascade network keeps its own limit of 500 iterations.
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
    GradientTolerance,
    LossTolerance,
    IterationLimit,
}

/// One accepted training step. The gradient norm is the largest absolute parameter derivative.
#[derive(Debug, Clone, serde::Serialize)]
pub struct NeuralTrainingStep {
    pub iteration: usize,
    pub loss: f64,
    pub gradient_norm: f64,
    pub step_length: f64,
}

/// Training evidence retained independently of full optimization history.
#[derive(Debug, Clone, serde::Serialize)]
pub struct NeuralFitDiagnostics {
    pub converged: bool,
    pub termination: NeuralTrainingTermination,
    pub iterations: usize,
    pub objective_evaluations: usize,
    pub loss: f64,
    pub gradient_norm: f64,
    pub parameter_count: usize,
    pub history: Option<Vec<NeuralTrainingStep>>,
    pub elapsed_seconds: f64,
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

/// Native multi-output neural response model with selectable feed-forward or cascade-forward connections.
/// Training uses limited-memory Broyden-Fletcher-Goldfarb-Shanno (BFGS) updates.
/// They approximate inverse curvature from recent parameter and gradient changes.
/// This is a deterministic native optimizer for a supplied seed, not an exact SciPy or scikit-learn reproduction.
#[derive(Debug, Clone, Default)]
pub struct NeuralNetworkSurrogate {
    pub options: NeuralNetworkOptions,
    data: Option<TrainingData>,
    fitted: Option<NetworkFit>,
    pub diagnostics: Option<NeuralFitDiagnostics>,
    /// True when the last fit started from the previous fitted parameters.
    warm_started: bool,
}

impl NeuralNetworkSurrogate {
    /// Construct an unfitted network. Empty hidden-layer sizes select a linear output layer.
    pub fn new(options: NeuralNetworkOptions) -> Self {
        Self {
            options,
            ..Self::default()
        }
    }

    /// Construct an unfitted cascade-forward network while preserving the supplied numerical training controls.
    pub fn cascade_forward(options: Option<NeuralNetworkOptions>) -> Self {
        let mut options = options.unwrap_or_else(NeuralNetworkOptions::cascade_forward);
        options.connections = NeuralConnections::CascadeForward;
        Self::new(options)
    }

    /// Return fitted flattened weights and biases, or `None` before fitting.
    pub fn parameters(&self) -> Option<&Array1<f64>> {
        self.fitted.as_ref().map(|fit| &fit.parameters)
    }
}

impl PredictionModel for NeuralNetworkSurrogate {
    /// Evaluate fitted hidden activations and linear outputs. Response uncertainty is unavailable.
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
    /// Fit native squared-error neural regression to finite paired observations.
    fn fit(&mut self, samples: ArrayView2<'_, f64>, measures: ArrayView2<'_, f64>) -> Result<()> {
        self.fit_weighted(samples, measures, None)
    }

    /// Minimize half the weighted mean squared residual sum plus half the L2 weight penalty.
    /// Normalize observation weights to sum one. Biases are not penalized.
    /// Report iteration-limit candidates as nonconverged and commit them only under the configured policy.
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

    /// Append compatible finite observations and refit all rows without weights.
    /// With `options.warm_start_updates`, training starts from the previous fitted parameters when the network
    /// layout is unchanged. Otherwise this is the append-and-refit update of every model.
    fn update(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
    ) -> Result<()> {
        let combined = appended_training(self.training_data(), samples, measures)?;
        self.train(
            combined.samples.view(),
            combined.measures.view(),
            None,
            self.options.warm_start_updates,
        )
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
    /// Commit the fit only after successful training under the configured convergence policy.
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
                let mut rng = ChaCha8Rng::seed_from_u64(self.options.seed);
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
                        &x,
                        &y,
                        weights.view(),
                        &layout,
                        &mut parameters,
                        self.options.activation,
                        self.options.l2_regularization,
                    )?;
                }
                parameters
            }
        };
        let (parameters, mut diagnostics) =
            train_network(&x, &y, weights.view(), &layout, parameters, &self.options)?;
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

/// Validate finite regularization, initialization scale, and positive optimization budgets.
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

/// Minimize the network objective by limited-memory BFGS directions and an Armijo backtracking line search.
/// Keep only curvature pairs with positive resolvable inner products, as required for a descent approximation.
fn train_network(
    x: &Array2<f64>,
    y: &Array2<f64>,
    weights: ArrayView1<'_, f64>,
    layout: &NetworkLayout,
    mut parameters: Array1<f64>,
    options: &NeuralNetworkOptions,
) -> Result<(Array1<f64>, NeuralFitDiagnostics)> {
    let (mut loss, mut gradient) =
        network_objective(x, y, weights, layout, parameters.view(), options)?;
    let mut evaluations = 1;
    let mut iterations = 0;
    let mut termination = NeuralTrainingTermination::IterationLimit;
    let mut history = options.retain_history.then(Vec::new);
    let mut pairs: VecDeque<(Array1<f64>, Array1<f64>, f64)> = VecDeque::new();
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
        if decrease <= options.loss_tolerance * old_loss.abs().max(loss.abs()).max(1.0) {
            termination = NeuralTrainingTermination::LossTolerance;
            break;
        }
    }
    let (final_loss, final_gradient) =
        network_objective(x, y, weights, layout, parameters.view(), options)?;
    evaluations += 1;
    loss = final_loss;
    gradient = final_gradient;
    if gradient.iter().map(|v| v.abs()).fold(0.0_f64, f64::max) <= options.gradient_tolerance {
        termination = NeuralTrainingTermination::GradientTolerance;
    }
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
        },
    ))
}
