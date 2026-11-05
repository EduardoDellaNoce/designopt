//! Native feed-forward and cascade-forward neural response models.
//!
//! Cascade layers receive original inputs and every preceding hidden activation.
//! The analytic gradient follows these same connections in reverse using the chain rule.
//! A limited-memory quasi-Newton search minimizes weighted squared error plus squared-weight regularization.

use crate::gaussian_process::{location_scale, transform};
use crate::linalg::{dense, least_squares};
use crate::protocol::{unfitted, validate_query};
use crate::{Prediction, PredictionModel, SurrogateModel, TrainableModel, TrainingData};
use designopt_core::{DesignOptError, Result};
use nalgebra::DMatrix;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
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

#[derive(Debug, Clone)]
struct LayerLayout {
    input_start: usize,
    input_count: usize,
    width: usize,
    feature_start: usize,
    parameter_start: usize,
}

#[derive(Debug, Clone)]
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
        for i in 0..x.nrows() {
            let features = forward_features(
                x.row(i),
                &fit.layout,
                fit.parameters.view(),
                fit.options.activation,
            );
            for j in 0..means.ncols() {
                means[[i, j]] =
                    output_value(&features, &fit.layout.output, fit.parameters.view(), j)
                        * fit.y_scale[j]
                        + fit.y_mean[j];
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
        // Glorot (Xavier) uniform start: every weight and bias of a layer is uniform on [-b, b] with
        // b = initial_weight_scale * sqrt(6 / (fan_in + fan_out)). Random biases give each unit its own offset.
        let mut rng = ChaCha8Rng::seed_from_u64(self.options.seed);
        let mut parameters = Array1::zeros(layout.parameter_count);
        for layer in layout.hidden.iter().chain(std::iter::once(&layout.output)) {
            let bound = self.options.initial_weight_scale
                * (6.0 / (layer.input_count + layer.width) as f64).sqrt();
            for k in 0..(layer.input_count + 1) * layer.width {
                parameters[layer.parameter_start + k] = bound * (2.0 * rng.random::<f64>() - 1.0);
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
        Ok(())
    }
}

impl SurrogateModel for NeuralNetworkSurrogate {
    fn training_data(&self) -> Option<&TrainingData> {
        self.data.as_ref()
    }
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

/// Populate original inputs followed by every hidden output for one finite query.
fn forward_features(
    sample: ArrayView1<'_, f64>,
    layout: &NetworkLayout,
    parameters: ArrayView1<'_, f64>,
    kind: NeuralActivation,
) -> Vec<f64> {
    let mut features = vec![0.0; layout.feature_count];
    for j in 0..sample.len() {
        features[j] = sample[j];
    }
    for layer in &layout.hidden {
        for k in 0..layer.width {
            features[layer.feature_start + k] =
                activation(output_value(&features, layer, parameters, k), kind);
        }
    }
    features
}

/// Evaluate one layer's affine unit from its explicit feature range and flattened weight/bias offsets.
fn output_value(
    features: &[f64],
    layer: &LayerLayout,
    parameters: ArrayView1<'_, f64>,
    output: usize,
) -> f64 {
    parameters[layer.parameter_start + layer.input_count * layer.width + output]
        + (0..layer.input_count)
            .map(|j| {
                features[layer.input_start + j]
                    * parameters[layer.parameter_start + j * layer.width + output]
            })
            .sum::<f64>()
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
    for i in 0..x.nrows() {
        let row = forward_features(x.row(i), layout, parameters.view(), kind);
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
fn network_objective(
    x: &Array2<f64>,
    y: &Array2<f64>,
    weights: ArrayView1<'_, f64>,
    layout: &NetworkLayout,
    parameters: ArrayView1<'_, f64>,
    options: &NeuralNetworkOptions,
) -> Result<(f64, Array1<f64>)> {
    let mut loss = 0.0;
    let mut gradient = Array1::zeros(parameters.len());
    for i in 0..x.nrows() {
        if weights[i] == 0.0 {
            continue;
        }
        let features = forward_features(x.row(i), layout, parameters, options.activation);
        let mut feature_gradient = vec![0.0; features.len()];
        for k in 0..y.ncols() {
            let residual = output_value(&features, &layout.output, parameters, k) - y[[i, k]];
            loss += 0.5 * weights[i] * residual * residual;
            let delta = weights[i] * residual;
            accumulate_layer_gradient(
                &features,
                &mut feature_gradient,
                &layout.output,
                parameters,
                &mut gradient,
                k,
                delta,
            );
        }
        for layer in layout.hidden.iter().rev() {
            for k in 0..layer.width {
                let delta = feature_gradient[layer.feature_start + k]
                    * activation_derivative(features[layer.feature_start + k], options.activation);
                accumulate_layer_gradient(
                    &features,
                    &mut feature_gradient,
                    layer,
                    parameters,
                    &mut gradient,
                    k,
                    delta,
                );
            }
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
    Ok((loss, gradient))
}

/// Add one unit's parameter derivatives and propagate its derivative to all connected earlier features.
fn accumulate_layer_gradient(
    features: &[f64],
    feature_gradient: &mut [f64],
    layer: &LayerLayout,
    parameters: ArrayView1<'_, f64>,
    gradient: &mut Array1<f64>,
    output: usize,
    delta: f64,
) {
    for j in 0..layer.input_count {
        let index = layer.parameter_start + j * layer.width + output;
        gradient[index] += features[layer.input_start + j] * delta;
        feature_gradient[layer.input_start + j] += parameters[index] * delta;
    }
    gradient[layer.parameter_start + layer.input_count * layer.width + output] += delta;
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
