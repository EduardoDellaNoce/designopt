//! Gaussian random Fourier features with epsilon-insensitive linear regression.
//!
//! This learner has a different loss from kernel ridge regression. Keep their names and fitted states distinct.
//! Normalize relative observation weights, standardize by their unbiased sample spread, map features, then solve the bounded dual.
//!
//! Theory: the map `sqrt(2 / D) cos(W^T u + phase)`, with Gaussian frequencies of deviation `sqrt(2) / kernel_scale`
//! and uniform phases, approximates the Gaussian kernel `exp(-||u - v||^2 / kernel_scale^2)` (random Fourier
//! features). A linear model in these features then minimizes
//! `lambda / 2 ||parameters||^2 + sum(w_i max(0, |residual_i| - epsilon))` after the response median is
//! subtracted. Exact dual coordinate steps solve it; convergence is declared on the projected subgradient
//! residual after a full sweep. The approximation trades accuracy for work. Exactly constant columns keep
//! scale one, so rounding noise is not amplified. The native ChaCha stream differs from scikit-learn, so equal
//! seeds give other features there.

use crate::protocol::{normalized_observation_weights, unfitted, validate_query};
use crate::{Prediction, PredictionModel, SurrogateModel, TrainableModel, TrainingData};
use designopt_core::{DesignOptError, Result};
use ndarray::linalg::general_mat_mul;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, Slice};
use rand::{Rng, SeedableRng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;
use std::time::Instant;

/// Settings of the random-feature Gaussian learner. Positive finite scales and regularization are required.
#[derive(Debug, Clone)]
pub struct RandomFeatureKernelOptions {
    pub kernel_scale: f64,
    /// None uses the next power of two at or above 32*dimensions, capped at 32768.
    pub n_components: Option<usize>,
    /// None uses 1/n, where n counts retained positive-weight observations.
    pub regularization: Option<f64>,
    /// None uses Hazen interquartile range/13.49, or 0.1 when that spread is zero.
    pub epsilon: Option<f64>,
    /// Maximum dual sweeps. Default 1000. The limit keeps the last finite iterate and reports nonconvergence.
    pub maximum_iterations: usize,
    /// Maximum projected dual coordinate optimality residual for declared convergence. Default 1e-4.
    pub tolerance: f64,
    pub seed: u64,
    pub retain_history: bool,
}

impl Default for RandomFeatureKernelOptions {
    fn default() -> Self {
        Self {
            kernel_scale: 1.0,
            n_components: None,
            regularization: None,
            epsilon: None,
            maximum_iterations: 1000,
            tolerance: 1e-4,
            seed: 0,
            retain_history: false,
        }
    }
}

/// Numerical solver termination. An iteration limit retains the finite last iterate and reports nonconvergence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum RandomFeatureTermination {
    OptimalityTolerance,
    IterationLimit,
}

/// Per-output fitted settings and actual dual-solver evidence.
#[derive(Debug, Clone, serde::Serialize)]
pub struct RandomFeatureOutputDiagnostics {
    pub regularization: f64,
    pub epsilon: f64,
    pub offset: f64,
    pub termination: RandomFeatureTermination,
    pub converged: bool,
    pub iterations: usize,
    pub coordinate_updates: usize,
    pub maximum_optimality_residual: f64,
    /// Primal objective including the penalized residual intercept, as in LinearSVR.
    pub objective: f64,
    pub objective_history: Option<Vec<f64>>,
}

/// Finite-row ownership, active observation count, design standardization, and independent output diagnostics.
#[derive(Debug, Clone, serde::Serialize)]
pub struct RandomFeatureKernelDiagnostics {
    pub accepted_rows: usize,
    pub discarded_rows: usize,
    pub positive_weight_rows: usize,
    pub n_components: usize,
    pub center: Array1<f64>,
    pub scale: Array1<f64>,
    pub outputs: Vec<RandomFeatureOutputDiagnostics>,
    pub elapsed_seconds: f64,
}

#[derive(Debug, Clone)]
struct RandomFeatureFit {
    center: Array1<f64>,
    scale: Array1<f64>,
    frequencies: Array2<f64>,
    phases: Array1<f64>,
    coefficients: Array2<f64>,
    offsets: Array1<f64>,
}

/// Native random-feature epsilon-insensitive response model for finite sample-major designs.
/// Remove zero-weight rows before resolving sample spread, feature count, regularization, and epsilon.
/// The approximate Gaussian kernel is exp(-||u-v||^2/kernel_scale^2). Independent Gaussian frequencies approximate this kernel.
/// A median response offset reduces the effect of the penalized linear intercept. Uncertainty remains unavailable.
/// The native seeded generator differs from scikit-learn's generator; random approximations need not coincide.
#[derive(Debug, Clone, Default)]
pub struct RandomFeatureKernelSurrogate {
    pub options: RandomFeatureKernelOptions,
    data: Option<TrainingData>,
    fitted: Option<RandomFeatureFit>,
    pub diagnostics: Option<RandomFeatureKernelDiagnostics>,
}

impl RandomFeatureKernelSurrogate {
    /// Construct an unfitted learner with explicit controls. Validate numerical domains during fitting.
    pub fn new(options: RandomFeatureKernelOptions) -> Self {
        Self {
            options,
            ..Self::default()
        }
    }
}

impl PredictionModel for RandomFeatureKernelSurrogate {
    /// Predict finite aligned queries using the retained standardization and feature map. Reject derived arithmetic overflow.
    /// The rows are mapped in blocks of bounded memory; the means do not depend on the block size.
    fn predict(&self, samples: ArrayView2<'_, f64>) -> Result<Prediction> {
        let fit = self.fitted.as_ref().ok_or_else(unfitted)?;
        validate_query(samples, fit.center.len())?;
        let mean = blocked_mean(fit, samples, &fit.coefficients, &fit.offsets)?;
        Prediction::new(mean, None, None)
    }

    /// Evaluate only requested output coefficients, preserving order and repetitions.
    /// Empty queries or selections validate widths and indices without constructing a feature map.
    fn predict_selected(
        &self,
        samples: ArrayView2<'_, f64>,
        outputs: &[usize],
    ) -> Result<Prediction> {
        let fit = self.fitted.as_ref().ok_or_else(unfitted)?;
        validate_query(samples, fit.center.len())?;
        if outputs.iter().any(|&j| j >= fit.coefficients.ncols()) {
            return Err(DesignOptError::InvalidInput(
                "prediction output index is out of range".into(),
            ));
        }
        if samples.nrows() == 0 || outputs.is_empty() {
            return Prediction::new(Array2::zeros((samples.nrows(), outputs.len())), None, None);
        }
        let mean = blocked_mean(
            fit,
            samples,
            &fit.coefficients.select(Axis(1), outputs),
            &fit.offsets.select(Axis(0), outputs),
        )?;
        Prediction::new(mean, None, None)
    }
}

impl TrainableModel for RandomFeatureKernelSurrogate {
    /// Fit independent scalar epsilon-insensitive models with equal observation weights.
    fn fit(&mut self, samples: ArrayView2<'_, f64>, measures: ArrayView2<'_, f64>) -> Result<()> {
        self.fit_weighted(samples, measures, None)
    }

    /// Fit relative-weighted Gaussian features. Common positive weight scaling leaves the objective unchanged.
    /// The bounded dual minimizes 0.5*||Z^T beta||^2 - y^T beta + epsilon*sum(abs(beta)), |beta_i|<=w_i/lambda.
    /// Z includes the penalized residual intercept. Cyclic exact coordinate minimizers retain visible optimality evidence.
    fn fit_weighted(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        weights: Option<ArrayView1<'_, f64>>,
    ) -> Result<()> {
        let start = Instant::now();
        validate_options(&self.options)?;
        let data = TrainingData::from_relative_weights(samples, measures, weights)?;
        let active: Vec<usize> = (0..data.samples.nrows())
            .filter(|&i| data.sample_weights.as_ref().is_none_or(|w| w[i] > 0.0))
            .collect();
        let x = data.samples.select(Axis(0), &active);
        let y = data.measures.select(Axis(0), &active);
        let raw_weights = data
            .sample_weights
            .as_ref()
            .map(|w| w.select(Axis(0), &active));
        let probability =
            normalized_observation_weights(raw_weights.as_ref().map(|w| w.view()), x.nrows())?;
        let (center, scale) = weighted_standardization(x.view(), probability.view())?;
        let components = self
            .options
            .n_components
            .unwrap_or_else(|| default_components(x.ncols()));
        let feature_columns = components.checked_add(1).ok_or_else(|| {
            DesignOptError::InvalidInput("random-feature component count overflows storage".into())
        })?;
        for entries in [
            x.ncols().checked_mul(components),
            x.nrows().checked_mul(feature_columns),
        ] {
            if entries
                .and_then(|n| n.checked_mul(std::mem::size_of::<f64>()))
                .is_none_or(|bytes| bytes > isize::MAX as usize)
            {
                return Err(DesignOptError::InvalidInput(
                    "random-feature array dimensions exceed addressable storage".into(),
                ));
            }
        }
        let regularization = self
            .options
            .regularization
            .unwrap_or(1.0 / x.nrows() as f64);
        let bounds = probability.mapv(|w| w / regularization);
        if !bounds.iter().all(|v| v.is_finite()) {
            return Err(DesignOptError::Numerical(
                "random-feature dual weight bounds exceed float64".into(),
            ));
        }
        let mut rng = ChaCha8Rng::seed_from_u64(self.options.seed);
        let frequencies = Array2::from_shape_fn((x.ncols(), components), |_| {
            normal(&mut rng) * 2.0_f64.sqrt() / self.options.kernel_scale
        });
        let phases = Array1::from_shape_fn(components, |_| {
            rng.random::<f64>() * 2.0 * std::f64::consts::PI
        });
        if !frequencies.iter().all(|v| v.is_finite()) {
            return Err(DesignOptError::Numerical(
                "random-feature frequencies overflow float64; increase kernel_scale".into(),
            ));
        }
        let features = feature_map(x.view(), &center, &scale, &frequencies, &phases)?;
        let mut coefficients = Array2::zeros((components + 1, y.ncols()));
        let mut offsets = Array1::zeros(y.ncols());
        let mut outputs = Vec::new();
        for output in 0..y.ncols() {
            let values: Vec<f64> = y.column(output).iter().copied().collect();
            let offset = quantile_hazen(&values, 0.5);
            let spread = interquartile_range(&values);
            let epsilon =
                self.options
                    .epsilon
                    .unwrap_or(if spread > 0.0 { spread / 13.49 } else { 0.1 });
            if !epsilon.is_finite() {
                return Err(DesignOptError::Numerical(
                    "random-feature response spread is not finite".into(),
                ));
            }
            let response = y.column(output).mapv(|v| v - offset);
            if !response.iter().all(|v| v.is_finite()) {
                return Err(DesignOptError::Numerical(
                    "random-feature centered response is not finite".into(),
                ));
            }
            // Each scalar backend starts from the configured seed, independently of other outputs.
            let (parameters, diagnostic) = fit_linear_dual(
                features.view(),
                response.view(),
                bounds.view(),
                epsilon,
                regularization,
                offset,
                &self.options,
            )?;
            coefficients.column_mut(output).assign(&parameters);
            offsets[output] = offset;
            outputs.push(diagnostic);
        }
        let diagnostics = RandomFeatureKernelDiagnostics {
            accepted_rows: data.samples.nrows(),
            discarded_rows: data.discarded_rows,
            positive_weight_rows: active.len(),
            n_components: components,
            center: center.clone(),
            scale: scale.clone(),
            outputs,
            elapsed_seconds: start.elapsed().as_secs_f64(),
        };
        self.fitted = Some(RandomFeatureFit {
            center,
            scale,
            frequencies,
            phases,
            coefficients,
            offsets,
        });
        self.data = Some(data);
        self.diagnostics = Some(diagnostics);
        Ok(())
    }
    /// Return true: `fit_weighted` applies supplied observation weights.
    fn supports_sample_weights(&self) -> bool {
        true
    }
}

impl SurrogateModel for RandomFeatureKernelSurrogate {
    fn training_data(&self) -> Option<&TrainingData> {
        self.data.as_ref()
    }
}

/// Validate positive finite scales/budgets and nonnegative finite epsilon before allocating the feature map.
fn validate_options(options: &RandomFeatureKernelOptions) -> Result<()> {
    if !options.kernel_scale.is_finite()
        || options.kernel_scale <= 0.0
        || options.n_components == Some(0)
        || options
            .regularization
            .is_some_and(|v| !v.is_finite() || v <= 0.0)
        || options.epsilon.is_some_and(|v| !v.is_finite() || v < 0.0)
        || options.maximum_iterations == 0
        || !options.tolerance.is_finite()
        || options.tolerance <= 0.0
    {
        return Err(DesignOptError::InvalidInput("random-feature scales, regularization, component/iteration counts and tolerance must be positive; epsilon must be nonnegative".into()));
    }
    Ok(())
}

/// Return the documented power-of-two feature count, capped at 32768 for large design widths.
fn default_components(dimensions: usize) -> usize {
    dimensions
        .saturating_mul(32)
        .checked_next_power_of_two()
        .unwrap_or(32768)
        .min(32768)
}

/// Compute the weighted unbiased standardization. Exactly constant columns keep their exact value and unit scale.
/// Weights sum to one. The variance denominator 1-sum(w^2) gives n-1 for equal weights.
fn weighted_standardization(
    samples: ArrayView2<'_, f64>,
    weights: ArrayView1<'_, f64>,
) -> Result<(Array1<f64>, Array1<f64>)> {
    let mut center = Array1::zeros(samples.ncols());
    let mut scale = Array1::ones(samples.ncols());
    let denominator = 1.0 - weights.iter().map(|w| w * w).sum::<f64>();
    for j in 0..samples.ncols() {
        if samples.column(j).iter().all(|&v| v == samples[[0, j]]) {
            center[j] = samples[[0, j]];
            continue;
        }
        center[j] = samples
            .column(j)
            .iter()
            .zip(weights.iter())
            .map(|(&x, &w)| w * x)
            .sum();
        let squared = samples
            .column(j)
            .iter()
            .zip(weights.iter())
            .map(|(&x, &w)| w * (x - center[j]).powi(2))
            .sum::<f64>();
        let deviation = if denominator > 0.0 {
            (squared / denominator).sqrt()
        } else {
            0.0
        };
        if !center[j].is_finite() || !deviation.is_finite() {
            return Err(DesignOptError::Numerical(
                "weighted random-feature standardization exceeds float64".into(),
            ));
        }
        if deviation > 0.0 {
            scale[j] = deviation;
        }
    }
    Ok((center, scale))
}

/// Reject a query whose standardized rows or feature rows cannot be addressed.
///
/// Inputs: the row count, the design width, and the component count `D`. Output: an input error when
/// `rows * width` or `rows * (D + 1)` doubles exceed the addressable byte range.
fn check_feature_storage(rows: usize, width: usize, components: usize) -> Result<()> {
    for entries in [rows.checked_mul(width), rows.checked_mul(components + 1)] {
        if entries
            .and_then(|n| n.checked_mul(std::mem::size_of::<f64>()))
            .is_none_or(|bytes| bytes > isize::MAX as usize)
        {
            return Err(DesignOptError::InvalidInput(
                "random-feature query dimensions exceed addressable storage".into(),
            ));
        }
    }
    Ok(())
}

/// Return the error of a design row whose standardized coordinates are not finite.
fn standardization_error() -> DesignOptError {
    DesignOptError::Numerical("random-feature design standardization is not finite".into())
}

/// Byte budget of the feature rows of one prediction block: 64 MiB.
/// Prediction maps the query rows in blocks of at most this many bytes, so its peak memory stays bounded.
const PREDICTION_BLOCK_BYTES: usize = 64 << 20;

/// Return the number of query rows of one prediction block, at least one.
fn prediction_block_rows(width: usize, components: usize) -> usize {
    let row_bytes = (width + components + 1).saturating_mul(std::mem::size_of::<f64>());
    (PREDICTION_BLOCK_BYTES / row_bytes.max(1)).max(1)
}

/// Predict `features(rows) * coefficients + offsets` for finite query rows, one block of rows at a time.
///
/// Inputs: the fit, the query rows, and the selected coefficient columns and offsets. Output: one mean row per query.
/// Each block maps at most [`PREDICTION_BLOCK_BYTES`] bytes of feature rows. The matrix product of one row does not
/// depend on the other rows of its block, so every mean is the same as with one block for all rows.
fn blocked_mean(
    fit: &RandomFeatureFit,
    samples: ArrayView2<'_, f64>,
    coefficients: &Array2<f64>,
    offsets: &Array1<f64>,
) -> Result<Array2<f64>> {
    check_feature_storage(samples.nrows(), samples.ncols(), fit.phases.len())?;
    // A full feature map checks the standardization of every row before the phase arithmetic of any row.
    // Check it here for all rows, so that a later block cannot report a phase error first.
    let standardized_finite = samples.rows().into_iter().all(|row| {
        row.iter()
            .zip(&fit.center)
            .zip(&fit.scale)
            .all(|((&value, &center), &scale)| ((value - center) / scale).is_finite())
    });
    if !standardized_finite {
        return Err(standardization_error());
    }
    let mut mean = Array2::zeros((samples.nrows(), coefficients.ncols()));
    let block = prediction_block_rows(samples.ncols(), fit.phases.len());
    let mut start = 0;
    while start < samples.nrows() {
        let end = (start + block).min(samples.nrows());
        let features = feature_map(
            samples.slice_axis(Axis(0), Slice::from(start..end)),
            &fit.center,
            &fit.scale,
            &fit.frequencies,
            &fit.phases,
        )?;
        let mut values = features.dot(coefficients);
        for mut row in values.rows_mut() {
            row += offsets;
        }
        mean.slice_axis_mut(Axis(0), Slice::from(start..end))
            .assign(&values);
        start = end;
    }
    Ok(mean)
}

/// Map finite raw coordinates to sqrt(2/D)*cos(W^T u+phase), followed by a constant intercept column.
///
/// Inputs: finite rows, the fitted center and positive scale, the `(width, D)` frequencies, and `D` phases.
/// Output: the `(rows, D + 1)` feature matrix, or an error for unaddressable storage or nonfinite arithmetic.
/// The product `u W` is written into the first `D` columns of the feature array, and the cosine map then replaces
/// each value in place. So only one array of the size of the features exists.
fn feature_map(
    samples: ArrayView2<'_, f64>,
    center: &Array1<f64>,
    scale: &Array1<f64>,
    frequencies: &Array2<f64>,
    phases: &Array1<f64>,
) -> Result<Array2<f64>> {
    check_feature_storage(samples.nrows(), samples.ncols(), phases.len())?;
    let standardized = Array2::from_shape_fn(samples.dim(), |(i, j)| {
        (samples[[i, j]] - center[j]) / scale[j]
    });
    if !standardized.iter().all(|v| v.is_finite()) {
        return Err(standardization_error());
    }
    let components = phases.len();
    let mut features = Array2::zeros((samples.nrows(), components + 1));
    general_mat_mul(
        1.0,
        &standardized,
        frequencies,
        0.0,
        &mut features.slice_axis_mut(Axis(1), Slice::from(..components)),
    );
    let amplitude = (2.0 / components as f64).sqrt();
    for mut row in features.rows_mut() {
        for (value, &phase) in row.iter_mut().zip(phases) {
            *value = amplitude * (*value + phase).cos();
        }
        row[components] = 1.0;
    }
    if !features.iter().all(|v| v.is_finite()) {
        return Err(DesignOptError::Numerical(
            "random-feature phase arithmetic exceeds float64".into(),
        ));
    }
    Ok(features)
}

/// Draw one standard normal using the Box-Muller transform of two independent uniforms.
fn normal(rng: &mut ChaCha8Rng) -> f64 {
    let first = rng.random::<f64>().max(f64::MIN_POSITIVE);
    (-2.0 * first.ln()).sqrt() * (2.0 * std::f64::consts::PI * rng.random::<f64>()).cos()
}

/// Return a Hazen empirical quantile of finite nonempty values. End positions clamp to the observed range.
pub(crate) fn quantile_hazen(values: &[f64], probability: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let position = (sorted.len() as f64 * probability - 0.5).clamp(0.0, (sorted.len() - 1) as f64);
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    let fraction = position - lower as f64;
    if lower == upper {
        sorted[lower]
    } else {
        (1.0 - fraction) * sorted[lower] + fraction * sorted[upper]
    }
}

/// Return the Hazen 75th percentile minus the 25th percentile for finite nonempty responses.
pub(crate) fn interquartile_range(values: &[f64]) -> f64 {
    quantile_hazen(values, 0.75) - quantile_hazen(values, 0.25)
}

/// Solve the bounded epsilon-insensitive dual by exact soft-thresholded coordinate minimization.
/// Shuffle coordinates once per sweep. Test projected subgradients after every complete sweep.
#[allow(
    clippy::too_many_arguments,
    reason = "Keep feature rows, dual bounds, response settings and solver controls visible."
)]
fn fit_linear_dual(
    features: ArrayView2<'_, f64>,
    response: ArrayView1<'_, f64>,
    bounds: ArrayView1<'_, f64>,
    epsilon: f64,
    regularization: f64,
    offset: f64,
    options: &RandomFeatureKernelOptions,
) -> Result<(Array1<f64>, RandomFeatureOutputDiagnostics)> {
    let mut parameters = Array1::<f64>::zeros(features.ncols());
    let mut dual = Array1::<f64>::zeros(features.nrows());
    let diagonal: Vec<f64> = features
        .rows()
        .into_iter()
        .map(|row| row.dot(&row))
        .collect();
    let mut order: Vec<usize> = (0..features.nrows()).collect();
    let mut rng = ChaCha8Rng::seed_from_u64(options.seed);
    let mut history = options.retain_history.then(Vec::new);
    let mut updates = 0;
    let mut iterations = 0;
    let mut residual = f64::INFINITY;
    let mut termination = RandomFeatureTermination::IterationLimit;
    for iteration in 0..options.maximum_iterations {
        order.shuffle(&mut rng);
        for &i in &order {
            let gradient = features.row(i).dot(&parameters) - response[i];
            let proposal = dual[i] - gradient / diagonal[i];
            let candidate = proposal.signum() * (proposal.abs() - epsilon / diagonal[i]).max(0.0);
            let next = candidate.clamp(-bounds[i], bounds[i]);
            let change = next - dual[i];
            if change != 0.0 {
                parameters.scaled_add(change, &features.row(i));
                dual[i] = next;
                updates += 1;
            }
        }
        iterations = iteration + 1;
        residual = 0.0;
        for i in 0..features.nrows() {
            let gradient = features.row(i).dot(&parameters) - response[i];
            let positive = gradient + epsilon;
            let negative = gradient - epsilon;
            // Feasible right and left directional derivatives must both be nonnegative.
            let violation = if dual[i] == 0.0 {
                (-positive).max(negative).max(0.0)
            } else if dual[i] > 0.0 {
                if dual[i] >= bounds[i] {
                    positive.max(0.0)
                } else {
                    positive.abs()
                }
            } else if dual[i] <= -bounds[i] {
                (-negative).max(0.0)
            } else {
                negative.abs()
            };
            if bounds[i] > 0.0 {
                residual = residual.max(violation);
            }
        }
        if !parameters.iter().all(|v| v.is_finite()) || !residual.is_finite() {
            return Err(DesignOptError::Numerical(
                "random-feature dual optimization is not finite".into(),
            ));
        }
        if let Some(history) = &mut history {
            history.push(primal_objective(
                features,
                response,
                bounds,
                parameters.view(),
                epsilon,
                regularization,
            )?);
        }
        if residual <= options.tolerance {
            termination = RandomFeatureTermination::OptimalityTolerance;
            break;
        }
    }
    let objective = primal_objective(
        features,
        response,
        bounds,
        parameters.view(),
        epsilon,
        regularization,
    )?;
    let diagnostic = RandomFeatureOutputDiagnostics {
        regularization,
        epsilon,
        offset,
        termination,
        converged: termination == RandomFeatureTermination::OptimalityTolerance,
        iterations,
        coordinate_updates: updates,
        maximum_optimality_residual: residual,
        objective,
        objective_history: history,
    };
    Ok((parameters, diagnostic))
}

/// Return lambda/2*||parameters||^2 plus the normalized epsilon-insensitive residual loss.
fn primal_objective(
    features: ArrayView2<'_, f64>,
    response: ArrayView1<'_, f64>,
    bounds: ArrayView1<'_, f64>,
    parameters: ArrayView1<'_, f64>,
    epsilon: f64,
    regularization: f64,
) -> Result<f64> {
    let loss = (0..features.nrows())
        .map(|i| {
            regularization
                * bounds[i]
                * ((response[i] - features.row(i).dot(&parameters)).abs() - epsilon).max(0.0)
        })
        .sum::<f64>();
    let objective = 0.5 * regularization * parameters.dot(&parameters) + loss;
    if !objective.is_finite() {
        return Err(DesignOptError::Numerical(
            "random-feature objective is not finite".into(),
        ));
    }
    Ok(objective)
}
