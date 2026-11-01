//! Epsilon-insensitive native support-vector regression using bounded pairwise dual updates.
//!
//! The dual coefficients sum to zero and lie in sample-specific penalty intervals.
//! Exact pair minimization includes both absolute-value kinks of the epsilon-insensitive loss.

use crate::gaussian_process::{location_scale, transform};
use crate::protocol::{unfitted, validate_query};
use crate::{
    Prediction, PredictionModel, RegressionKernel, SurrogateModel, TrainableModel, TrainingData,
    kernel_matrix,
};
use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

/// Native epsilon-insensitive support-vector regression settings.
#[derive(Debug, Clone)]
pub struct SupportVectorRegressionOptions {
    pub kernel: RegressionKernel,
    pub c: f64,
    pub epsilon: f64,
    /// Kernel coefficient. `None` follows scikit-learn's `gamma="scale"`: one over the number of coordinates
    /// times the population variance of all design entries after the optional standardization, or 1 when that variance is zero.
    pub gamma: Option<f64>,
    pub degree: u32,
    pub coefficient: f64,
    pub standardize: bool,
    pub maximum_iterations: usize,
    /// Maximum remaining pairwise dual objective improvement. This is an objective tolerance, not LIBSVM's KKT tolerance.
    pub objective_tolerance: f64,
    pub allow_nonconvergence: bool,
    pub retain_history: bool,
}

impl Default for SupportVectorRegressionOptions {
    fn default() -> Self {
        Self {
            kernel: RegressionKernel::RadialBasis,
            c: 1.0,
            epsilon: 0.1,
            gamma: None,
            degree: 3,
            coefficient: 0.0,
            standardize: true,
            maximum_iterations: 10_000,
            objective_tolerance: 1e-10,
            allow_nonconvergence: false,
            retain_history: false,
        }
    }
}

/// Evidence from one scalar support-vector regression dual solve.
#[derive(Debug, Clone, serde::Serialize)]
pub struct SupportVectorRegressionDiagnostics {
    pub converged: bool,
    pub iterations: usize,
    pub maximum_pair_improvement: f64,
    pub dual_objective: f64,
    pub equality_residual: f64,
    pub support_vectors: usize,
    pub improvement_history: Option<Vec<f64>>,
}

#[derive(Debug, Clone)]
struct SupportVectorFit {
    options: SupportVectorRegressionOptions,
    centers: Array2<f64>,
    mean: Array1<f64>,
    scale: Array1<f64>,
    gamma: f64,
    coefficients: Array2<f64>,
    intercept: Array1<f64>,
}

/// Native multi-output epsilon-insensitive support-vector regression.
/// Each output solves its own convex dual with the same kernel and coordinate standardization.
/// The epsilon band tolerates small residuals; the C penalty controls larger residual costs.
#[derive(Debug, Clone, Default)]
pub struct SupportVectorSurrogate {
    pub options: SupportVectorRegressionOptions,
    data: Option<TrainingData>,
    fitted: Option<SupportVectorFit>,
    pub diagnostics: Vec<SupportVectorRegressionDiagnostics>,
}

impl SupportVectorSurrogate {
    /// Construct an unfitted native epsilon-insensitive regressor with explicit kernel and solver controls.
    pub fn new(options: SupportVectorRegressionOptions) -> Self {
        Self {
            options,
            ..Self::default()
        }
    }
}

impl PredictionModel for SupportVectorSurrogate {
    /// Predict kernel-weighted means plus fitted intercepts. Uncertainty is unavailable.
    fn predict(&self, samples: ArrayView2<'_, f64>) -> Result<Prediction> {
        let fit = self.fitted.as_ref().ok_or_else(unfitted)?;
        validate_query(samples, fit.mean.len())?;
        let queries = transform(samples, &fit.mean, &fit.scale)?;
        let kernel = kernel_matrix(
            queries.view(),
            fit.centers.view(),
            fit.options.kernel,
            fit.gamma,
            fit.options.degree,
            fit.options.coefficient,
        )?;
        let mut means = kernel.dot(&fit.coefficients);
        for mut row in means.rows_mut() {
            row += &fit.intercept;
        }
        Prediction::new(means, None, None)
    }
}

impl TrainableModel for SupportVectorSurrogate {
    /// Fit unweighted independent support-vector regressors to finite response columns.
    fn fit(&mut self, samples: ArrayView2<'_, f64>, measures: ArrayView2<'_, f64>) -> Result<()> {
        self.fit_weighted(samples, measures, None)
    }

    /// Minimize epsilon-insensitive residual cost with sample-specific penalty `C * weight`.
    /// Weights retain their absolute scale. Zero-weight observations impose no dual penalty and no intercept constraint.
    fn fit_weighted(
        &mut self,
        samples: ArrayView2<'_, f64>,
        measures: ArrayView2<'_, f64>,
        weights: Option<ArrayView1<'_, f64>>,
    ) -> Result<()> {
        if !self.options.c.is_finite()
            || self.options.c <= 0.0
            || !self.options.epsilon.is_finite()
            || self.options.epsilon < 0.0
            || self
                .options
                .gamma
                .is_some_and(|v| !v.is_finite() || v <= 0.0)
            || !self.options.coefficient.is_finite()
            || self.options.degree > i32::MAX as u32
            || self.options.maximum_iterations == 0
            || !self.options.objective_tolerance.is_finite()
            || self.options.objective_tolerance <= 0.0
            || self.options.kernel == RegressionKernel::Sigmoid
            || (self.options.kernel == RegressionKernel::Polynomial
                && self.options.coefficient < 0.0)
        {
            return Err(DesignOptError::InvalidInput("invalid support-vector regression penalty, epsilon, convex kernel, or solver controls".into()));
        }
        let data = TrainingData::from_arrays(samples, measures, weights)?;
        let (mean, scale) = location_scale(data.samples.view(), self.options.standardize)?;
        let centers = transform(data.samples.view(), &mean, &scale)?;
        let gamma = self.options.gamma.unwrap_or_else(|| {
            // Without standardization the entries need not have zero mean, so the mean is subtracted.
            let entries = centers.len() as f64;
            let mean = centers.iter().sum::<f64>() / entries;
            let variance = centers.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / entries;
            if variance > 0.0 {
                1.0 / (centers.ncols() as f64 * variance)
            } else {
                1.0
            }
        });
        let kernel = kernel_matrix(
            centers.view(),
            centers.view(),
            self.options.kernel,
            gamma,
            self.options.degree,
            self.options.coefficient,
        )?;
        let upper = data.sample_weights.as_ref().map_or_else(
            || Array1::from_elem(centers.nrows(), self.options.c),
            |w| w * self.options.c,
        );
        if !upper.iter().all(|v| v.is_finite()) {
            return Err(DesignOptError::InvalidInput(
                "support-vector weighted penalties must be finite".into(),
            ));
        }
        let mut coefficients = Array2::zeros(data.measures.dim());
        let mut intercept = Array1::zeros(data.measures.ncols());
        let mut diagnostics = Vec::new();
        for output in 0..data.measures.ncols() {
            let (beta, bias, evidence) = solve_output(
                kernel.view(),
                data.measures.column(output),
                upper.view(),
                &self.options,
            )?;
            if !evidence.converged && !self.options.allow_nonconvergence {
                return Err(DesignOptError::Numerical(format!(
                    "support-vector regression reached its iteration limit with remaining pair improvement {}",
                    evidence.maximum_pair_improvement
                )));
            }
            coefficients.column_mut(output).assign(&beta);
            intercept[output] = bias;
            diagnostics.push(evidence);
        }
        self.fitted = Some(SupportVectorFit {
            options: self.options.clone(),
            centers,
            mean,
            scale,
            gamma,
            coefficients,
            intercept,
        });
        self.data = Some(data);
        self.diagnostics = diagnostics;
        Ok(())
    }
}

impl SurrogateModel for SupportVectorSurrogate {
    fn training_data(&self) -> Option<&TrainingData> {
        self.data.as_ref()
    }
}

/// Solve a scalar dual by globally selecting the largest exact feasible pair improvement at every iteration.
/// The pair objective is convex and piecewise quadratic. Its breakpoints occur where either coefficient changes sign.
fn solve_output(
    kernel: ArrayView2<'_, f64>,
    target: ArrayView1<'_, f64>,
    upper: ArrayView1<'_, f64>,
    options: &SupportVectorRegressionOptions,
) -> Result<(Array1<f64>, f64, SupportVectorRegressionDiagnostics)> {
    let mut beta = Array1::<f64>::zeros(target.len());
    let mut gradient = -&target;
    let mut converged = false;
    let mut iterations = 0;
    let mut maximum_improvement = f64::INFINITY;
    let mut history = options.retain_history.then(Vec::new);
    for _ in 0..=options.maximum_iterations {
        gradient = kernel.dot(&beta) - target;
        let mut best = None;
        maximum_improvement = 0.0;
        for i in 0..beta.len() {
            if upper[i] == 0.0 {
                continue;
            }
            for j in i + 1..beta.len() {
                if upper[j] == 0.0 {
                    continue;
                }
                let lower = (-upper[i] - beta[i]).max(beta[j] - upper[j]);
                let higher = (upper[i] - beta[i]).min(beta[j] + upper[j]);
                if lower >= higher {
                    continue;
                }
                let curvature = (kernel[[i, i]] + kernel[[j, j]] - 2.0 * kernel[[i, j]]).max(0.0);
                let directional = gradient[i] - gradient[j];
                if !curvature.is_finite() || !directional.is_finite() {
                    return Err(DesignOptError::Numerical(
                        "support-vector regression pair arithmetic is not finite".into(),
                    ));
                }
                let mut knots = vec![
                    lower,
                    higher,
                    (-beta[i]).clamp(lower, higher),
                    beta[j].clamp(lower, higher),
                ];
                knots.sort_by(f64::total_cmp);
                knots.dedup();
                let mut trials = knots.clone();
                if curvature > 0.0 {
                    for interval in knots.windows(2) {
                        let middle = interval[0] / 2.0 + interval[1] / 2.0;
                        let sign = (beta[i] + middle).signum() - (beta[j] - middle).signum();
                        trials.push(
                            (-(directional + options.epsilon * sign) / curvature)
                                .clamp(interval[0], interval[1]),
                        );
                    }
                }
                for step in trials {
                    let change = 0.5 * curvature * step * step
                        + directional * step
                        + options.epsilon
                            * ((beta[i] + step).abs() + (beta[j] - step).abs()
                                - beta[i].abs()
                                - beta[j].abs());
                    if -change > maximum_improvement {
                        maximum_improvement = -change;
                        best = Some((i, j, step));
                    }
                }
            }
        }
        if let Some(history) = &mut history {
            history.push(maximum_improvement);
        }
        if maximum_improvement <= options.objective_tolerance {
            converged = true;
            break;
        }
        if iterations == options.maximum_iterations {
            break;
        }
        let Some((i, j, step)) = best else {
            converged = true;
            break;
        };
        beta[i] += step;
        beta[j] -= step;
        iterations += 1;
    }
    // Interior nonzero coefficients have residual +epsilon or -epsilon. Their implied biases should agree.
    let free: Vec<usize> = (0..beta.len())
        .filter(|&i| beta[i].abs() > 1e-10 && beta[i].abs() < upper[i] - 1e-10)
        .collect();
    let bias = if !free.is_empty() {
        free.iter()
            .map(|&i| (-gradient[i] - options.epsilon * beta[i].signum()) / free.len() as f64)
            .sum()
    } else {
        let mut lower = f64::NEG_INFINITY;
        let mut higher = f64::INFINITY;
        for i in 0..beta.len() {
            if upper[i] == 0.0 {
                continue;
            }
            if beta[i] < upper[i] {
                lower = lower.max(
                    -gradient[i]
                        - if beta[i] >= 0.0 {
                            options.epsilon
                        } else {
                            -options.epsilon
                        },
                );
            }
            if beta[i] > -upper[i] {
                higher = higher.min(
                    -gradient[i]
                        - if beta[i] > 0.0 {
                            options.epsilon
                        } else {
                            -options.epsilon
                        },
                );
            }
        }
        if lower.is_finite() && higher.is_finite() {
            lower / 2.0 + higher / 2.0
        } else {
            0.0
        }
    };
    let objective = 0.5 * beta.dot(&(&gradient + &target))
        + options.epsilon * beta.iter().map(|v| v.abs()).sum::<f64>()
        - beta.dot(&target);
    if !objective.is_finite() || !bias.is_finite() || !maximum_improvement.is_finite() {
        return Err(DesignOptError::Numerical(
            "support-vector regression dual arithmetic is not finite".into(),
        ));
    }
    let equality_residual = beta.sum().abs();
    let support_vectors = beta.iter().filter(|&&v| v != 0.0).count();
    Ok((
        beta,
        bias,
        SupportVectorRegressionDiagnostics {
            converged,
            iterations,
            maximum_pair_improvement: maximum_improvement,
            dual_objective: objective,
            equality_residual,
            support_vectors,
            improvement_history: history,
        },
    ))
}
