//! Native two-class and one-class support-vector machines with explicit optimality evidence.
//!
//! Pairwise coordinate updates preserve the dual equality constraint exactly in real arithmetic.
//! The remaining feasible directional-gradient gap measures the Karush-Kuhn-Tucker (KKT) conditions.
//! These conditions characterize optimality of the convex dual problem for positive-semidefinite kernels.

use crate::gaussian_process::{location_scale, transform};
use crate::protocol::{unfitted, validate_query};
use crate::{
    ClassificationPrediction, ClassifierModel, RegressionKernel, TrainingData, kernel_matrix,
};
use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};

/// Native support-vector classification settings.
#[derive(Debug, Clone)]
pub struct SvmClassifierOptions {
    pub kernel: RegressionKernel,
    pub c: f64,
    /// `None` selects `1 / (input_width * flattened_training_variance)`, or one when variance is zero.
    pub gamma: Option<f64>,
    pub degree: u32,
    pub coefficient: f64,
    pub standardize: bool,
    pub balance_classes: bool,
    /// Fraction controlling one-class errors and support-vector bounds. Must lie in `(0, 1]`.
    pub nu: f64,
    pub tolerance: f64,
    pub maximum_iterations: usize,
    pub allow_nonconvergence: bool,
    pub retain_history: bool,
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
            nu: 0.05,
            tolerance: 1e-6,
            maximum_iterations: 100_000,
            allow_nonconvergence: false,
            retain_history: false,
        }
    }
}

/// Dual optimization evidence. A finite fitted boundary does not certify classification accuracy.
#[derive(Debug, Clone, serde::Serialize)]
pub struct SvmFitDiagnostics {
    pub converged: bool,
    pub iterations: usize,
    pub kkt_gap: f64,
    pub dual_objective: f64,
    pub equality_residual: f64,
    pub one_class_label: Option<bool>,
    pub gap_history: Option<Vec<f64>>,
    pub support_vectors: usize,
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

/// Native support-vector machine with balanced two-class penalties and one-class bootstrap fitting.
/// A one-class fit learns the occupied design region. Its score orientation always points toward the true label.
/// This implementation solves the stated dual problem; it does not reproduce LIBSVM update trajectories.
#[derive(Debug, Clone, Default)]
pub struct SvmClassifier {
    pub options: SvmClassifierOptions,
    fitted: Option<SvmFit>,
    pub diagnostics: Option<SvmFitDiagnostics>,
}

impl SvmClassifier {
    /// Construct an unfitted support-vector classifier with explicit kernel and solver controls.
    pub fn new(options: SvmClassifierOptions) -> Self {
        Self {
            options,
            ..Self::default()
        }
    }

    /// Return retained support vectors in original coordinates, or `None` before fitting.
    pub fn support_vectors(&self) -> Option<&Array2<f64>> {
        self.fitted.as_ref().map(|fit| &fit.original_support)
    }

    /// Fit Boolean class labels using finite design rows and optional nonnegative sample penalties.
    /// With one effective observed label, fit the one-class dual instead of inventing the missing class.
    /// Invalid settings propagate. An iteration-limited fit is committed only when explicitly allowed.
    pub fn fit(
        &mut self,
        samples: ArrayView2<'_, f64>,
        labels: ArrayView1<'_, bool>,
        weights: Option<ArrayView1<'_, f64>>,
    ) -> Result<()> {
        validate_options(&self.options)?;
        if labels.len() != samples.nrows() {
            return Err(DesignOptError::InvalidInput(
                "SVM labels must align with design rows".into(),
            ));
        }
        let responses =
            Array2::from_shape_fn(
                (labels.len(), 1),
                |(i, _)| if labels[i] { 1.0 } else { -1.0 },
            );
        let data = TrainingData::from_arrays(samples, responses.view(), weights)?;
        let weights = data
            .sample_weights
            .clone()
            .unwrap_or_else(|| Array1::ones(data.samples.nrows()));
        let active: Vec<usize> = (0..weights.len()).filter(|&i| weights[i] > 0.0).collect();
        let x = data.samples.select(Axis(0), &active);
        let y = data.measures.column(0).select(Axis(0), &active);
        let weights = weights.select(Axis(0), &active);
        let positive_count = y.iter().filter(|&&v| v > 0.0).count();
        let one_class_label = if positive_count == 0 {
            Some(false)
        } else if positive_count == y.len() {
            Some(true)
        } else {
            None
        };
        let (mean, scale) = location_scale(x.view(), self.options.standardize)?;
        let centers = transform(x.view(), &mean, &scale)?;
        let gamma = self.options.gamma.unwrap_or_else(|| {
            let average = centers
                .iter()
                .map(|v| v / centers.len() as f64)
                .sum::<f64>();
            let variance = centers
                .iter()
                .map(|v| (v - average).powi(2) / centers.len() as f64)
                .sum::<f64>();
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
        let (alpha, offset, mut diagnostics) = if one_class_label.is_some() {
            solve_one_class(kernel.view(), weights.view(), &self.options)?
        } else {
            let mut upper = weights.mapv(|v| self.options.c * v);
            if self.options.balance_classes {
                for i in 0..upper.len() {
                    upper[i] *= if y[i] > 0.0 {
                        y.len() as f64 / (2 * positive_count) as f64
                    } else {
                        y.len() as f64 / (2 * (y.len() - positive_count)) as f64
                    };
                }
            }
            if !upper.iter().all(|v| v.is_finite() && *v > 0.0) {
                return Err(DesignOptError::InvalidInput(
                    "SVM weighted penalties must be positive and finite".into(),
                ));
            }
            solve_two_class(kernel.view(), y.view(), upper.view(), &self.options)?
        };
        if !diagnostics.converged && !self.options.allow_nonconvergence {
            return Err(DesignOptError::Numerical(format!(
                "SVM dual reached its iteration limit with KKT gap {}",
                diagnostics.kkt_gap
            )));
        }
        let support: Vec<usize> = (0..alpha.len()).filter(|&i| alpha[i] > 0.0).collect();
        let coefficients = Array1::from_iter(support.iter().map(|&i| {
            if one_class_label.is_some() {
                alpha[i]
            } else {
                alpha[i] * y[i]
            }
        }));
        diagnostics.one_class_label = one_class_label;
        diagnostics.support_vectors = support.len();
        self.fitted = Some(SvmFit {
            options: self.options.clone(),
            centers: centers.select(Axis(0), &support),
            original_support: x.select(Axis(0), &support),
            coefficients,
            offset,
            gamma,
            mean,
            scale,
            one_class_label,
        });
        self.diagnostics = Some(diagnostics);
        Ok(())
    }
}

impl ClassifierModel for SvmClassifier {
    /// Evaluate a finite positive-for-true decision score. SVM margins do not imply calibrated probabilities.
    fn classify(&self, samples: ArrayView2<'_, f64>) -> Result<ClassificationPrediction> {
        let fit = self.fitted.as_ref().ok_or_else(unfitted)?;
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
        if fit.one_class_label == Some(false) {
            decision.mapv_inplace(|v| -v);
        }
        if !decision.iter().all(|v| v.is_finite()) {
            return Err(DesignOptError::Numerical(
                "SVM decision scores are not finite".into(),
            ));
        }
        Ok(ClassificationPrediction {
            labels: decision.mapv(|v| v >= 0.0),
            decision,
            probability_true: None,
        })
    }
}

/// Fit a native support-vector classifier and return its boundary and numerical diagnostics.
pub fn train_svm_classifier(
    samples: ArrayView2<'_, f64>,
    labels: ArrayView1<'_, bool>,
    options: SvmClassifierOptions,
) -> Result<SvmClassifier> {
    let mut classifier = SvmClassifier::new(options);
    classifier.fit(samples, labels, None)?;
    Ok(classifier)
}

/// Validate convex-kernel and bounded dual solver controls before calculating a kernel matrix.
fn validate_options(options: &SvmClassifierOptions) -> Result<()> {
    if !options.c.is_finite()
        || options.c <= 0.0
        || options.gamma.is_some_and(|v| !v.is_finite() || v <= 0.0)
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
            "invalid SVM penalty, kernel controls, nu, tolerance, or iteration budget".into(),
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
        },
    ))
}
