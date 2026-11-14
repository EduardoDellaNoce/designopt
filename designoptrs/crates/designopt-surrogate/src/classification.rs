//! Inclusive response classification and native probabilistic linear classification.

use crate::gaussian_process::{location_scale, transform};
use crate::linalg::{dense, least_squares};
use crate::protocol::{unfitted, validate_query, validate_weights};
use crate::{LearningResponseChoice, ResponseLimits, TrainingData};
use designopt_core::{DesignOptError, Result};
use nalgebra::DMatrix;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

/// The response channel and inclusive limits that produced retained classifier labels.
/// NaN disables its bound. Scalar limit vectors broadcast to the other vector's width.
#[derive(Debug, Clone, serde::Serialize)]
pub struct ClassificationPredicate {
    pub response: LearningResponseChoice,
    pub limits: ResponseLimits,
}

impl ClassificationPredicate {
    /// Normalize nonempty scalar/per-output limits for one named response channel.
    /// Return an error for incompatible widths or reversed inclusive limits.
    pub fn new(
        response: LearningResponseChoice,
        lower: Array1<f64>,
        upper: Array1<f64>,
    ) -> Result<Self> {
        let width = lower.len().max(upper.len());
        if width == 0 || ![1, width].contains(&lower.len()) || ![1, width].contains(&upper.len()) {
            return Err(DesignOptError::InvalidInput(
                "predicate limits must broadcast to a common positive width".into(),
            ));
        }
        let limits = ResponseLimits::new(
            Array1::from_shape_fn(width, |column| {
                lower[if lower.len() == 1 { 0 } else { column }]
            }),
            Array1::from_shape_fn(width, |column| {
                upper[if upper.len() == 1 { 0 } else { column }]
            }),
        )?;
        Ok(Self { response, limits })
    }

    /// Return true only for the same response channel and equal normalized limits after scalar broadcasting.
    pub fn matches(&self, other: &Self) -> bool {
        let width = self.limits.lower.len().max(other.limits.lower.len());
        self.response == other.response
            && self.limits.validate(self.limits.lower.len()).is_ok()
            && other.limits.validate(other.limits.lower.len()).is_ok()
            && [1, width].contains(&self.limits.lower.len())
            && [1, width].contains(&other.limits.lower.len())
            && (0..width).all(|column| {
                let a = if self.limits.lower.len() == 1 {
                    0
                } else {
                    column
                };
                let b = if other.limits.lower.len() == 1 {
                    0
                } else {
                    column
                };
                self.limits.lower[a] == other.limits.lower[b]
                    && self.limits.upper[a] == other.limits.upper[b]
            })
    }
}

/// Label each response row true when every measure satisfies its inclusive limits.
/// Reject NaN measures. Positive infinity always rejects a row, including rows without finite bounds.
/// Negative infinity satisfies an upper-only requirement and violates a finite lower bound.
pub fn classify_designs(
    measures: ArrayView2<'_, f64>,
    limits: &ResponseLimits,
) -> Result<Array1<bool>> {
    limits.validate(limits.lower.len())?;
    if limits.lower.len() != measures.ncols() && limits.lower.len() != 1 {
        return Err(DesignOptError::InvalidInput(
            "classification limits must have one entry or one entry per response output".into(),
        ));
    }
    if measures.iter().any(|v| v.is_nan()) {
        return Err(DesignOptError::InvalidInput(
            "classification measures must not contain NaN".into(),
        ));
    }
    Ok(Array1::from_shape_fn(measures.nrows(), |i| {
        (0..measures.ncols()).all(|j| {
            let value = measures[[i, j]];
            let column = if limits.lower.len() == 1 { 0 } else { j };
            value != f64::INFINITY && value >= limits.lower[column] && value <= limits.upper[column]
        })
    }))
}

/// Boolean labels, positive-for-true decision scores, and optional true-class probabilities.
#[derive(Debug, Clone, serde::Serialize)]
pub struct ClassificationPrediction {
    pub labels: Array1<bool>,
    pub decision: Array1<f64>,
    pub probability_true: Option<Array1<f64>>,
}

/// A fitted classifier capability for finite sample-major designs.
pub trait ClassifierModel {
    /// Return one classification, finite decision score, and optional probability per finite query row.
    fn classify(&self, samples: ArrayView2<'_, f64>) -> Result<ClassificationPrediction>;
}

/// Controls for native binary logistic regression. This model is distinct from support-vector classification.
#[derive(Debug, Clone)]
pub struct LogisticOptions {
    pub ridge: f64,
    pub maximum_iterations: usize,
    pub gradient_tolerance: f64,
    pub standardize: bool,
    pub balance_classes: bool,
    pub retain_history: bool,
}

impl Default for LogisticOptions {
    fn default() -> Self {
        Self {
            ridge: 1.0,
            maximum_iterations: 100,
            gradient_tolerance: 1e-8,
            standardize: true,
            balance_classes: true,
            retain_history: false,
        }
    }
}

/// Evidence for logistic training. An iteration limit does not establish convergence.
#[derive(Debug, Clone, serde::Serialize)]
pub struct ClassificationFitDiagnostics {
    pub converged: bool,
    pub iterations: usize,
    pub gradient_norm: f64,
    pub objective_history: Option<Vec<f64>>,
    /// A one-label fit represents its observed class everywhere. It does not estimate an unseen boundary.
    pub constant_class: Option<bool>,
}

#[derive(Debug, Clone)]
struct LogisticFit {
    coefficients: Array1<f64>,
    x_mean: Array1<f64>,
    x_scale: Array1<f64>,
    constant: Option<bool>,
}

/// Native weighted logistic classifier trained by damped Newton steps on penalized cross-entropy.
/// One-label data produce an explicitly reported constant classifier. No SVM semantics are claimed.
#[derive(Debug, Clone, Default)]
pub struct LogisticClassifier {
    pub options: LogisticOptions,
    fitted: Option<LogisticFit>,
    pub diagnostics: Option<ClassificationFitDiagnostics>,
}

impl LogisticClassifier {
    /// Construct an unfitted logistic classifier with explicit training controls.
    pub fn new(options: LogisticOptions) -> Self {
        Self {
            options,
            ..Self::default()
        }
    }

    /// Fit finite designs with Boolean labels and optional nonnegative observation weights.
    /// Remove nonfinite design rows and apply the same mask to labels and weights.
    /// Commit only a finite fit. Nonconvergence remains visible through diagnostics.
    pub fn fit(
        &mut self,
        samples: ArrayView2<'_, f64>,
        labels: ArrayView1<'_, bool>,
        sample_weights: Option<ArrayView1<'_, f64>>,
    ) -> Result<()> {
        if labels.len() != samples.nrows()
            || !self.options.ridge.is_finite()
            || self.options.ridge < 0.0
            || self.options.maximum_iterations == 0
            || !self.options.gradient_tolerance.is_finite()
            || self.options.gradient_tolerance <= 0.0
        {
            return Err(DesignOptError::InvalidInput("logistic fitting requires aligned labels and valid ridge, tolerance, and iteration controls".into()));
        }
        let y_raw = Array2::from_shape_fn(
            (labels.len(), 1),
            |(i, _)| if labels[i] { 1.0 } else { 0.0 },
        );
        let data = TrainingData::from_arrays(samples, y_raw.view(), sample_weights)?;
        let mut weights = data
            .sample_weights
            .clone()
            .unwrap_or_else(|| Array1::ones(data.samples.nrows()));
        validate_weights(weights.view(), data.samples.nrows())?;
        let positive_mass: f64 = (0..weights.len())
            .filter(|&i| data.measures[[i, 0]] == 1.0)
            .map(|i| weights[i])
            .sum();
        let negative_mass: f64 = (0..weights.len())
            .filter(|&i| data.measures[[i, 0]] == 0.0)
            .map(|i| weights[i])
            .sum();
        let positive_count = (0..weights.len())
            .filter(|&i| weights[i] > 0.0 && data.measures[[i, 0]] == 1.0)
            .count();
        let negative_count = (0..weights.len())
            .filter(|&i| weights[i] > 0.0 && data.measures[[i, 0]] == 0.0)
            .count();
        let constant = if positive_count == 0 {
            Some(false)
        } else if negative_count == 0 {
            Some(true)
        } else {
            None
        };
        let (x_mean, x_scale) = location_scale(data.samples.view(), self.options.standardize)?;
        let scaled = transform(data.samples.view(), &x_mean, &x_scale)?;
        let features = crate::regression::linear_features(scaled.view(), true);
        if let Some(label) = constant {
            self.fitted = Some(LogisticFit {
                coefficients: Array1::zeros(features.ncols()),
                x_mean,
                x_scale,
                constant,
            });
            self.diagnostics = Some(ClassificationFitDiagnostics {
                converged: true,
                iterations: 0,
                gradient_norm: 0.0,
                objective_history: self.options.retain_history.then(Vec::new),
                constant_class: Some(label),
            });
            return Ok(());
        }
        if self.options.balance_classes {
            for i in 0..weights.len() {
                weights[i] = 0.5
                    * if data.measures[[i, 0]] == 1.0 {
                        weights[i] / positive_mass
                    } else {
                        weights[i] / negative_mass
                    };
            }
        } else {
            weights /= weights.sum();
        }
        let mut coefficients = Array1::zeros(features.ncols());
        let mut history = self.options.retain_history.then(Vec::new);
        let mut iterations = 0;
        for _ in 0..self.options.maximum_iterations {
            let (objective, gradient, hessian) = logistic_objective(
                features.view(),
                data.measures.column(0),
                weights.view(),
                coefficients.view(),
                self.options.ridge,
            );
            if !objective.is_finite() || !gradient.iter().all(|v| v.is_finite()) {
                return Err(DesignOptError::Numerical(
                    "logistic objective is not finite".into(),
                ));
            }
            let gradient_norm = gradient.iter().copied().fold(0.0_f64, f64::hypot);
            if let Some(history) = &mut history {
                history.push(objective);
            }
            if gradient_norm <= self.options.gradient_tolerance {
                break;
            }
            let g =
                DMatrix::from_column_slice(gradient.len(), 1, gradient.as_slice().unwrap_or(&[]));
            let direction = least_squares(&dense(hessian.view()), &g, None)?.0;
            let slope = gradient
                .iter()
                .enumerate()
                .map(|(j, &v)| v * direction[(j, 0)])
                .sum::<f64>();
            let mut step = 1.0;
            let mut accepted = false;
            for _ in 0..40 {
                let trial = Array1::from_shape_fn(coefficients.len(), |j| {
                    coefficients[j] - step * direction[(j, 0)]
                });
                // The Armijo test needs only the objective, not the gradient or the Hessian.
                let candidate = logistic_loss(
                    features.view(),
                    data.measures.column(0),
                    weights.view(),
                    trial.view(),
                    self.options.ridge,
                );
                if candidate.is_finite() && candidate <= objective - 1e-4 * step * slope {
                    coefficients = trial;
                    accepted = true;
                    break;
                }
                step *= 0.5;
            }
            iterations += 1;
            if !accepted {
                return Err(DesignOptError::Numerical(
                    "logistic Newton line search could not lower cross-entropy".into(),
                ));
            }
        }
        let (final_objective, final_gradient, _) = logistic_objective(
            features.view(),
            data.measures.column(0),
            weights.view(),
            coefficients.view(),
            self.options.ridge,
        );
        let gradient_norm = final_gradient.iter().copied().fold(0.0_f64, f64::hypot);
        if !gradient_norm.is_finite() || !final_objective.is_finite() {
            return Err(DesignOptError::Numerical(
                "final logistic objective or gradient is not finite".into(),
            ));
        }
        let converged = gradient_norm <= self.options.gradient_tolerance;
        if let Some(history) = &mut history {
            history.push(final_objective);
        }
        self.fitted = Some(LogisticFit {
            coefficients,
            x_mean,
            x_scale,
            constant,
        });
        self.diagnostics = Some(ClassificationFitDiagnostics {
            converged,
            iterations,
            gradient_norm,
            objective_history: history,
            constant_class: None,
        });
        Ok(())
    }
}

impl ClassifierModel for LogisticClassifier {
    /// Predict true when the fitted log-odds are nonnegative. Return model probabilities, not accuracy guarantees.
    fn classify(&self, samples: ArrayView2<'_, f64>) -> Result<ClassificationPrediction> {
        let fit = self.fitted.as_ref().ok_or_else(unfitted)?;
        validate_query(samples, fit.x_mean.len())?;
        if let Some(label) = fit.constant {
            return Ok(ClassificationPrediction {
                labels: Array1::from_elem(samples.nrows(), label),
                decision: Array1::from_elem(samples.nrows(), if label { 1.0 } else { -1.0 }),
                probability_true: Some(Array1::from_elem(
                    samples.nrows(),
                    if label { 1.0 } else { 0.0 },
                )),
            });
        }
        let scaled = transform(samples, &fit.x_mean, &fit.x_scale)?;
        let decision =
            crate::regression::linear_features(scaled.view(), true).dot(&fit.coefficients);
        if !decision.iter().all(|v| v.is_finite()) {
            return Err(DesignOptError::Numerical(
                "classification scores are not finite".into(),
            ));
        }
        Ok(ClassificationPrediction {
            labels: decision.mapv(|v| v >= 0.0),
            probability_true: Some(decision.mapv(sigmoid)),
            decision,
        })
    }
}

/// Return a stable sigmoid probability for a finite log-odds value.
fn sigmoid(value: f64) -> f64 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let e = value.exp();
        e / (1.0 + e)
    }
}

/// Return the penalized average cross-entropy of [`logistic_objective`] alone, for a line-search trial.
///
/// Inputs: finite standardized features with a leading constant column, labels of 0 or 1, normalized weights,
/// coefficients, and the ridge penalty (the intercept is not penalized). Output: the objective, which can be
/// nonfinite. It adds the same terms in the same order as [`logistic_objective`], so both give the same bits.
/// It costs `n p` operations instead of the `n p^2` of the Hessian.
fn logistic_loss(
    features: ArrayView2<'_, f64>,
    labels: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
    beta: ArrayView1<'_, f64>,
    ridge: f64,
) -> f64 {
    let mut objective = 0.0;
    for i in 0..features.nrows() {
        let z = features.row(i).dot(&beta);
        let softplus = z.max(0.0) + (-z.abs()).exp().ln_1p();
        objective += weights[i] * (softplus - labels[i] * z);
    }
    for j in 1..beta.len() {
        objective += 0.5 * ridge * beta[j] * beta[j];
    }
    objective
}

/// Return penalized average cross-entropy, gradient, and Hessian for finite standardized data.
fn logistic_objective(
    features: ArrayView2<'_, f64>,
    labels: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
    beta: ArrayView1<'_, f64>,
    ridge: f64,
) -> (f64, Array1<f64>, Array2<f64>) {
    let mut objective = 0.0;
    let mut gradient = Array1::zeros(beta.len());
    let mut hessian = Array2::zeros((beta.len(), beta.len()));
    for i in 0..features.nrows() {
        let z = features.row(i).dot(&beta);
        let p = sigmoid(z);
        let softplus = z.max(0.0) + (-z.abs()).exp().ln_1p();
        objective += weights[i] * (softplus - labels[i] * z);
        for j in 0..beta.len() {
            gradient[j] += weights[i] * (p - labels[i]) * features[[i, j]];
            for k in 0..beta.len() {
                hessian[[j, k]] += weights[i] * p * (1.0 - p) * features[[i, j]] * features[[i, k]];
            }
        }
    }
    for j in 1..beta.len() {
        objective += 0.5 * ridge * beta[j] * beta[j];
        gradient[j] += ridge * beta[j];
        hessian[[j, j]] += ridge;
    }
    (objective, gradient, hessian)
}
