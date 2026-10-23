//! Acquisition scores and bounded search for selecting expensive evaluations.

use crate::Prediction;
use designopt_core::{DesignBox, DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView2};

/// Inclusive response limits. NaN and infinite bounds disable their respective finite boundary.
#[derive(Debug, Clone, serde::Serialize)]
pub struct ResponseLimits {
    pub lower: Array1<f64>,
    pub upper: Array1<f64>,
}

impl ResponseLimits {
    /// Construct equal nonempty limit vectors. NaN lower/upper entries become negative/positive infinity.
    /// Reject reversed intervals. Finite boundaries are used by acquisition scores.
    pub fn new(mut lower: Array1<f64>, mut upper: Array1<f64>) -> Result<Self> {
        if lower.is_empty() || lower.len() != upper.len() {
            return Err(DesignOptError::InvalidInput(
                "response limits require equally sized nonempty vectors".into(),
            ));
        }
        for (lo, hi) in lower.iter_mut().zip(upper.iter_mut()) {
            if lo.is_nan() {
                *lo = f64::NEG_INFINITY;
            }
            if hi.is_nan() {
                *hi = f64::INFINITY;
            }
            if *lo > *hi {
                return Err(DesignOptError::InvalidInput(
                    "lower response limit must not exceed upper response limit".into(),
                ));
            }
        }
        Ok(Self { lower, upper })
    }

    /// Broadcast one inclusive interval across a positive output count.
    pub fn broadcast(lower: f64, upper: f64, outputs: usize) -> Result<Self> {
        Self::new(
            Array1::from_elem(outputs, lower),
            Array1::from_elem(outputs, upper),
        )
    }

    /// Validate the stored limit vectors against an output width, including any caller mutations.
    pub fn validate(&self, outputs: usize) -> Result<()> {
        if outputs == 0
            || self.lower.len() != outputs
            || self.upper.len() != outputs
            || self
                .lower
                .iter()
                .zip(self.upper.iter())
                .any(|(&l, &u)| l.is_nan() || u.is_nan() || l > u)
        {
            return Err(DesignOptError::InvalidInput("response limits must match the positive output width and contain ordered intervals".into()));
        }
        Ok(())
    }
}

/// Score each design by its largest `exploration_factor * deviation - nearest_finite_boundary_distance`.
/// An unbounded output contributes only its scaled deviation. This is a response-unit margin, not a probability.
/// Positive infinity as exploration factor selects only the largest standard deviation.
/// Predictive uncertainty is required even when the exploration factor is zero.
pub fn gaussian_misclassification_acquisition(
    prediction: &Prediction,
    limits: &ResponseLimits,
    exploration_factor: f64,
) -> Result<Array1<f64>> {
    let sigma = acquisition_uncertainty(prediction)?;
    limits.validate(prediction.mean.ncols())?;
    if exploration_factor.is_nan() || exploration_factor < 0.0 {
        return Err(DesignOptError::InvalidInput(
            "exploration factor must be nonnegative and not NaN".into(),
        ));
    }
    let scores = Array1::from_shape_fn(prediction.mean.nrows(), |i| {
        (0..prediction.mean.ncols())
            .map(|j| {
                if exploration_factor == f64::INFINITY {
                    return sigma[[i, j]];
                }
                let mean = prediction.mean[[i, j]];
                let mut distance = f64::INFINITY;
                if limits.lower[j].is_finite() {
                    distance = distance.min((mean - limits.lower[j]).abs());
                }
                if limits.upper[j].is_finite() {
                    distance = distance.min((mean - limits.upper[j]).abs());
                }
                exploration_factor * sigma[[i, j]]
                    - if distance == f64::INFINITY
                        && !limits.lower[j].is_finite()
                        && !limits.upper[j].is_finite()
                    {
                        0.0
                    } else {
                        distance
                    }
            })
            .fold(f64::NEG_INFINITY, f64::max)
    });
    finite_scores(scores)
}

/// Return the probability that independent Gaussian outputs disagree with classification of their means.
/// Inside means use the probability that any output leaves its interval. Outside means use joint inside probability.
/// Zero-deviation outputs are deterministic and have no misclassification risk, including on inclusive boundaries.
/// Direct complementary Gaussian tails preserve small representable probabilities far from boundaries.
pub fn gaussian_misclassification_probability(
    prediction: &Prediction,
    limits: &ResponseLimits,
) -> Result<Array1<f64>> {
    let sigma = acquisition_uncertainty(prediction)?;
    limits.validate(prediction.mean.ncols())?;
    let mut result = Array1::zeros(prediction.mean.nrows());
    for i in 0..prediction.mean.nrows() {
        let mean_inside = (0..prediction.mean.ncols()).all(|j| {
            prediction.mean[[i, j]] >= limits.lower[j] && prediction.mean[[i, j]] <= limits.upper[j]
        });
        let mut log_inside = 0.0;
        for j in 0..prediction.mean.ncols() {
            let mean = prediction.mean[[i, j]];
            let deviation = sigma[[i, j]];
            if deviation == 0.0 {
                if mean < limits.lower[j] || mean > limits.upper[j] {
                    log_inside = f64::NEG_INFINITY;
                    break;
                }
                continue;
            }
            let lo = (limits.lower[j] - mean) / deviation;
            let hi = (limits.upper[j] - mean) / deviation;
            let outside = normal_cdf(lo) + normal_survival(hi);
            let inside = if lo > 0.0 {
                normal_survival(lo) - normal_survival(hi)
            } else if hi < 0.0 {
                normal_cdf(hi) - normal_cdf(lo)
            } else {
                1.0 - outside
            };
            log_inside += if mean_inside {
                (-outside.clamp(0.0, 1.0)).ln_1p()
            } else {
                inside.clamp(0.0, 1.0).ln()
            };
        }
        result[i] = if mean_inside {
            -log_inside.exp_m1()
        } else {
            log_inside.exp()
        };
    }
    finite_scores(result)
}

/// Direction of a scalar response optimization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptimizationDirection {
    Minimize,
    Maximize,
}

/// Expected positive improvement over a finite best observation for one selected output.
/// `exploration` is a nonnegative required improvement. Uncertainty must be available.
pub fn expected_improvement(
    prediction: &Prediction,
    output: usize,
    best: f64,
    exploration: f64,
    direction: OptimizationDirection,
) -> Result<Array1<f64>> {
    let sigma = acquisition_uncertainty(prediction)?;
    validate_scalar_acquisition(prediction, output, best, exploration)?;
    let sign = if direction == OptimizationDirection::Minimize {
        -1.0
    } else {
        1.0
    };
    let scores = Array1::from_shape_fn(prediction.mean.nrows(), |i| {
        let improvement = sign * (prediction.mean[[i, output]] - best) - exploration;
        let s = sigma[[i, output]];
        if s == 0.0 {
            improvement.max(0.0)
        } else {
            let z = improvement / s;
            if z.is_infinite() {
                improvement.max(0.0)
            } else {
                (improvement * normal_cdf(z) + s * normal_density(z)).max(0.0)
            }
        }
    });
    finite_scores(scores)
}

/// Probability of a strict improvement over a finite best observation for one output.
/// Deterministic zero-deviation responses return either zero or one.
pub fn probability_of_improvement(
    prediction: &Prediction,
    output: usize,
    best: f64,
    exploration: f64,
    direction: OptimizationDirection,
) -> Result<Array1<f64>> {
    let sigma = acquisition_uncertainty(prediction)?;
    validate_scalar_acquisition(prediction, output, best, exploration)?;
    let sign = if direction == OptimizationDirection::Minimize {
        -1.0
    } else {
        1.0
    };
    finite_scores(Array1::from_shape_fn(prediction.mean.nrows(), |i| {
        let gain = sign * (prediction.mean[[i, output]] - best) - exploration;
        if sigma[[i, output]] == 0.0 {
            if gain > 0.0 { 1.0 } else { 0.0 }
        } else {
            normal_cdf(gain / sigma[[i, output]])
        }
    }))
}

/// Return a maximized confidence-bound acquisition: signed mean plus a nonnegative deviation multiplier.
/// For minimization this equals negative lower confidence bound; for maximization it is upper confidence bound.
pub fn confidence_bound(
    prediction: &Prediction,
    output: usize,
    factor: f64,
    direction: OptimizationDirection,
) -> Result<Array1<f64>> {
    let sigma = acquisition_uncertainty(prediction)?;
    validate_scalar_acquisition(prediction, output, 0.0, factor)?;
    let sign = if direction == OptimizationDirection::Minimize {
        -1.0
    } else {
        1.0
    };
    finite_scores(Array1::from_shape_fn(prediction.mean.nrows(), |i| {
        sign * prediction.mean[[i, output]] + factor * sigma[[i, output]]
    }))
}

/// Return the largest marginal predictive standard deviation for each query.
pub fn maximum_uncertainty(prediction: &Prediction) -> Result<Array1<f64>> {
    let sigma = acquisition_uncertainty(prediction)?;
    if sigma.ncols() == 0 {
        return Err(DesignOptError::InvalidInput(
            "uncertainty acquisition requires at least one output".into(),
        ));
    }
    finite_scores(Array1::from_shape_fn(sigma.nrows(), |i| {
        sigma.row(i).iter().copied().fold(0.0_f64, f64::max)
    }))
}

/// Bounded coordinate search controls in normalized box coordinates.
#[derive(Debug, Clone, serde::Serialize)]
pub struct AcquisitionOptimizerOptions {
    pub maximum_iterations: usize,
    pub initial_step: f64,
    pub step_tolerance: f64,
    pub retain_history: bool,
}

impl Default for AcquisitionOptimizerOptions {
    fn default() -> Self {
        Self {
            maximum_iterations: 100,
            initial_step: 0.25,
            step_tolerance: 1e-6,
            retain_history: false,
        }
    }
}

/// Numerical termination of one acquisition search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum AcquisitionTermination {
    StepTolerance,
    IterationLimit,
    FixedDomain,
}

/// Bounded candidate coordinates and convergence evidence for every local search start.
#[derive(Debug, Clone, serde::Serialize)]
pub struct AcquisitionOptimizationResult {
    pub designs: Array2<f64>,
    pub acquisition: Array1<f64>,
    pub converged: bool,
    pub terminations: Vec<AcquisitionTermination>,
    pub predictor_rows: usize,
    pub optimizer_iterations: usize,
    pub objective_history: Option<Vec<Vec<f64>>>,
}

/// Maximize a finite batch acquisition by bounded coordinate pattern search from each supplied start.
/// `acquisition` returns one finite score per query row. Starts must be nonempty, finite, and inside the box.
/// A step tolerance establishes local search completion, not global optimality. Iteration limits retain usable candidates.
pub fn optimize_acquisition<F>(
    mut acquisition: F,
    bounds: &DesignBox,
    starts: ArrayView2<'_, f64>,
    options: &AcquisitionOptimizerOptions,
) -> Result<AcquisitionOptimizationResult>
where
    F: FnMut(ArrayView2<'_, f64>) -> Result<Array1<f64>>,
{
    if starts.nrows() == 0
        || starts.ncols() != bounds.dimension()
        || !starts.iter().all(|v| v.is_finite())
        || !bounds.contains(starts)?.iter().all(|&v| v)
    {
        return Err(DesignOptError::InvalidInput(
            "acquisition starts must be finite nonempty rows inside the design box".into(),
        ));
    }
    if !options.initial_step.is_finite()
        || options.initial_step <= 0.0
        || options.initial_step > 1.0
        || !options.step_tolerance.is_finite()
        || options.step_tolerance <= 0.0
    {
        return Err(DesignOptError::InvalidInput(
            "acquisition search requires initial step in (0,1] and positive finite tolerance"
                .into(),
        ));
    }
    let lengths = bounds.lengths();
    if !lengths.iter().all(|v| v.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "acquisition search requires representable finite box lengths".into(),
        ));
    }
    let free: Vec<usize> = (0..bounds.dimension())
        .filter(|&j| lengths[j] > 0.0)
        .collect();
    let mut designs = starts.to_owned();
    let mut scores = checked_acquisition(&mut acquisition, designs.view())?;
    let mut predictor_rows = starts.nrows();
    let mut iterations = 0;
    let mut terminations = Vec::new();
    let mut history = options.retain_history.then(Vec::new);
    for i in 0..starts.nrows() {
        let mut step = options.initial_step;
        let mut local_history = vec![scores[i]];
        let mut termination = if free.is_empty() {
            AcquisitionTermination::FixedDomain
        } else {
            AcquisitionTermination::IterationLimit
        };
        if !free.is_empty() {
            for _ in 0..options.maximum_iterations {
                iterations += 1;
                let mut candidates =
                    Array2::from_shape_fn((free.len() * 2, bounds.dimension()), |(_, j)| {
                        designs[[i, j]]
                    });
                for (axis, &j) in free.iter().enumerate() {
                    for (side, sign) in [-1.0, 1.0].iter().enumerate() {
                        let unit = ((designs[[i, j]] - bounds.lower()[j]) / lengths[j]
                            + sign * step)
                            .clamp(0.0, 1.0);
                        candidates[[2 * axis + side, j]] = if unit == 0.0 {
                            bounds.lower()[j]
                        } else if unit == 1.0 {
                            bounds.upper()[j]
                        } else {
                            bounds.lower()[j] * (1.0 - unit) + bounds.upper()[j] * unit
                        };
                    }
                }
                let proposed = checked_acquisition(&mut acquisition, candidates.view())?;
                predictor_rows += candidates.nrows();
                let best = (0..proposed.len())
                    .max_by(|&a, &b| proposed[a].total_cmp(&proposed[b]))
                    .unwrap_or(0);
                if proposed[best] > scores[i] {
                    designs.row_mut(i).assign(&candidates.row(best));
                    scores[i] = proposed[best];
                } else {
                    step *= 0.5;
                }
                local_history.push(scores[i]);
                if step <= options.step_tolerance {
                    termination = AcquisitionTermination::StepTolerance;
                    break;
                }
            }
        }
        terminations.push(termination);
        if let Some(history) = &mut history {
            history.push(local_history);
        }
    }
    Ok(AcquisitionOptimizationResult {
        designs,
        acquisition: scores,
        converged: terminations
            .iter()
            .all(|&t| t != AcquisitionTermination::IterationLimit),
        terminations,
        predictor_rows,
        optimizer_iterations: iterations,
        objective_history: history,
    })
}

/// Selected query rows, their acquisition scores, and optional candidate/search evidence.
#[derive(Debug, Clone, serde::Serialize)]
pub struct CandidateSelection {
    pub designs: Array2<f64>,
    pub acquisition: Option<Array1<f64>>,
    pub candidates: Option<Array2<f64>>,
    pub candidate_acquisition: Option<Array1<f64>>,
    pub optimizer_result: Option<AcquisitionOptimizationResult>,
    pub used_region_fallback: Option<bool>,
}

/// Validate public prediction fields and require available uncertainty for acquisition arithmetic.
fn acquisition_uncertainty(prediction: &Prediction) -> Result<&Array2<f64>> {
    Prediction::new(
        prediction.mean.clone(),
        prediction.standard_deviation.clone(),
        prediction.uncertainty_kind,
    )?;
    prediction.standard_deviation.as_ref().ok_or_else(|| {
        DesignOptError::InvalidInput(
            "this acquisition requires available predictive uncertainty".into(),
        )
    })
}

/// Validate scalar acquisition output and finite nonnegative exploration controls.
fn validate_scalar_acquisition(
    prediction: &Prediction,
    output: usize,
    best: f64,
    exploration: f64,
) -> Result<()> {
    if output >= prediction.mean.ncols()
        || !best.is_finite()
        || !exploration.is_finite()
        || exploration < 0.0
    {
        return Err(DesignOptError::InvalidInput("acquisition requires a valid output index, finite incumbent, and finite nonnegative exploration".into()));
    }
    Ok(())
}

/// Reject nonfinite scores instead of allowing NaN to change candidate ranking.
pub(crate) fn finite_scores(scores: Array1<f64>) -> Result<Array1<f64>> {
    if !scores.iter().all(|v| v.is_finite()) {
        return Err(DesignOptError::Numerical(
            "acquisition scores must be finite".into(),
        ));
    }
    Ok(scores)
}

/// Evaluate a batch acquisition and validate one finite score per row.
pub(crate) fn checked_acquisition<F>(
    acquisition: &mut F,
    samples: ArrayView2<'_, f64>,
) -> Result<Array1<f64>>
where
    F: FnMut(ArrayView2<'_, f64>) -> Result<Array1<f64>>,
{
    let scores = finite_scores(acquisition(samples)?)?;
    if scores.len() != samples.nrows() {
        return Err(DesignOptError::InvalidInput(
            "acquisition must return one score per candidate row".into(),
        ));
    }
    Ok(scores)
}

/// Standard normal cumulative probability using a directly evaluated complementary error function.
pub fn normal_cdf(z: f64) -> f64 {
    0.5 * libm::erfc(-z / std::f64::consts::SQRT_2)
}

/// Standard normal upper-tail probability, avoiding subtraction from one.
pub fn normal_survival(z: f64) -> f64 {
    0.5 * libm::erfc(z / std::f64::consts::SQRT_2)
}

/// Standard normal probability density for a real standardized response.
fn normal_density(z: f64) -> f64 {
    (-0.5 * z * z).exp() / (2.0 * std::f64::consts::PI).sqrt()
}
