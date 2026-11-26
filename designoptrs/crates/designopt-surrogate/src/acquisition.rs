//! Acquisition scores and bounded search for selecting expensive evaluations.

use crate::Prediction;
use crate::SamplingOptimizationTrial;
use designopt_core::{DesignBox, DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};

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
pub fn gaussian_straddle_acquisition(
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
    /// Refine only the `k` starts with the largest start scores. Default: None, refine every start.
    ///
    /// The multistart searches (`optimize_acquisition` and `native_bayesian_batch_optimizer`) score all starts
    /// in one acquisition call, rank them (largest score first; on a tie the first start wins), and run the
    /// pattern search only from the `k` best. Every other start keeps its coordinates and its start score, with
    /// the termination `NotRefined`, so the result rows stay aligned with the start rows. `k` must be positive;
    /// `k` at or above the start count refines every start. The one-start native optimizer
    /// (`native_internal_acquisition_optimizer`) always refines its start.
    /// Optimal sampling ranks its trials by feasibility as well as gain, so it rejects this option.
    ///
    /// Tradeoff: a search from a start with a low score can still reach the largest acquisition maximum, so
    /// the option can miss it. It costs about `k / starts` of the predictor rows of the default.
    /// The search draws no random numbers, so the random stream does not change.
    pub refined_starts: Option<usize>,
}

impl Default for AcquisitionOptimizerOptions {
    fn default() -> Self {
        Self {
            maximum_iterations: 100,
            initial_step: 0.25,
            step_tolerance: 1e-6,
            retain_history: false,
            refined_starts: None,
        }
    }
}

impl AcquisitionOptimizerOptions {
    /// Reject `refined_starts = Some(0)` before any acquisition call. Other values are valid.
    pub(crate) fn validate_refined_starts(&self) -> Result<()> {
        if self.refined_starts == Some(0) {
            return Err(DesignOptError::InvalidInput(
                "refined_starts must be positive".into(),
            ));
        }
        Ok(())
    }

    /// Return one flag per start score: true for a start that the search refines.
    /// Input: the finite scores of all starts, after `validate_refined_starts`. With `refined_starts = Some(k)`,
    /// the `k` largest scores are refined; a stable sort keeps the first start of a tie.
    /// Without the option every start is refined.
    pub(crate) fn refined_start_mask(&self, scores: ArrayView1<'_, f64>) -> Vec<bool> {
        let Some(count) = self.refined_starts else {
            return vec![true; scores.len()];
        };
        let mut order: Vec<usize> = (0..scores.len()).collect();
        // A stable sort by decreasing score keeps the first index of equal scores in front.
        // Numeric comparison makes -0.0 and +0.0 equal, so a signed zero cannot break the tie rule.
        // The scores are finite, so `partial_cmp` always gives an order.
        order.sort_by(|&a, &b| {
            scores[b]
                .partial_cmp(&scores[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut refined = vec![false; scores.len()];
        for &start in order.iter().take(count) {
            refined[start] = true;
        }
        refined
    }
}

/// Numerical termination of one acquisition search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum AcquisitionTermination {
    StepTolerance,
    IterationLimit,
    FixedDomain,
    /// The start was not among the `refined_starts` best start scores, so no search ran from it.
    NotRefined,
}

/// Bounded candidate coordinates and convergence evidence for every local search start.
/// With `refined_starts`, an unrefined row holds its start and start score. `converged` then describes
/// the refined starts only: it is true when no refined search stopped at the iteration limit.
#[derive(Debug, Clone, serde::Serialize)]
pub struct AcquisitionOptimizationResult {
    pub designs: Array2<f64>,
    pub acquisition: Array1<f64>,
    pub converged: bool,
    pub terminations: Vec<AcquisitionTermination>,
    pub predictor_rows: usize,
    pub optimizer_iterations: usize,
    pub objective_history: Option<Vec<Vec<f64>>>,
    /// The per-start evidence: one record per start (design row), in start order. Each record holds the final
    /// row of its start (`design`), the negative final score (`objective`), `converged` (`Some(termination !=
    /// iteration limit)` for a refined start, None for an unrefined one), the termination token (`termination`),
    /// the acquisition rows of this start (`reported_query_rows`), its search iterations (`iterations`), no
    /// status code, and no history (the per-start score histories stay in `objective_history`). The combined
    /// fields keep their meaning: the record rows sum to `predictor_rows` and the record iterations sum to
    /// `optimizer_iterations`. A merged record of the Bayesian uncertainty strategy holds the records of every
    /// output in output-major order, the order of its `designs`. DesignOptPy `AcquisitionOptimizationResult.trials`
    /// holds the same evidence; the configurable workflow route keeps it in `BayesianOptimizationBatch::trials`.
    ///
    /// The termination tokens are the snake-case tokens of every producer of `SamplingOptimizationTrial`
    /// (`"step_tolerance"`, `"iteration_limit"`, `"fixed_domain"`, `"not_refined"`), so one record type keeps one
    /// vocabulary. `terminations` serializes the same terminations in kebab case (`"step-tolerance"`), so the
    /// serialized record holds both spellings of one termination.
    ///
    /// Row rule: the first scoring call scores every start once, so the record of a refined start reports
    /// `1 + the poll rows of this start`, and the record of an unrefined start reports `Some(1)`. The workflow
    /// route (`native_bayesian_batch_optimizer`) counts that start-scoring row only in its batch total and reports
    /// `Some(0)` for an unrefined start, so the two routes give one unrefined start different row counts.
    pub trials: Vec<SamplingOptimizationTrial>,
}

/// Return the snake-case termination token of the per-start records (`SamplingOptimizationTrial::termination`).
fn termination_token(termination: AcquisitionTermination) -> &'static str {
    match termination {
        AcquisitionTermination::StepTolerance => "step_tolerance",
        AcquisitionTermination::IterationLimit => "iteration_limit",
        AcquisitionTermination::FixedDomain => "fixed_domain",
        AcquisitionTermination::NotRefined => "not_refined",
    }
}

/// Maximize a finite batch acquisition by bounded coordinate pattern search from each supplied start.
/// `acquisition` returns one finite score per query row. Starts must be nonempty, finite, and inside the box.
/// A step tolerance establishes local search completion, not global optimality. Iteration limits retain usable candidates.
///
/// Each iteration polls two rows per free coordinate, one step down and one step up, clamped to the box.
/// A row that the clamp puts back onto the incumbent is not sent to `acquisition`: its score would equal the
/// incumbent score, so it could never pass the strict improvement test. `predictor_rows` counts only sent rows.
/// This rule needs an acquisition whose row score is deterministic and independent of the other rows, of the
/// batch size, and of the call order. Such an acquisition gives the same designs and scores as a full poll.
/// With `options.refined_starts = Some(k)`, only the `k` starts with the largest start scores are searched.
/// The best returned score then always comes from a refined start, because a search never lowers its score.
///
/// The result keeps one `trials` record per start. The first call scores every start once, so each record
/// reports one row for that call plus the poll rows of its own search, and the records sum to `predictor_rows`;
/// their iterations sum to `optimizer_iterations`.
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
    options.validate_refined_starts()?;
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
    let refined = options.refined_start_mask(scores.view());
    let mut predictor_rows = starts.nrows();
    let mut iterations = 0;
    let mut terminations = Vec::new();
    let mut trials = Vec::with_capacity(starts.nrows());
    let mut history = options.retain_history.then(Vec::new);
    for i in 0..starts.nrows() {
        let mut local_history = vec![scores[i]];
        if !refined[i] {
            // An unrefined start keeps its coordinates and its start score. Its record reports the one row
            // of the start-scoring call.
            terminations.push(AcquisitionTermination::NotRefined);
            trials.push(SamplingOptimizationTrial {
                design: designs.row(i).to_owned(),
                objective: -scores[i],
                converged: None,
                termination: Some(termination_token(AcquisitionTermination::NotRefined).into()),
                reported_query_rows: Some(1),
                iterations: Some(0),
                status_codes: Vec::new(),
                history: None,
            });
            if let Some(history) = &mut history {
                history.push(local_history);
            }
            continue;
        }
        // The rows and iterations of this start, for its record.
        let mut start_rows = 1;
        let mut start_iterations = 0;
        let mut step = options.initial_step;
        let mut termination = if free.is_empty() {
            AcquisitionTermination::FixedDomain
        } else {
            AcquisitionTermination::IterationLimit
        };
        if !free.is_empty() {
            for _ in 0..options.maximum_iterations {
                iterations += 1;
                start_iterations += 1;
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
                // A poll row clamped back onto the incumbent repeats the incumbent score, so it cannot
                // pass the strict improvement test. Skip it. A poll without other rows halves the step.
                let candidates = without_incumbent(candidates, designs.row(i));
                let improved = if candidates.nrows() == 0 {
                    false
                } else {
                    let proposed = checked_acquisition(&mut acquisition, candidates.view())?;
                    predictor_rows += candidates.nrows();
                    start_rows += candidates.nrows();
                    let best = (0..proposed.len())
                        .max_by(|&a, &b| proposed[a].total_cmp(&proposed[b]))
                        .unwrap_or(0);
                    let improved = proposed[best] > scores[i];
                    if improved {
                        designs.row_mut(i).assign(&candidates.row(best));
                        scores[i] = proposed[best];
                    }
                    improved
                };
                if !improved {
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
        trials.push(SamplingOptimizationTrial {
            design: designs.row(i).to_owned(),
            objective: -scores[i],
            converged: Some(termination != AcquisitionTermination::IterationLimit),
            termination: Some(termination_token(termination).into()),
            reported_query_rows: Some(start_rows),
            iterations: Some(start_iterations),
            status_codes: Vec::new(),
            history: None,
        });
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
        trials,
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

/// Remove the poll rows that have the same bits as the incumbent row and keep the order of the other rows.
/// Input is a poll matrix and the incumbent row of the same width. Return the poll itself when no row matches.
/// Bitwise equality keeps a row that differs only in the sign of a zero, so no distinct query is dropped.
pub(crate) fn without_incumbent(
    candidates: Array2<f64>,
    incumbent: ArrayView1<'_, f64>,
) -> Array2<f64> {
    let kept: Vec<usize> = (0..candidates.nrows())
        .filter(|&row| {
            candidates
                .row(row)
                .iter()
                .zip(incumbent.iter())
                .any(|(a, b)| a.to_bits() != b.to_bits())
        })
        .collect();
    if kept.len() == candidates.nrows() {
        candidates
    } else {
        candidates.select(Axis(0), &kept)
    }
}

/// Validate public prediction fields in place and require available uncertainty for acquisition arithmetic.
/// Input: a prediction whose public fields can have changed after construction. Output: its deviations.
fn acquisition_uncertainty(prediction: &Prediction) -> Result<&Array2<f64>> {
    prediction.validate()?;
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
