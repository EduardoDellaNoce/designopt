//! Acquisition scores and bounded search for selecting expensive evaluations.

use crate::Prediction;
use crate::SamplingOptimizationTrial;
use designopt_core::{DesignBox, DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};

/// Inclusive response limits, one interval per output.
///
/// An infinite bound has no boundary: the acquisition scores use only the finite bounds.
#[derive(Debug, Clone, serde::Serialize)]
pub struct ResponseLimits {
    /// Lower limit per output, in response units. Negative infinity means no lower limit.
    pub lower: Array1<f64>,
    /// Upper limit per output, in response units. Positive infinity means no upper limit.
    pub upper: Array1<f64>,
}

impl ResponseLimits {
    /// Create limits from equal-length vectors. A NaN lower or upper entry becomes negative or positive infinity.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] if the vectors are empty, differ in length, or an entry has `lower > upper`.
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

    /// Create limits that repeat one interval for `outputs` outputs.
    ///
    /// # Errors
    ///
    /// The errors of [`ResponseLimits::new`]. `outputs = 0` gives empty vectors, which `new` rejects.
    pub fn broadcast(lower: f64, upper: f64, outputs: usize) -> Result<Self> {
        Self::new(
            Array1::from_elem(outputs, lower),
            Array1::from_elem(outputs, upper),
        )
    }

    /// Check the stored vectors against an output count. The fields are public, so a caller can change them.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] if `outputs = 0`, a vector length differs from `outputs`,
    /// an entry is NaN, or an entry has `lower > upper`.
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

/// Score each query by how near a response limit its prediction is, relative to its deviation (straddle acquisition).
///
/// For each output, the score is `exploration_factor * deviation - distance`, where `distance` is the distance
/// from the predicted mean to the nearest finite limit. An output without finite limits contributes only
/// `exploration_factor * deviation`. The query score is the largest output score. The score is a margin in
/// response units, not a probability. A larger score marks a query near a limit or with a large deviation.
/// `exploration_factor` is in `[0, inf]`; positive infinity scores each query by its largest deviation only.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`] if the prediction is invalid or has no standard deviation (also for a zero
/// factor), if `limits` does not match the output count, or if `exploration_factor` is NaN or negative.
/// [`DesignOptError::Numerical`] if a score is not finite.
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
    /// A smaller response is better.
    Minimize,
    /// A larger response is better.
    Maximize,
}

/// Score each query by its expected improvement over the best observed response `best` of one output.
///
/// The improvement is `I = s * (mean - best) - exploration`, with `s = -1` for minimization and `s = +1` for
/// maximization. The score is `I * Phi(I / deviation) + deviation * phi(I / deviation)`, clipped at zero, where
/// `Phi` and `phi` are the standard normal distribution and density. A zero deviation gives `max(I, 0)`.
/// `exploration` is the required improvement, in response units.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`] if the prediction is invalid or has no standard deviation, if `output` is
/// not a valid column, if `best` is not finite, or if `exploration` is negative or not finite.
/// [`DesignOptError::Numerical`] if a score is not finite.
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

/// Score each query by its probability of an improvement larger than `exploration` over `best`.
///
/// The score is `Phi(I / deviation)` with the improvement `I` of [`expected_improvement`]. A zero deviation
/// gives 1 for `I > 0` and 0 otherwise.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`] for the invalid inputs of [`expected_improvement`].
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

/// Score each query by `s * mean + factor * deviation`, with `s = -1` for minimization and `+1` for maximization.
///
/// A larger score is better. For minimization the score is the negative lower confidence bound; for
/// maximization it is the upper confidence bound. `factor` is a finite deviation multiplier in `[0, inf)`.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`] if the prediction is invalid or has no standard deviation, if `output` is
/// not a valid column, or if `factor` is negative or not finite. [`DesignOptError::Numerical`] if a score is
/// not finite.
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

/// Score each query by its largest predicted standard deviation over the outputs.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`] if the prediction is invalid, has no standard deviation, or has no output.
/// [`DesignOptError::Numerical`] if a score is not finite.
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

/// Options of the coordinate pattern search of [`optimize_acquisition`].
///
/// Steps are fractions of each box side length (normalized box coordinates).
#[derive(Debug, Clone, serde::Serialize)]
pub struct AcquisitionOptimizerOptions {
    /// Largest number of poll iterations per start. Default: `100`.
    pub maximum_iterations: usize,
    /// First step, as a fraction of the box side length, in `(0, 1]`. Default: `0.25`.
    pub initial_step: f64,
    /// The search of a start stops when the step is at or below this finite positive value. Default: `1e-6`.
    pub step_tolerance: f64,
    /// Keep the score history of each start in [`AcquisitionOptimizationResult::objective_history`].
    /// Default: `false`.
    pub retain_history: bool,
    /// Refine only the `k` starts with the largest start scores. Default: `None`, which refines every start.
    ///
    /// The multistart searches ([`optimize_acquisition`] and [`native_bayesian_batch_optimizer`](crate::native_bayesian_batch_optimizer)) score all
    /// starts in one acquisition call, rank them (largest score first; on a tie the first start wins), and search
    /// only from the `k` best. Every other start keeps its coordinates and its start score, with the termination
    /// [`AcquisitionTermination::NotRefined`], so the result rows stay aligned with the start rows. `k` must be
    /// positive; `k` at or above the start count refines every start. The one-start
    /// [`native_internal_acquisition_optimizer`](crate::native_internal_acquisition_optimizer) always refines its start. Optimal sampling rejects this option,
    /// because it ranks its trials by feasibility as well as by gain.
    ///
    /// Tradeoff: a search from a start with a low score can still reach the largest acquisition maximum, so
    /// this option can miss it. It costs about `k / starts` of the predictor rows of the default.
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

/// Termination of the search from one start.
///
/// Serialization uses kebab case (`"step-tolerance"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum AcquisitionTermination {
    /// The step fell to the step tolerance: a local search completion, not a proof of a global maximum.
    StepTolerance,
    /// The search used all iterations before the step fell to the tolerance. The row is still usable.
    IterationLimit,
    /// The box has no free coordinate (every side length is zero), so no search ran.
    FixedDomain,
    /// The start was not among the `refined_starts` best start scores, so no search ran from it.
    NotRefined,
}

/// Result of [`optimize_acquisition`]: one row per start, in start order.
#[derive(Debug, Clone, serde::Serialize)]
pub struct AcquisitionOptimizationResult {
    /// Final design of each start, inside the box.
    pub designs: Array2<f64>,
    /// Final acquisition score of each start. An unrefined start keeps its start score.
    pub acquisition: Array1<f64>,
    /// True when no search stopped at [`AcquisitionTermination::IterationLimit`].
    /// Unrefined starts do not count.
    pub converged: bool,
    /// Termination of each start.
    pub terminations: Vec<AcquisitionTermination>,
    /// Number of rows sent to the acquisition, including the first call that scores every start.
    pub predictor_rows: usize,
    /// Total poll iterations over all starts.
    pub optimizer_iterations: usize,
    /// Score after each iteration, one vector per start, starting with the start score.
    /// `None` unless [`AcquisitionOptimizerOptions::retain_history`] is set.
    pub objective_history: Option<Vec<Vec<f64>>>,
    /// One record per start, in start order.
    ///
    /// A record holds the final design, the negative final score as `objective`, `converged`
    /// (`Some(termination != IterationLimit)` for a refined start, `None` for an unrefined one), the termination,
    /// the acquisition rows and the iterations of this start. It has no status code and no history; the score
    /// histories stay in `objective_history`. The record rows sum to `predictor_rows`, and the record iterations
    /// sum to `optimizer_iterations`.
    ///
    /// The record termination uses snake case (`"step_tolerance"`, `"iteration_limit"`, `"fixed_domain"`,
    /// `"not_refined"`), the vocabulary of every producer of [`SamplingOptimizationTrial`]. `terminations`
    /// serializes the same values in kebab case.
    ///
    /// The first call scores every start once, so a refined start reports `1 +` its poll rows and an unrefined
    /// start reports `Some(1)`. [`native_bayesian_batch_optimizer`](crate::native_bayesian_batch_optimizer) counts the start-scoring rows only in its
    /// batch total, so it reports `Some(0)` for an unrefined start.
    pub trials: Vec<SamplingOptimizationTrial>,
}

/// Return the snake-case termination token of a per-start record.
fn termination_token(termination: AcquisitionTermination) -> &'static str {
    match termination {
        AcquisitionTermination::StepTolerance => "step_tolerance",
        AcquisitionTermination::IterationLimit => "iteration_limit",
        AcquisitionTermination::FixedDomain => "fixed_domain",
        AcquisitionTermination::NotRefined => "not_refined",
    }
}

/// Maximize a batch acquisition by a bounded coordinate pattern search from each start.
///
/// An acquisition scores candidate designs; a larger score marks a more useful expensive evaluation.
/// `acquisition` takes a query matrix and returns one finite score per row. Each iteration polls two rows per
/// free coordinate, one step down and one step up, clamped to the box. The search moves to the best poll row
/// if it is strictly better, and halves the step otherwise. A step at the tolerance is a local search
/// completion, not a proof of a global maximum.
///
/// A poll row that the clamp puts back onto the incumbent is not sent to `acquisition`: its score equals the
/// incumbent score, so it cannot pass the strict improvement test. This rule needs an acquisition whose row
/// score is deterministic and independent of the other rows, of the batch size, and of the call order.
/// With [`AcquisitionOptimizerOptions::refined_starts`], the best returned score always comes from a refined
/// start, because a search never lowers its score.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`] if `starts` is empty, has the wrong width, holds a nonfinite value or a row
/// outside `bounds`; if `initial_step` is outside `(0, 1]` or `step_tolerance` is not finite and positive; if
/// `refined_starts = Some(0)`; if a box side length is not finite; or if `acquisition` returns the wrong number
/// of scores. [`DesignOptError::Numerical`] if a score is not finite. An error from `acquisition` is returned
/// unchanged.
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

/// Selected query designs, their acquisition scores, and optional candidate and search evidence.
#[derive(Debug, Clone, serde::Serialize)]
pub struct CandidateSelection {
    /// Selected designs, one per row.
    pub designs: Array2<f64>,
    /// Acquisition score of each selected design, if the selection scored them.
    pub acquisition: Option<Array1<f64>>,
    /// Candidate pool that the selection ranked, if the selection kept it.
    pub candidates: Option<Array2<f64>>,
    /// Acquisition score of each pool candidate, if the selection kept the pool.
    pub candidate_acquisition: Option<Array1<f64>>,
    /// Search result, if the selection ran [`optimize_acquisition`].
    pub optimizer_result: Option<AcquisitionOptimizationResult>,
    /// `Some(true)` when no candidate met the response-region filter and the selection used the unfiltered
    /// candidates. `None` when the selection has no response-region filter.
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

/// Validate a prediction, whose public fields can have changed after construction, and return its deviations.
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

/// Return the standard normal cumulative probability `Phi(z)`.
///
/// It evaluates the complementary error function directly, so the lower tail keeps its relative accuracy.
pub fn normal_cdf(z: f64) -> f64 {
    0.5 * libm::erfc(-z / std::f64::consts::SQRT_2)
}

/// Return the standard normal upper-tail probability `1 - Phi(z)`, without a subtraction from one.
pub fn normal_survival(z: f64) -> f64 {
    0.5 * libm::erfc(z / std::f64::consts::SQRT_2)
}

/// Standard normal probability density.
fn normal_density(z: f64) -> f64 {
    (-0.5 * z * z).exp() / (2.0 * std::f64::consts::PI).sqrt()
}
