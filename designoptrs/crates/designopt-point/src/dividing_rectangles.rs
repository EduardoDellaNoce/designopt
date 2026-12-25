//! Global search by dividing rectangles (DIRECT) in a finite box.
//!
//! DIRECT normalizes the free coordinates to a unit cube and samples its center.
//! For a rectangle with center value `f` and normalized center-to-corner distance
//! `d`, a possible slope `K` gives the prediction `f - K d`. Small slopes favor
//! low values. Large slopes favor room to improve. Each selected rectangle
//! minimizes this prediction for some positive slope and meets the improvement
//! margin. The candidates lie on the lower-right convex hull of `(d, f)`.
//!
//! The search samples the outer thirds of every longest side. It cuts along
//! the side with the best probe first. Each later cut trisects only the central
//! piece, so the best probe keeps a large rectangle. Locally biased DIRECT
//! (DIRECT-L) uses the longest normalized side for size and selects one rectangle
//! per size. This can reduce exploration.
//!
//! The barrier skips infeasible objectives. If every largest rectangle lacks
//! a value, the search explores the oldest of them. Jones's auxiliary function
//! compares `(max(f - t, 0) + v) / d` over all targets `t` that meet the margin.
//! The sum `v` weights excesses beyond tolerance by observed objective-to-residual
//! slope ratios. Without a feasible sample, the method minimizes `v / d`.
//! Either policy can miss a narrow feasible region or an equality.
//!
//! A known Euclidean Lipschitz constant `L` for the whole physical box gives
//! a different test. Every point in a rectangle has value at least `f - L r`,
//! where `r` is the maximum distance from the sampled point to a physical corner.
//! The minimum of these bounds covers the box. Exact rational subdivisions include
//! the effect of rounding sample coordinates. The bound rounds down and the gap
//! rounds up. The argument assumes accurate deterministic observations and a valid
//! constant. The method cannot verify those assumptions.
//!
//! See Jones, Perttunen and Stuckman (1993), *Lipschitzian optimization without
//! the Lipschitz constant*, Gablonsky and Kelley (2001), *A locally-biased form of
//! the DIRECT algorithm*, and Jones (2001), *The DIRECT global optimization algorithm*.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::time::Instant;

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, Axis};
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};

use crate::constrained::{ConstraintResiduals, NonfiniteModelPolicy};
use crate::evaluation::objective_channel;
use crate::results::retain_record;
use crate::workflow::PointProblem;
use crate::{
    EvaluationBudget, EvaluationCounts, EvaluationLedger, EvaluationOptions, ObservationWitness,
    OptimizationStatus, QualificationEvidence, qualify_result,
};

/// How infeasible centers enter rectangle selection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum DirectConstraintHandling {
    /// Evaluate only feasible objectives.
    #[default]
    Barrier,
    /// Use objectives and weighted constraint violations throughout the box.
    AuxiliaryFunction,
}

impl DirectConstraintHandling {
    /// All choices in declaration order.
    pub const ALL: [Self; 2] = [Self::Barrier, Self::AuxiliaryFunction];

    /// Return the shared option name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Barrier => "barrier",
            Self::AuxiliaryFunction => "auxiliary-function",
        }
    }

    /// Parse a shared name or return `None` for an unknown choice.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|c| designopt_core::choice_names::choice_name_matches(name, c.as_str()))
    }
}
designopt_core::assert_choice_names!(DirectConstraintHandling);

/// Controls for [`dividing_rectangles`].
#[derive(Clone, Debug)]
pub struct DividingRectanglesOptions {
    /// Maximum partition updates. Zero evaluates only the center. Default `100`.
    pub max_iterations: usize,
    /// Combined objective and constraint row cap. Zero admits no center. Default `10_000`.
    pub max_evaluations: usize,
    /// Finite nonnegative predicted improvement as a fraction of the absolute best
    /// feasible value. Larger fractions favor exploration. Default `1e-4`.
    pub epsilon: f64,
    /// Use DIRECT-L. Default `false`. Tradeoff: fewer probes can miss distant minima.
    pub locally_biased: bool,
    /// Finite nonnegative bound on objective change per unit Euclidean distance
    /// in physical coordinates. Default `None` disables the certificate.
    pub lipschitz_constant: Option<f64>,
    /// Maximum certified absolute gap, finite and nonnegative. Default `1e-6`.
    pub gap_tolerance: f64,
    /// Default [`DirectConstraintHandling::Barrier`]. The auxiliary function
    /// needs finite absolute slope sums and weighted violations.
    pub constraint_handling: DirectConstraintHandling,
    /// Scalar evaluation policy. Penalty, multipliers and merit weights must be
    /// zero, as in the default policy.
    pub evaluation: EvaluationOptions,
    /// Keep iteration records independently of the progress callback. Default `true`.
    pub retain_history: bool,
    /// Positive record spacing. The first and latest iterations also qualify. Default `1`.
    pub history_stride: usize,
    /// Positive cap on the latest selected records. Default `None` keeps all.
    pub history_limit: Option<usize>,
    /// Include new centers and values in each iteration. Default `false`.
    pub retain_trials: bool,
}

impl Default for DividingRectanglesOptions {
    fn default() -> Self {
        Self {
            max_iterations: 100,
            max_evaluations: 10_000,
            epsilon: 1e-4,
            locally_biased: false,
            lipschitz_constant: None,
            gap_tolerance: 1e-6,
            constraint_handling: DirectConstraintHandling::Barrier,
            evaluation: EvaluationOptions::default(),
            retain_history: true,
            history_stride: 1,
            history_limit: None,
            retain_trials: false,
        }
    }
}

impl DividingRectanglesOptions {
    /// Check the controls before evaluating any design.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for a field outside its documented domain.
    pub fn validate(&self) -> Result<()> {
        for (name, value) in [
            ("epsilon", self.epsilon),
            ("gap_tolerance", self.gap_tolerance),
            (
                "lipschitz_constant",
                self.lipschitz_constant.unwrap_or_default(),
            ),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(DesignOptError::InvalidInput(format!(
                    "{name} must be finite and nonnegative."
                )));
            }
        }
        if self.history_stride == 0 || self.history_limit == Some(0) {
            return Err(DesignOptError::InvalidInput(
                "history_stride and a supplied history_limit must be positive.".into(),
            ));
        }
        self.evaluation.validate()?;
        if self.evaluation.has_constraint_terms() {
            return Err(DesignOptError::InvalidInput(
                "evaluation must have zero penalty, multipliers and merit weights.".into(),
            ));
        }
        Ok(())
    }
}

/// One partition update and the resulting incumbent.
#[derive(Clone, Debug, serde::Serialize)]
pub struct DividingRectanglesIteration {
    /// One-based iteration before thinning.
    pub iteration: usize,
    /// Best physical center after this update.
    pub point: Array1<f64>,
    /// Objective of `point`. Positive infinity marks an unavailable objective.
    pub objective_value: f64,
    /// Number of rectangles after the update.
    pub rectangle_count: usize,
    /// Selected centers before the cuts, one physical design per row.
    /// The budget can restrict the cuts to a prefix of this selection.
    pub potentially_optimal_centers: Array2<f64>,
    /// Normalized size of each selected rectangle before the cuts.
    pub potentially_optimal_sizes: Array1<f64>,
    /// New physical centers in probe order when `retain_trials` is true.
    pub trial_points: Option<Array2<f64>>,
    /// Probe values when `retain_trials` is true. A skipped probe has value positive infinity.
    pub trial_objectives: Option<Array1<f64>>,
    /// Global bound after this update, as in [`DividingRectanglesResult`].
    pub lower_bound: Option<f64>,
    /// Certified gap after this update, as in [`DividingRectanglesResult`].
    pub gap: Option<f64>,
    /// Cumulative callback work.
    pub counts: EvaluationCounts,
    /// Wall-clock seconds since the solve began.
    pub elapsed_seconds: f64,
}

/// Observe each completed partition update. Return true to request a stop before gap checks.
pub type DividingRectanglesProgressCallback<'a> =
    dyn FnMut(&DividingRectanglesIteration) -> bool + 'a;

/// Best observation and optional global certificate.
///
/// Only a feasible observation and a finite gap within tolerance support `Optimal`.
/// The certificate depends on the validity of the supplied Lipschitz constant.
/// A fixed box without a certificate permits no further step.
#[derive(Clone, Debug, serde::Serialize)]
pub struct DividingRectanglesResult {
    /// Best finite feasible center, or the least violating center. The box center
    /// serves as a placeholder when the budget admits no observation.
    pub point: Array1<f64>,
    /// Objective of `point`. Positive infinity marks a skipped or rejected value.
    /// None when the budget denied initialization.
    pub objective_value: Option<f64>,
    /// Physical box center.
    pub initial_point: Array1<f64>,
    /// Center value with the same conventions as `objective_value`.
    pub initial_objective_value: Option<f64>,
    /// Residuals from the accepted observation. None without constraints or an observation.
    pub final_constraints: Option<ConstraintResiduals>,
    /// Number of remaining rectangles. Zero without a center observation.
    pub rectangle_count: usize,
    /// Global lower bound in objective units. None without a constant, a finite
    /// objective at every center or a representable bound.
    pub lower_bound: Option<f64>,
    /// Feasible objective minus the lower bound, rounded upward. None if either
    /// is missing or the difference overflows.
    pub gap: Option<f64>,
    /// Final qualified termination reason.
    pub status: OptimizationStatus,
    /// Termination before workflow selection.
    pub solver_status: OptimizationStatus,
    /// True only for a certified feasible solution.
    pub success: bool,
    /// Feasibility of the returned observation. None without a sample.
    pub feasible: Option<bool>,
    /// Largest raw constraint excess. None without a sample.
    pub constraint_violation: Option<f64>,
    /// Explanation of the termination.
    pub message: String,
    /// Completed updates before history thinning.
    pub n_iterations: usize,
    /// Callback work including all probes.
    pub counts: EvaluationCounts,
    /// Total wall-clock seconds.
    pub elapsed_seconds: f64,
    /// Selected updates in chronological order.
    pub history: Vec<DividingRectanglesIteration>,
}

fn exact(x: f64) -> BigRational {
    BigRational::from_float(x).expect("finite coordinate, objective or constant")
}

fn round_up(x: BigRational) -> f64 {
    let rounded = x.to_f64().unwrap_or(f64::INFINITY);
    if rounded.is_finite() && exact(rounded) < x {
        rounded.next_up()
    } else {
        rounded
    }
}

/// A free physical interval and its number of trisections in the unit cube.
#[derive(Clone)]
struct Side {
    column: usize,
    depth: i32,
    midpoint: BigRational,
    radius: BigRational,
}

impl Side {
    fn outer_midpoints(&self) -> [BigRational; 2] {
        let offset = &self.radius * BigRational::new(2.into(), 3.into());
        [&self.midpoint - &offset, &self.midpoint + offset]
    }
}

#[derive(Clone)]
struct Sample {
    point: Array1<f64>,
    value: f64,
    constraints: Option<ConstraintResiduals>,
    excesses: Vec<f64>,
    violation: f64,
}

struct Rectangle {
    sides: Vec<Side>,
    sample: Sample,
    size: f64,
    bound: Option<f64>,
}

fn normalized_width(depth: i32) -> f64 {
    BigRational::from_integer(3.into())
        .pow(-depth)
        .to_f64()
        .expect("width in the unit interval")
}

impl Rectangle {
    fn new(sides: Vec<Side>, sample: Sample, options: &DividingRectanglesOptions) -> Self {
        let shallowest = sides.iter().map(|s| s.depth).min().unwrap_or_default();
        let longest = sides.iter().filter(|s| s.depth == shallowest).count();
        let mut size = normalized_width(shallowest);
        if !options.locally_biased {
            // Every short side is one third as long as a longest side.
            size *= (longest as f64 + (sides.len() - longest) as f64 / 9.0).sqrt() / 2.0;
        }
        let bound = options.lipschitz_constant.and_then(|constant| {
            if !sample.value.is_finite() {
                return None;
            }
            // The true center and the sampled point can differ. The farthest
            // corner uses the longer distance on each physical axis.
            let mut squared = BigRational::zero();
            for side in &sides {
                let error = (exact(sample.point[side.column]) - &side.midpoint).abs();
                squared += (&side.radius + error).pow(2);
            }
            squared *= exact(constant).pow(2);
            // Round the square root upward to a multiple of the smallest
            // positive binary64 number before subtracting it from the value.
            let unit = exact(f64::from_bits(1));
            let scaled = squared / unit.pow(2);
            let mut steps = scaled.to_integer().sqrt();
            if BigRational::from_integer(&steps * &steps) < scaled {
                steps += 1;
            }
            let bound = -round_up(BigRational::from_integer(steps) * unit - exact(sample.value));
            bound.is_finite().then_some(bound)
        });
        Self {
            sides,
            sample,
            size,
            bound,
        }
    }
}

fn certificate(partition: &[Rectangle], best: &Sample) -> (Option<f64>, Option<f64>) {
    let lower = partition
        .iter()
        .try_fold(f64::INFINITY, |lower, cell| Some(lower.min(cell.bound?)));
    let gap = lower.and_then(|bound| {
        if best.violation > 0.0 || !best.value.is_finite() {
            return None;
        }
        let gap = round_up(exact(best.value) - exact(bound));
        (gap.is_finite() && gap >= 0.0).then_some(gap)
    });
    (lower, gap)
}

/// Reserve every row first. The barrier releases unused objective rows on return.
fn observe(
    problem: &mut PointProblem<'_, '_>,
    points: &Array2<f64>,
    handling: DirectConstraintHandling,
    ledger: &EvaluationLedger,
) -> Result<Option<Vec<Sample>>> {
    let rows = points.nrows();
    let constraint_rows = if problem.constraints.is_some() {
        rows
    } else {
        0
    };
    let Ok(mut reservation) = ledger.reserve(rows, constraint_rows) else {
        return Ok(None);
    };
    let auxiliary = handling == DirectConstraintHandling::AuxiliaryFunction;
    let allow_infinite = problem.objective.allows_positive_infinity()
        || problem
            .constraints
            .as_ref()
            .is_some_and(|c| c.nonfinite_policy == NonfiniteModelPolicy::Reject);
    let mut values = Array1::from_elem(rows, f64::INFINITY);
    if auxiliary || problem.constraints.is_none() {
        values = objective_channel(problem.objective, points.view(), &mut reservation)?;
    }
    let mut samples = points
        .rows()
        .into_iter()
        .map(|point| Sample {
            point: point.to_owned(),
            value: f64::INFINITY,
            constraints: None,
            excesses: Vec::new(),
            violation: 0.0,
        })
        .collect::<Vec<_>>();
    if let Some(source) = problem.constraints.as_deref_mut() {
        let records = source.evaluate_channel(points.view(), &mut reservation)?;
        let tolerances = &source.tolerances;
        let mut feasible = Vec::new();
        for (i, (sample, record)) in samples.iter_mut().zip(records).enumerate() {
            let inequalities = record
                .inequality
                .iter()
                .zip(&tolerances.inequality)
                .map(|(g, t)| g - t);
            let equalities = record
                .equality
                .iter()
                .zip(&tolerances.equality)
                .map(|(h, t)| h.abs() - t);
            for excess in inequalities.chain(equalities) {
                sample.violation = sample.violation.max(excess);
                if auxiliary {
                    sample.excesses.push(excess.max(0.0));
                }
            }
            if sample.violation == 0.0 {
                feasible.push(i);
            }
            sample.constraints = Some(record);
        }
        if !auxiliary && !feasible.is_empty() {
            let admitted = points.select(Axis(0), &feasible);
            let observed = objective_channel(problem.objective, admitted.view(), &mut reservation)?;
            for (row, value) in feasible.into_iter().zip(observed) {
                values[row] = value;
            }
        }
    }
    for (sample, value) in samples.iter_mut().zip(values) {
        let skipped = !auxiliary && sample.violation > 0.0;
        if !(value.is_finite() || (allow_infinite || skipped) && value == f64::INFINITY) {
            return Err(DesignOptError::Evaluation(
                "objective returned non-finite values".into(),
            ));
        }
        sample.value = value;
    }
    Ok(Some(samples))
}

/// Best height and tied center indices at one normalized size.
struct SizeClass {
    size: f64,
    height: f64,
    indices: Vec<usize>,
}

/// Append the lower-right hull members supported by a slope in [start, end].
fn hull(
    classes: &BTreeMap<u64, SizeClass>,
    target: f64,
    start: f64,
    end: f64,
    mut select: impl FnMut(usize),
) {
    let mut chain: Vec<(&SizeClass, f64)> = Vec::new();
    for class in classes.values() {
        let mut slope = 0.0;
        while let Some(&(previous, previous_slope)) = chain.last() {
            slope = (class.height - previous.height) / (class.size - previous.size);
            // Increasing slopes trace the lower hull. Collinear points tie.
            if slope > 0.0 && slope >= previous_slope {
                break;
            }
            chain.pop();
        }
        chain.push((class, if chain.is_empty() { 0.0 } else { slope }));
    }
    for (i, &(class, slope)) in chain.iter().enumerate() {
        let upper = chain.get(i + 1).map_or(end, |next| end.min(next.1));
        // The largest supporting slope gives the best prediction for this size.
        if start.max(slope).max((class.height - target) / class.size) <= upper {
            for &index in &class.indices {
                select(index);
            }
        }
    }
}

fn potentially_optimal(
    partition: &[Rectangle],
    best: &Sample,
    rates: &[f64],
    options: &DividingRectanglesOptions,
) -> Vec<usize> {
    if partition.iter().any(|r| r.size == 0.0) || rates.iter().any(|s| !s.is_finite()) {
        return Vec::new();
    }
    let auxiliary = rates.len() > 1;
    let mut costs = vec![0.0_f64; partition.len()];
    let mut finite = Vec::new();
    let mut scale = 1e-300_f64;
    let mut largest = 0;
    for (i, r) in partition.iter().enumerate() {
        if r.size > partition[largest].size {
            largest = i;
        }
        if r.sample.value.is_finite() {
            finite.push(i);
            scale = scale.max(r.sample.value.abs());
        }
        if auxiliary {
            let base = if rates[0] == 0.0 { 1.0 } else { rates[0] };
            costs[i] = r
                .sample
                .excesses
                .iter()
                .zip(&rates[1..])
                .map(|(excess, rate)| excess * (base / rate.max(1e-30)))
                .sum();
            if !costs[i].is_finite() {
                return Vec::new();
            }
            scale = scale.max(costs[i]);
        }
    }
    let activation: Vec<_> = partition
        .iter()
        .zip(&costs)
        .map(|(r, v)| (v / scale) / r.size)
        .collect();
    if activation.iter().any(|a| !a.is_finite()) {
        return Vec::new();
    }
    let mut selected = Vec::new();
    if finite.is_empty() || best.violation > 0.0 || !best.value.is_finite() {
        if !auxiliary {
            return vec![largest];
        }
        let least = activation.iter().copied().fold(f64::INFINITY, f64::min);
        selected.extend((0..partition.len()).filter(|&i| activation[i] == least));
    } else {
        let reference = best.value / scale;
        let target = reference - options.epsilon * reference.abs();
        let largest_finite = finite
            .iter()
            .map(|&i| partition[i].size)
            .fold(0.0, f64::max);
        if auxiliary {
            finite.sort_by(|&i, &j| {
                activation[i].total_cmp(&activation[j]).then_with(|| {
                    partition[j]
                        .sample
                        .value
                        .partial_cmp(&partition[i].sample.value)
                        .expect("finite values")
                })
            });
        }
        // The auxiliary score is <= K precisely when v <= K d and f + v - K d <= t.
        // Each line enters the hull at K = v / d. Feasible lines start together at zero.
        let mut classes: BTreeMap<u64, SizeClass> = BTreeMap::new();
        // A center can win on several disjoint slope intervals. Divide it only once.
        let mut seen = vec![false; partition.len()];
        let mut nominate = |i: usize| {
            if !seen[i] {
                selected.push(i);
                seen[i] = true;
            }
        };
        let mut start = 0.0;
        for i in finite {
            let r = &partition[i];
            let height = r.sample.value / scale + costs[i] / scale;
            // Positive finite sizes have the same ordering as their bit patterns.
            let key = r.size.to_bits();
            if classes.get(&key).is_some_and(|c| c.height < height) {
                continue;
            }
            if activation[i] > 0.0 {
                hull(&classes, target, start, activation[i], &mut nominate);
                start = activation[i];
            }
            let class = classes.entry(key).or_insert_with(|| SizeClass {
                size: r.size,
                height,
                indices: Vec::new(),
            });
            if class.height > height {
                class.height = height;
                class.indices.clear();
            }
            class.indices.push(i);
        }
        hull(&classes, target, start, f64::INFINITY, nominate);
        if partition[largest].size > largest_finite {
            selected.push(largest);
        }
    }
    if options.locally_biased {
        let mut sizes = HashSet::new();
        selected.retain(|&i| sizes.insert(partition[i].size.to_bits()));
    }
    selected
}

struct Cut {
    parent: usize,
    axis: usize,
    row: usize,
    midpoints: [BigRational; 2],
}

/// Plan one batch of paired probes. A pair always fits or is left for another run.
fn probes(partition: &[Rectangle], selected: &[usize], pairs: usize) -> (Array2<f64>, Vec<Cut>) {
    let mut cuts = Vec::new();
    'parents: for &parent in selected {
        let sides = &partition[parent].sides;
        let least = sides
            .iter()
            .map(|side| side.depth)
            .min()
            .expect("free axis");
        for (axis, side) in sides.iter().enumerate() {
            if side.depth == least {
                cuts.push(Cut {
                    parent,
                    axis,
                    row: 2 * cuts.len(),
                    midpoints: side.outer_midpoints(),
                });
                if cuts.len() == pairs {
                    break 'parents;
                }
            }
        }
    }
    let mut points = Array2::zeros((2 * cuts.len(), partition[0].sample.point.len()));
    for cut in &cuts {
        let parent = &partition[cut.parent];
        for (offset, midpoint) in cut.midpoints.iter().enumerate() {
            let mut row = points.row_mut(cut.row + offset);
            row.assign(&parent.sample.point);
            row[parent.sides[cut.axis].column] = midpoint.to_f64().expect("finite point");
        }
    }
    (points, cuts)
}

fn subdivide(
    partition: &mut Vec<Rectangle>,
    cuts: &mut [Cut],
    samples: &[Sample],
    rates: &mut [f64],
    options: &DividingRectanglesOptions,
) {
    for group in cuts.chunk_by_mut(|a, b| a.parent == b.parent) {
        let index = group[0].parent;
        let parent = &partition[index];
        if rates.len() > 1 {
            for cut in group.iter() {
                let step = normalized_width(parent.sides[cut.axis].depth + 1);
                for child in &samples[cut.row..cut.row + 2] {
                    if parent.sample.value.is_finite() && child.value.is_finite() {
                        rates[0] += (child.value - parent.sample.value).abs() / step;
                        let left = parent
                            .sample
                            .constraints
                            .as_ref()
                            .expect("constraint source");
                        let right = child.constraints.as_ref().expect("constraint source");
                        let changes = left
                            .inequality
                            .iter()
                            .chain(&left.equality)
                            .zip(right.inequality.iter().chain(&right.equality));
                        for (rate, (a, b)) in rates[1..].iter_mut().zip(changes) {
                            *rate += (a - b).abs() / step;
                        }
                    }
                }
            }
        }
        let best_probe = |c: &Cut| samples[c.row].value.min(samples[c.row + 1].value);
        group.sort_by(|a, b| {
            best_probe(a)
                .partial_cmp(&best_probe(b))
                .expect("validated objectives")
        });
        // Each later cut acts only on the middle piece left by the preceding cut.
        let mut middle = parent.sides.clone();
        for cut in group {
            middle[cut.axis].depth += 1;
            middle[cut.axis].radius /= BigRational::from_integer(3.into());
            for (offset, midpoint) in cut.midpoints.iter().enumerate() {
                let mut outer = middle.clone();
                outer[cut.axis].midpoint = midpoint.clone();
                partition.push(Rectangle::new(
                    outer,
                    samples[cut.row + offset].clone(),
                    options,
                ));
            }
        }
        partition[index] = Rectangle::new(middle, partition[index].sample.clone(), options);
    }
}

/// Search the finite continuous box of `problem` using DIRECT or DIRECT-L.
///
/// The box center replaces the supplied starts. The smaller of the problem budget
/// and `options.max_evaluations` limits combined objective and constraint rows.
/// The barrier reserves space for both objectives before each trisection.
/// A skipped objective costs no row. The optional progress callback receives each
/// completed update even when the result retains no history.
///
/// # Errors
///
/// Returns `InvalidInput` for invalid controls, integer variables or nonfinite bounds.
/// Callback errors propagate. Objective values must be finite unless the objective
/// or constraint policy explicitly allows positive infinity for rejected designs.
///
/// # Examples
///
/// ```
/// use designopt_point::{PointBounds, workflow::PointProblem};
/// use designopt_point::dividing_rectangles::{dividing_rectangles, DividingRectanglesOptions};
/// use ndarray::{array, ArrayView1};
///
/// let mut distance = |x: ArrayView1<'_, f64>| Ok((x[0] - 2.0).abs());
/// let bounds = PointBounds::new(array![0.0], array![6.0])?;
/// let mut problem = PointProblem::new(&mut distance, bounds, array![0.0].view());
/// let options = DividingRectanglesOptions {
///     lipschitz_constant: Some(1.0), gap_tolerance: 0.01, ..Default::default()
/// };
/// let result = dividing_rectangles(&mut problem, &options, None)?;
/// assert!(result.success && result.gap.is_some_and(|gap| gap <= 0.01));
/// # Ok::<(), designopt_core::DesignOptError>(())
/// ```
pub fn dividing_rectangles(
    problem: &mut PointProblem<'_, '_>,
    options: &DividingRectanglesOptions,
    mut progress: Option<&mut DividingRectanglesProgressCallback<'_>>,
) -> Result<DividingRectanglesResult> {
    let start = Instant::now();
    options.validate()?;
    if !problem.integer_variables.is_empty() {
        return Err(DesignOptError::InvalidInput(
            "dividing_rectangles requires continuous variables.".into(),
        ));
    }
    let bounds = &problem.bounds;
    let mut center = bounds.lower().clone();
    let mut sides = Vec::new();
    for (column, (&lo, &hi)) in bounds.lower().iter().zip(bounds.upper()).enumerate() {
        if !lo.is_finite() || !hi.is_finite() {
            return Err(DesignOptError::InvalidInput(
                "dividing_rectangles requires finite bounds.".into(),
            ));
        }
        if lo < hi {
            let radius = (exact(hi) - exact(lo)) / BigRational::from_integer(2.into());
            let midpoint = exact(lo) + &radius;
            center[column] = midpoint.to_f64().expect("finite center");
            sides.push(Side {
                column,
                depth: 0,
                midpoint,
                radius,
            });
        }
    }
    let limit = options
        .max_evaluations
        .min(problem.evaluation_budget.total.unwrap_or(usize::MAX));
    let ledger = EvaluationLedger::new(EvaluationBudget { total: Some(limit) });
    let per_design = 1 + usize::from(problem.constraints.is_some());
    let mut history = VecDeque::new();
    let mut n_iterations = 0;
    let mut partition = Vec::new();
    let mut best = None;
    let mut initial_objective_value = None;
    let (mut lower_bound, mut gap) = (None, None);
    let handling = options.constraint_handling;
    let initial = center.view().insert_axis(Axis(0)).to_owned();
    let (status, message) = if let Some(mut rows) = observe(problem, &initial, handling, &ledger)? {
        let mut incumbent = rows.pop().expect("center observation");
        initial_objective_value = Some(incumbent.value);
        let mut rates = vec![0.0; 1 + incumbent.excesses.len()];
        partition.push(Rectangle::new(sides, incumbent.clone(), options));
        (lower_bound, gap) = certificate(&partition, &incumbent);
        let outcome = loop {
            if gap.is_some_and(|g| g <= options.gap_tolerance) {
                break (
                    OptimizationStatus::Optimal,
                    "The certified global gap meets the tolerance.",
                );
            }
            if n_iterations >= options.max_iterations {
                break (
                    OptimizationStatus::MaxIterations,
                    "The partition reached the iteration limit.",
                );
            }
            if partition[0].sides.is_empty() {
                break (
                    OptimizationStatus::NoRepresentableProgress,
                    "The box has no free coordinate.",
                );
            }
            let pairs = ledger.remaining().expect("solver row limit") / per_design / 2;
            if pairs == 0 {
                break (
                    OptimizationStatus::MaxEvaluations,
                    "The evaluation budget cannot admit another trisection.",
                );
            }
            let selected = potentially_optimal(&partition, &incumbent, &rates, options);
            if selected.is_empty() {
                break (
                    OptimizationStatus::NumericalError,
                    "A rectangle selection score exceeded the finite range.",
                );
            }
            let sizes = Array1::from_iter(selected.iter().map(|&i| partition[i].size));
            let (points, mut cuts) = probes(&partition, &selected, pairs);
            let Some(samples) = observe(problem, &points, handling, &ledger)? else {
                break (
                    OptimizationStatus::MaxEvaluations,
                    "The evaluation budget denied a callback batch.",
                );
            };
            for sample in &samples {
                if (sample.violation, sample.value) < (incumbent.violation, incumbent.value) {
                    incumbent = sample.clone();
                }
            }
            subdivide(&mut partition, &mut cuts, &samples, &mut rates, options);
            (lower_bound, gap) = certificate(&partition, &incumbent);
            n_iterations += 1;
            if options.retain_history || progress.is_some() {
                let centers =
                    Array2::from_shape_fn((selected.len(), center.len()), |(row, col)| {
                        partition[selected[row]].sample.point[col]
                    });
                let record = DividingRectanglesIteration {
                    iteration: n_iterations,
                    point: incumbent.point.clone(),
                    objective_value: incumbent.value,
                    rectangle_count: partition.len(),
                    potentially_optimal_centers: centers,
                    potentially_optimal_sizes: sizes,
                    trial_points: options.retain_trials.then_some(points),
                    trial_objectives: options
                        .retain_trials
                        .then(|| Array1::from_iter(samples.iter().map(|s| s.value))),
                    lower_bound,
                    gap,
                    counts: ledger.counts(),
                    elapsed_seconds: start.elapsed().as_secs_f64(),
                };
                let stop = progress.as_mut().is_some_and(|callback| callback(&record));
                if options.retain_history {
                    retain_record(
                        &mut history,
                        record,
                        options.history_stride,
                        options.history_limit,
                        |r| r.iteration,
                    );
                }
                if stop {
                    break (OptimizationStatus::Stopped, "Stopped by callback.");
                }
            }
        };
        best = Some(incumbent);
        outcome
    } else {
        (
            OptimizationStatus::MaxEvaluations,
            "The evaluation budget cannot admit the center.",
        )
    };

    let (witness, final_constraints) = if let Some(sample) = best {
        let feasible = sample.violation == 0.0 && problem.bounds.contains(sample.point.view());
        let violation = sample
            .constraints
            .as_ref()
            .map_or(0.0, ConstraintResiduals::violation);
        let witness =
            ObservationWitness::new(sample.point, Some(sample.value), feasible, Some(violation))?;
        (Some(witness), sample.constraints)
    } else {
        (None, None)
    };
    let evidence = witness
        .as_ref()
        .map_or(QualificationEvidence::BudgetDenied, |w| {
            QualificationEvidence::Known(w.feasible)
        });
    let qualified = qualify_result(
        status,
        status == OptimizationStatus::Optimal,
        evidence,
        ledger.exhausted(),
    );
    Ok(DividingRectanglesResult {
        objective_value: witness.as_ref().and_then(|row| row.objective_value),
        constraint_violation: witness.as_ref().and_then(|row| row.constraint_violation),
        point: witness.map_or_else(|| center.clone(), |row| row.point),
        initial_point: center,
        initial_objective_value,
        final_constraints,
        rectangle_count: partition.len(),
        lower_bound,
        gap,
        status: qualified.status,
        solver_status: qualified.solver_status,
        success: qualified.success,
        feasible: qualified.feasible,
        message: message.into(),
        n_iterations,
        counts: ledger.counts(),
        elapsed_seconds: start.elapsed().as_secs_f64(),
        history: history.into(),
    })
}
