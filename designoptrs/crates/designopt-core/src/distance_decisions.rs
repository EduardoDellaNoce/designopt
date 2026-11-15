//! Fast bounded matrix estimates with stable refinement for competitive nearest-distance decisions.
//!
//! A batch retains one checked distance per pair. Extra roundoff refinement is an
//! internal arithmetic step, not another proposal or another pair in public work counts.
//!
//! The admitted domain has normal nonzero squared differences and no overflow.
//! The comparison margin assumes each library hypot has relative error at most
//! 256 machine epsilons and returns positive zero for two zeros. This is a coarse
//! platform assumption, not a documented universal Rust ULP guarantee. A fold of
//! d hypot calls then has relative error bounded by `(1+256*epsilon)^d-1`.
//! The estimate retains the same coordinate subtractions and square-root scales.
//! Its positive sum and square root add much less error. The margin also covers squaring and
//! the rounded comparison. Competitive and tied pairs use the scalar result.
//!
//! Larger ordinary decision batches use four independent pair lanes. Standardized
//! estimates multiply differences by cached reciprocals of the same original
//! square-root scales. This adds at most three basic-operation rounding units
//! relative to division. The deliberately coarse comparison margin includes it.
//! These estimates remain private. Returned winning distances still use division
//! and the original scalar norm. Public pairwise values do not change here.

use super::{
    DistanceMetric, DistanceWorkspace, PreparedDistanceMetric, domain_standardized_sum,
    domain_unscaled_sum, pairwise_distances, pairwise_distances_stable, whole_input_norm_domain,
};
use crate::Result;
use crate::parallel::WorkerCount;
use ndarray::{Array2, ArrayView2, Axis, Slice};

/// Checked pair values and a conservative ordinary-norm comparison margin.
/// Exact batches keep their original arithmetic. Guarded batches refine only competitive entries.
pub(crate) struct DecisionDistances<'a> {
    values: Array2<f64>,
    relative_guard: f64,
    first: ArrayView2<'a, f64>,
    second: ArrayView2<'a, f64>,
    metric: &'a PreparedDistanceMetric,
}

impl<'a> DecisionDistances<'a> {
    /// Construct a finite pairwise matrix for two finite, equally wide point groups.
    /// The prepared metric owns their fixed geometry. Unsafe layouts, ranges, or metrics retain the stable path.
    /// Return checked row-major pair values, or the original matrix-domain or numerical error.
    /// Ordinary norms use a deliberately conservative relative margin for comparison, under usual library roundoff.
    /// This margin exceeds the squared-sum error bound and refines rounding-sensitive ties with scalar arithmetic.
    pub(crate) fn new(
        first: ArrayView2<'a, f64>,
        second: ArrayView2<'a, f64>,
        metric: &'a PreparedDistanceMetric,
    ) -> Result<Self> {
        if let Some(matrix) =
            super::matrices::try_fast_matrix(first, second, metric, WorkerCount::ONE)
        {
            let matrix = matrix?;
            let relative_guard = match matrix.roundoff {
                super::matrices::MatrixRoundoff::Exact => 0.0,
                super::matrices::MatrixRoundoff::GuardedNorm { relative } => {
                    // Use the same coarse library assumption as the norm-only path.
                    relative.max((1024.0 * f64::EPSILON) * (metric.dimension as f64 + 1.0))
                }
            };
            return Ok(Self {
                values: matrix.values,
                relative_guard,
                first,
                second,
                metric,
            });
        }
        let ordinary_norm = metric.dimension > 0
            && first.ncols() == metric.dimension
            && second.ncols() == metric.dimension
            && first.is_standard_layout()
            && second.is_standard_layout()
            && matches!(
                metric.metric,
                DistanceMetric::Euclidean
                    | DistanceMetric::SquaredEuclidean
                    | DistanceMetric::StandardizedEuclidean { .. }
            )
            && whole_input_norm_domain(first, second, metric);
        if ordinary_norm {
            Ok(Self {
                values: if second.nrows() >= 4 {
                    ordinary_norm_estimates(first, second, metric)
                } else {
                    pairwise_distances(first, second, metric)?
                },
                relative_guard: (1024.0 * f64::EPSILON) * (metric.dimension as f64 + 1.0),
                first,
                second,
                metric,
            })
        } else {
            Ok(Self {
                values: pairwise_distances_stable(first, second, metric, WorkerCount::ONE)?,
                relative_guard: 0.0,
                first,
                second,
                metric,
            })
        }
    }

    /// Return the number of checked logical pairs represented by this matrix.
    pub(crate) fn len(&self) -> usize {
        self.values.len()
    }

    /// Find the minimum estimate in each nonempty matrix row and column.
    /// Return None for exact or empty matrices, which need no rounding refinement.
    /// Guarded matrices return two finite vectors with linear row-plus-column storage.
    pub(crate) fn estimated_minima(&self) -> Option<(Vec<f64>, Vec<f64>)> {
        if self.relative_guard == 0.0 || self.values.is_empty() {
            return None;
        }
        let mut rows = vec![f64::INFINITY; self.values.nrows()];
        let mut columns = vec![f64::INFINITY; self.values.ncols()];
        for (minimum, values) in rows.iter_mut().zip(
            self.values
                .as_slice()
                .expect("contiguous decision matrix")
                .chunks_exact(columns.len()),
        ) {
            for (column, value) in columns.iter_mut().zip(values) {
                *minimum = minimum.min(*value);
                *column = column.min(*value);
            }
        }
        Some((rows, columns))
    }

    /// Refine a pair only if it can minimize its matrix row or column.
    /// `minimum` is the larger of those two minimum estimates from `estimated_minima`.
    /// Return None for a provably ineligible estimate, or its stable scalar distance.
    /// All true scalar minimizers remain eligible, including exact and near ties.
    ///
    /// If estimate e has scalar distance d, the admitted bound is |e-d| <= g*e.
    /// Let m be the minimum estimate of a row. A true scalar minimizer satisfies
    /// e*(1-g) <= m*(1+g), hence e-m <= 2*g*e. Four times g also covers
    /// rounded subtraction and comparison. Use the larger row/column minimum
    /// to keep every pair that can minimize either group. Original row-major
    /// strict improvements then retain the original first-index tie decisions.
    #[inline]
    pub(crate) fn competitive_to_minima(
        &self,
        row: usize,
        column: usize,
        minimum: f64,
        workspace: &mut DistanceWorkspace,
    ) -> Result<Option<f64>> {
        let estimate = self.values[(row, column)];
        if estimate > minimum && estimate - minimum > (4.0 * self.relative_guard) * estimate {
            return Ok(None);
        }
        self.metric
            .distance_prevalidated(self.first.row(row), self.second.row(column), workspace)
            .map(Some)
    }

    /// Return an exact candidate only when it can improve or tie a finite incumbent.
    /// Inputs identify one matrix entry. Original arrays and metric remain borrowed from `new`.
    /// Positive infinity denotes an absent incumbent. Workspace belongs to this same fixed metric.
    /// Return None for a clearly larger ordinary estimate; otherwise return its stable scalar distance.
    /// Exact zero is unchanged in the admitted domain. Exact matrix kernels already contain stable scalar results.
    #[inline]
    pub(crate) fn competitive(
        &self,
        row: usize,
        column: usize,
        incumbent: f64,
        workspace: &mut DistanceWorkspace,
    ) -> Result<Option<f64>> {
        let estimate = self.values[(row, column)];
        if self.relative_guard == 0.0 || estimate == 0.0 {
            return Ok(Some(estimate));
        }
        if estimate > incumbent
            && estimate - incumbent > self.relative_guard * estimate.max(incumbent)
        {
            return Ok(None);
        }
        self.metric
            .distance_prevalidated(self.first.row(row), self.second.row(column), workspace)
            .map(Some)
    }
}

/// Repeated one-column decisions from every row of a fixed point group to one of its own rows.
///
/// Greedy selection compares all rows with each newly chosen row. Construct this once for the group.
/// Each `fill` then gives the same estimates, margin, and refinements as
/// `DecisionDistances::new(points, chosen_row, metric)`, so selections and distances do not change.
/// For ordinary norms, the whole-group range proof runs once, not once per chosen row.
/// The proof for the group also covers each of its rows. The estimates are written into one reused buffer.
/// Other metrics or inputs outside the proven range keep a new `DecisionDistances` for each chosen row.
pub(crate) struct ColumnDecisions<'a> {
    points: ArrayView2<'a, f64>,
    metric: &'a PreparedDistanceMetric,
    standard_deviations: Option<Vec<f64>>,
    domain_norm: bool,
    values: Vec<f64>,
    chosen: usize,
    general: Option<DecisionDistances<'a>>,
}

impl<'a> ColumnDecisions<'a> {
    /// Prepare decisions for finite rows that match the prepared metric width.
    /// The rows must already be validated as finite with this metric's dimension.
    pub(crate) fn new(points: ArrayView2<'a, f64>, metric: &'a PreparedDistanceMetric) -> Self {
        let domain_norm = metric.dimension > 0
            && points.ncols() == metric.dimension
            && points.is_standard_layout()
            && matches!(
                metric.metric,
                DistanceMetric::Euclidean
                    | DistanceMetric::SquaredEuclidean
                    | DistanceMetric::StandardizedEuclidean { .. }
            )
            && whole_input_norm_domain(
                points,
                points.slice_axis(Axis(0), Slice::from(0..0)),
                metric,
            );
        Self {
            points,
            metric,
            standard_deviations: metric
                .standard_deviations
                .as_ref()
                .map(|scales| scales.to_vec()),
            domain_norm,
            values: Vec::new(),
            chosen: 0,
            general: None,
        }
    }

    /// Compute the decision estimates from every row to row `chosen`.
    /// Return the numerical error of the general matrix path when it fails.
    pub(crate) fn fill(&mut self, chosen: usize) -> Result<()> {
        self.chosen = chosen;
        if !self.domain_norm {
            let selected = self
                .points
                .slice_axis_move(Axis(0), Slice::from(chosen..chosen + 1));
            self.general = Some(DecisionDistances::new(self.points, selected, self.metric)?);
            return Ok(());
        }
        let width = self.metric.dimension;
        let values = self.points.to_slice().expect("proven standard layout");
        let selected = &values[chosen * width..(chosen + 1) * width];
        let squared = matches!(self.metric.metric, DistanceMetric::SquaredEuclidean);
        self.values.clear();
        // The same per-pair arithmetic as the whole-input kernel of `pairwise_distances`.
        for point in values.chunks_exact(width) {
            self.values.push(match &self.standard_deviations {
                Some(scales) => domain_standardized_sum(point, selected, scales).sqrt(),
                None => {
                    let sum = domain_unscaled_sum(point, selected);
                    if squared { sum } else { sum.sqrt() }
                }
            });
        }
        Ok(())
    }

    /// Return an exact candidate distance from `row` to the chosen row when it can improve or tie `incumbent`.
    /// This is `DecisionDistances::competitive` for the matrix of the last `fill`.
    #[inline]
    pub(crate) fn competitive(
        &self,
        row: usize,
        incumbent: f64,
        workspace: &mut DistanceWorkspace,
    ) -> Result<Option<f64>> {
        if let Some(general) = &self.general {
            return general.competitive(row, 0, incumbent, workspace);
        }
        let estimate = self.values[row];
        let relative_guard = (1024.0 * f64::EPSILON) * (self.metric.dimension as f64 + 1.0);
        if estimate == 0.0 {
            return Ok(Some(estimate));
        }
        if estimate > incumbent && estimate - incumbent > relative_guard * estimate.max(incumbent) {
            return Ok(None);
        }
        self.metric
            .distance_prevalidated(
                self.points.row(row),
                self.points.row(self.chosen),
                workspace,
            )
            .map(Some)
    }
}

/// Estimate normal-range norms for four independent pairs at a time.
/// Inputs passed the whole-input range proof and contain equally wide contiguous rows.
/// Return ordinary distance units in a standard-layout matrix. No scalar decision is made here.
/// Standardized coordinates use reciprocals of the original cached square roots.
/// Their extra rounding fits the coarse `1024*epsilon*(dimension+1)` comparison margin.
/// Squaring, summation, and the final square root are finite. Nonzero squares remain normal.
/// Independent lanes keep each pair's coordinate order; padding rows are never returned.
/// Extra storage is four-lane packed second coordinates and one multiplier per coordinate.
fn ordinary_norm_estimates(
    first: ArrayView2<'_, f64>,
    second: ArrayView2<'_, f64>,
    metric: &PreparedDistanceMetric,
) -> Array2<f64> {
    let width = metric.dimension;
    let mut output = Array2::zeros((first.nrows(), second.nrows()));
    if output.is_empty() {
        return output;
    }
    let multipliers: Vec<f64> = if let Some(scales) = &metric.standard_deviations {
        scales.iter().map(|scale| 1.0 / scale).collect()
    } else {
        vec![1.0; width]
    };
    let mut packed = vec![[0.0_f64; 4]; second.nrows().div_ceil(4) * width];
    for (row, point) in second
        .as_slice()
        .expect("admitted second layout")
        .chunks_exact(width)
        .enumerate()
    {
        for (value, lanes) in point
            .iter()
            .zip(&mut packed[(row / 4) * width..(row / 4 + 1) * width])
        {
            lanes[row & 3] = *value;
        }
    }
    let squared = matches!(metric.metric, DistanceMetric::SquaredEuclidean);
    for (point, row) in first
        .as_slice()
        .expect("admitted first layout")
        .chunks_exact(width)
        .zip(
            output
                .as_slice_mut()
                .expect("contiguous estimate output")
                .chunks_exact_mut(second.nrows()),
        )
    {
        for (tile, values) in packed.chunks_exact(width).zip(row.chunks_mut(4)) {
            let mut sums = [0.0_f64; 4];
            for ((left, reciprocal), right) in point.iter().zip(&multipliers).zip(tile) {
                let a = (left - right[0]) * reciprocal;
                let b = (left - right[1]) * reciprocal;
                let c = (left - right[2]) * reciprocal;
                let d = (left - right[3]) * reciprocal;
                sums[0] += a * a;
                sums[1] += b * b;
                sums[2] += c * c;
                sums[3] += d * d;
            }
            for (lane, value) in values.iter_mut().enumerate() {
                *value = if squared {
                    sums[lane]
                } else {
                    sums[lane].sqrt()
                };
            }
        }
    }
    output
}
