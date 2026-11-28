//! Exact vertices, facets, and measure of a planar region or of one fixed-coordinate slice of it.
//!
//! Behavior: `PlanarRegion::convex_hull_evidence` fixes the coordinates that `PlanarHullOptions::fixed_variables`
//! names and reconstructs the rest of the region in the free coordinates. It returns the vertices (rows in the free
//! physical coordinates), the facets (rows of indices into the vertices), and the measure in the free coordinates.
//! An empty slice is complete with no vertex and measure zero. A slice of lower dimension than its free coordinates
//! (a segment in a plane, for example) returns its vertices, no facet, and measure zero. A feasible slice with every
//! coordinate fixed is one point with zero coordinates and measure one, the counting measure of a point.
//! A work cap or unavailable arithmetic gives no arrays and an explicit status. Invalid inputs return `InvalidInput`.
//!
//! Theory: in the unit coordinates `u` of the membership envelope, each cut is the half-space `c · u >= t`, and the
//! slice is the bounded polytope of these half-spaces and the unit box. At a vertex of a polytope in `a` active
//! coordinates, `a` independent boundary planes meet. So the method solves every choice of `a` rows of the plane
//! matrix and keeps the solutions that satisfy every row. This is vertex enumeration. The hull of the vertices is
//! the polytope, because a bounded convex polytope is the convex hull of its vertices. The work is the binomial
//! count of plane choices, so `maximum_candidates` caps it before any solve. The native incremental hull of
//! `ConvexHullRegion` gives the facets and the volume, so facet triangulations can differ from DesignOptPy, which
//! uses Qhull; the vertex set and the measure agree.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{PlanarRegion, combination_count, next_combination};
use crate::base::{check_work, unavailable};
use crate::{
    CandidateRegion, ConvexHullRegion, GeometryStatus, GeometryWorkPolicy, RegionError,
    RegionResult,
};
use designopt_core::DesignBox;
use nalgebra::{DMatrix, DVector};
use ndarray::{Array1, Array2};
use serde::Serialize;
use std::cmp::Ordering;
use std::collections::HashMap;

/// Inputs of `PlanarRegion::convex_hull_evidence`.
#[derive(Debug, Clone, Serialize)]
pub struct PlanarHullOptions {
    /// Nonnegative dimensionless plane tolerance in unit-envelope coordinates. Default `1e-9`.
    /// A solved point is kept when every cut accepts it within this tolerance. The unit-box faces use a separate
    /// allowance of `10 * eps`.
    pub tolerance: f64,
    /// One value per design coordinate; NaN marks a free coordinate. `None` keeps every coordinate free.
    /// A fixed value must lie inside the domain `bounds`. Default `None`.
    pub fixed_variables: Option<Array1<f64>>,
    /// Cap on the plane choices examined, `binomial(rows, active)`. Default `Some(1_000_000)`, the default
    /// `GeometryWorkPolicy::maximum_combinations`. `None` disables the cap. `Some(0)` is an input error.
    pub maximum_candidates: Option<usize>,
}

impl Default for PlanarHullOptions {
    /// Plane tolerance `1e-9`, every coordinate free, and at most one million plane choices.
    fn default() -> Self {
        Self {
            tolerance: 1e-9,
            fixed_variables: None,
            maximum_candidates: Some(1_000_000),
        }
    }
}

/// Completion status of a planar slice reconstruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum PlanarHullStatus {
    /// The reconstruction completed. An empty slice is also complete.
    Complete,
    /// The region has neither evidence nor an explicit envelope, so it defines no geometry.
    Undefined,
    /// The plane choices exceed `maximum_candidates`, or the hull of the vertices exceeds its facet cap.
    WorkLimit,
    /// A normalized cut, a plane intersection, or the hull arithmetic is outside the reliable floating-point range.
    ArithmeticUnavailable,
}

impl PlanarHullStatus {
    /// Return the shared status name: `"complete"`, `"undefined"`, `"work-limit"`, or `"arithmetic-unavailable"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Complete => "complete",
            Self::Undefined => "undefined",
            Self::WorkLimit => "work-limit",
            Self::ArithmeticUnavailable => "arithmetic-unavailable",
        }
    }

    /// Parse a name of `as_str` under the choice-name rule of `designopt_core::choice_names`. Return `None` for any other text.
    pub fn from_name(name: &str) -> Option<Self> {
        match designopt_core::choice!(
            name,
            [
                "complete",
                "undefined",
                "work-limit",
                "arithmetic-unavailable"
            ]
        ) {
            Some("complete") => Some(Self::Complete),
            Some("undefined") => Some(Self::Undefined),
            Some("work-limit") => Some(Self::WorkLimit),
            Some("arithmetic-unavailable") => Some(Self::ArithmeticUnavailable),
            _ => None,
        }
    }
}

/// Reconstructed slice geometry, or the explicit reason why it is unavailable.
#[derive(Debug, Clone, Serialize)]
pub struct PlanarHullEvidence {
    /// Vertices, one row per vertex, in the free physical coordinates, sorted by their unit coordinates.
    /// A row has zero columns when every coordinate is fixed. `None` when the reconstruction did not complete.
    pub vertices: Option<Array2<f64>>,
    /// Facets as rows of zero-based indices into `vertices`: `active` indices per row for a full-dimensional slice,
    /// one index per row (the sorted points) for one active coordinate, and no row for an empty or lower-dimensional
    /// slice. `None` when the reconstruction did not complete.
    pub simplices: Option<Array2<usize>>,
    /// Measure in the free coordinates: volume, area, or length; zero for an empty or lower-dimensional slice;
    /// one for a feasible point with every coordinate fixed. `+inf` when the product of the free envelope widths
    /// exceeds the floating-point range. `None` when the reconstruction did not complete.
    pub measure: Option<f64>,
    /// True when the reconstruction completed within the work and arithmetic limits.
    pub complete: bool,
    /// Completion status. `Complete` exactly when `complete` is true.
    pub status: PlanarHullStatus,
}

impl PlanarHullEvidence {
    /// Return the record of a reconstruction that stopped with `status`: no arrays and no measure.
    fn unavailable(status: PlanarHullStatus) -> Self {
        Self {
            vertices: None,
            simplices: None,
            measure: None,
            complete: false,
            status,
        }
    }

    /// Return the record of a completed reconstruction.
    fn complete(vertices: Array2<f64>, simplices: Array2<usize>, measure: f64) -> Self {
        Self {
            vertices: Some(vertices),
            simplices: Some(simplices),
            measure: Some(measure),
            complete: true,
            status: PlanarHullStatus::Complete,
        }
    }
}

/// Slice geometry of a completed reconstruction: vertices, facets, and measure.
type SliceGeometry = (Array2<f64>, Array2<usize>, f64);

/// Unit-envelope half-spaces `rows[k] · u >= thresholds[k]` of the kept cuts: the rows and the thresholds.
type UnitHalfspaces = (Vec<Vec<f64>>, Vec<f64>);

impl PlanarRegion {
    /// Reconstruct the vertices, facets, and measure of this region, or of one fixed-coordinate slice of it,
    /// and report whether the reconstruction completed.
    ///
    /// Inputs: `options.tolerance` (finite, at least 0), `options.fixed_variables` (one value per coordinate,
    /// NaN for a free coordinate, fixed values inside the domain `bounds`), and `options.maximum_candidates`
    /// (positive, or `None` for no cap).
    ///
    /// Output (`PlanarHullEvidence`):
    /// - A region without evidence and without an explicit envelope (`!measure_is_defined()`) returns status
    ///   `Undefined` before the inputs are validated.
    /// - The slice uses the membership envelope, not the tightened sampling box. Fixed values outside the envelope
    ///   give a complete empty slice with measure 0.
    /// - With no active coordinate (every free coordinate has zero envelope width), the slice is one point; its
    ///   measure is 1 when no coordinate is free (the counting measure of a point) and 0 otherwise.
    /// - One active coordinate gives the sorted points, one facet index per point, and the distance between the
    ///   first and the last point when exactly one coordinate is free (else 0).
    /// - At most `active` vertices, or vertices of affine rank below `active`, give the vertices, no facet, and
    ///   measure 0: a lower-dimensional set has zero measure in its free coordinates.
    /// - Otherwise the hull of the vertices gives the hull vertices, the simplicial facets, and the measure: the unit
    ///   hull volume times the product of the free envelope widths.
    ///
    /// Limits: more than `maximum_candidates` plane choices, or a hull that exceeds the facet cap of the default
    /// `GeometryWorkPolicy`, gives `WorkLimit`. A cut whose normalized form is not finite, a nonfinite solution of a
    /// plane choice of full numerical rank, or a failed hull of the vertices gives `ArithmeticUnavailable`.
    /// Both return no arrays and no measure, with `complete` false.
    ///
    /// Errors: `InvalidInput` for a negative or nonfinite tolerance, `maximum_candidates == Some(0)`, a fixed vector
    /// of the wrong length, or a fixed value outside the domain.
    ///
    /// Algorithm: the cuts become rows `c · u >= t` in unit-envelope coordinates of the active coordinates. A cut
    /// without active coefficients either empties the slice (`t > tolerance * r`, with `r` the projection scale of
    /// the domain) or is dropped. A cut that every unit-box point satisfies is dropped without tolerance. Each other
    /// row is scaled by `max(max|c|, |t|)`. The plane rows are the kept cuts, then `u_j >= 0`, then `u_j <= 1`.
    /// Every choice of `active` rows is solved, in lexicographic order; a choice with two exactly equal or opposite
    /// rows, or with an exactly zero LU pivot, is skipped. A solution is a vertex when it lies in the unit box within
    /// `10 * eps`, every kept cut accepts it within `tolerance`, and its matrix has full numerical rank (more than
    /// `max(rows, cols) * eps` times the largest singular value; the same rule decides the affine rank). The vertices
    /// are clipped to `[0, 1]`, deduplicated exactly, and sorted. The existing `vertices` and `convex_hull` methods
    /// keep their own rules; this method does not change them.
    pub fn convex_hull_evidence(
        &self,
        options: &PlanarHullOptions,
    ) -> RegionResult<PlanarHullEvidence> {
        if !self.measure_is_defined() {
            return Ok(PlanarHullEvidence::unavailable(PlanarHullStatus::Undefined));
        }
        let fixed = self.validated_fixed_variables(options)?;
        match self.slice_geometry(&fixed, options) {
            Ok((vertices, simplices, measure)) => {
                Ok(PlanarHullEvidence::complete(vertices, simplices, measure))
            }
            Err(RegionError::GeometryUnavailable { status, .. }) => {
                Ok(PlanarHullEvidence::unavailable(match status {
                    GeometryStatus::WorkLimit => PlanarHullStatus::WorkLimit,
                    // A native hull that reports another failure, such as `Degenerate` after the rank test of the
                    // enumeration accepted the vertices, disagrees only at rounding level: arithmetic is unavailable.
                    _ => PlanarHullStatus::ArithmeticUnavailable,
                }))
            }
            Err(error) => Err(error),
        }
    }

    /// Validate the options of `convex_hull_evidence` in the order tolerance, candidate cap, fixed length,
    /// fixed range. Return the fixed vector, with NaN for every free coordinate.
    fn validated_fixed_variables(&self, options: &PlanarHullOptions) -> RegionResult<Array1<f64>> {
        if !options.tolerance.is_finite() || options.tolerance < 0.0 {
            return Err(RegionError::InvalidInput(
                "tolerance must be finite and nonnegative".into(),
            ));
        }
        if options.maximum_candidates == Some(0) {
            return Err(RegionError::InvalidInput(
                "maximum_candidates must be positive".into(),
            ));
        }
        let dimension = self.bounds.dimension();
        let fixed = options
            .fixed_variables
            .clone()
            .unwrap_or_else(|| Array1::from_elem(dimension, f64::NAN));
        if fixed.len() != dimension {
            return Err(RegionError::InvalidInput(
                "fixed_variables must contain one value per design variable".into(),
            ));
        }
        // NaN marks a free coordinate. Every other value, infinities included, must lie inside the domain.
        if (0..dimension).any(|j| {
            !fixed[j].is_nan()
                && (fixed[j] < self.bounds.lower()[j] || fixed[j] > self.bounds.upper()[j])
        }) {
            return Err(RegionError::InvalidInput(
                "fixed variables must lie inside candidate-region bounds".into(),
            ));
        }
        Ok(fixed)
    }

    /// Reconstruct the slice for validated inputs (steps 3 to 12 of `convex_hull_evidence`).
    ///
    /// Output: the vertices, the facets, and the measure. A work cap or unavailable arithmetic returns
    /// `RegionError::GeometryUnavailable` with its status.
    fn slice_geometry(
        &self,
        fixed: &Array1<f64>,
        options: &PlanarHullOptions,
    ) -> RegionResult<SliceGeometry> {
        let dimension = self.bounds.dimension();
        let envelope = &self.envelope;
        let is_fixed: Vec<bool> = fixed.iter().map(|value| !value.is_nan()).collect();
        let free: Vec<usize> = (0..dimension).filter(|&j| !is_fixed[j]).collect();
        let empty = || {
            (
                Array2::zeros((0, free.len())),
                Array2::zeros((0, free.len())),
                0.0,
            )
        };
        if (0..dimension).any(|j| {
            is_fixed[j] && (fixed[j] < envelope.lower()[j] || fixed[j] > envelope.upper()[j])
        }) {
            return Ok(empty());
        }
        let mut origin = envelope.lower().clone();
        for j in 0..dimension {
            if is_fixed[j] {
                origin[j] = fixed[j];
            }
        }
        let active: Vec<usize> = (0..dimension)
            .filter(|&j| !is_fixed[j] && envelope.lower()[j] < envelope.upper()[j])
            .collect();
        let Some((rows, thresholds)) = self.unit_halfspaces(&origin, &active, options.tolerance)?
        else {
            return Ok(empty());
        };
        if active.is_empty() {
            let point = Array2::from_shape_fn((1, free.len()), |(_, k)| origin[free[k]]);
            let measure = if free.is_empty() { 1.0 } else { 0.0 };
            return Ok((point, Array2::zeros((0, free.len())), measure));
        }
        let unit = slice_vertices(&rows, &thresholds, active.len(), options)?;
        if unit.is_empty() {
            return Ok(empty());
        }
        // Map the unit vertices to physical coordinates: active coordinates from the envelope, fixed coordinates
        // from their values, and zero-width free coordinates at their envelope value.
        let mut full_unit = Array2::zeros((unit.len(), dimension));
        for (i, row) in unit.iter().enumerate() {
            for (k, &j) in active.iter().enumerate() {
                full_unit[[i, j]] = row[k];
            }
        }
        let physical = envelope.interpolate(full_unit.view())?;
        let points =
            Array2::from_shape_fn((unit.len(), free.len()), |(i, k)| physical[[i, free[k]]]);
        let free_widths: Vec<f64> = free
            .iter()
            .map(|&j| envelope.upper()[j] - envelope.lower()[j])
            .collect();
        if active.len() == 1 {
            // The rows are sorted by their one unit coordinate.
            let facets = Array2::from_shape_fn((unit.len(), 1), |(i, _)| i);
            let length = if free.len() == 1 {
                points[[unit.len() - 1, 0]] - points[[0, 0]]
            } else {
                0.0
            };
            return Ok((points, facets, length));
        }
        let unit_matrix = Array2::from_shape_fn((unit.len(), active.len()), |(i, k)| unit[i][k]);
        let offsets = DMatrix::from_fn(unit.len(), active.len(), |i, k| {
            unit_matrix[[i, k]] - unit_matrix[[0, k]]
        });
        if unit.len() <= active.len() || numerical_rank(&offsets) < active.len() {
            return Ok((points, Array2::zeros((0, free.len())), 0.0));
        }
        let (used, facets, unit_volume) = unit_hull(&unit_matrix, &unit)?;
        let hull_points =
            Array2::from_shape_fn((used.len(), free.len()), |(i, k)| points[[used[i], k]]);
        // The product of the free widths is `+inf` beyond the floating-point range, as the record documents.
        // A zero width gives zero first, so an overflowing partial product cannot meet it as `inf * 0`.
        let free_measure = if free_widths.contains(&0.0) {
            0.0
        } else {
            free_widths.iter().product::<f64>()
        };
        Ok((hull_points, facets, unit_volume * free_measure))
    }

    /// Reduce the cuts to unit-envelope rows `c · u >= t` in the active coordinates (step 5).
    ///
    /// Inputs: `origin` (envelope lower bounds with the fixed values), the active coordinates, and the plane
    /// tolerance. Output: `Some((rows, thresholds))`, each row scaled by `max(max|c|, |t|)`, or `None` when a cut
    /// without active coefficients excludes the whole slice (`t > tolerance * r`). A cut without active coefficients
    /// that holds is dropped; a cut that every unit-box point satisfies (`sum(min(c, 0)) >= t`) is dropped without
    /// tolerance. Errors: a nonfinite coefficient, threshold, or reference scale gives `ArithmeticUnavailable`.
    fn unit_halfspaces(
        &self,
        origin: &Array1<f64>,
        active: &[usize],
        tolerance: f64,
    ) -> RegionResult<Option<UnitHalfspaces>> {
        let widths = self.envelope.lengths();
        let reference_widths = self.bounds.lengths();
        let mut rows = Vec::new();
        let mut thresholds = Vec::new();
        for cut in &self.cuts {
            let direction = cut.scaled_direction();
            let coefficients: Vec<f64> = active.iter().map(|&j| widths[j] * direction[j]).collect();
            let threshold = (0..direction.len())
                .map(|j| (cut.anchor[j] - origin[j]) * direction[j])
                .sum::<f64>();
            let reference = (0..direction.len())
                .map(|j| (reference_widths[j] * direction[j]).abs())
                .sum::<f64>();
            if coefficients.iter().any(|value| !value.is_finite())
                || !threshold.is_finite()
                || !reference.is_finite()
            {
                return Err(unavailable(
                    GeometryStatus::ArithmeticUnavailable,
                    "planar normalization is outside the floating-point range",
                ));
            }
            if coefficients.iter().all(|value| *value == 0.0) {
                if threshold > tolerance * reference {
                    return Ok(None);
                }
                continue;
            }
            // The smallest projection over the unit box is the sum of the negative coefficients.
            // This proof has no tolerance: a dropped cut cannot exclude any box point.
            if coefficients.iter().map(|value| value.min(0.0)).sum::<f64>() >= threshold {
                continue;
            }
            let scale = coefficients
                .iter()
                .fold(0.0_f64, |largest, value| largest.max(value.abs()))
                .max(threshold.abs());
            rows.push(coefficients.iter().map(|value| value / scale).collect());
            thresholds.push(threshold / scale);
        }
        Ok(Some((rows, thresholds)))
    }
}

/// Enumerate the unit vertices of the rows `c · u >= t` and the unit box in `active` coordinates (steps 7 to 9).
///
/// Inputs: the scaled cut rows and thresholds, the active count (at least one), and the options (plane tolerance
/// and candidate cap). Output: the unique vertices clipped to `[0, 1]`, sorted lexicographically.
/// Errors: `WorkLimit` above the candidate cap; `ArithmeticUnavailable` for a nonfinite solution of a plane choice
/// of full numerical rank.
fn slice_vertices(
    rows: &[Vec<f64>],
    thresholds: &[f64],
    active: usize,
    options: &PlanarHullOptions,
) -> RegionResult<Vec<Vec<f64>>> {
    let mut matrix = rows.to_vec();
    let mut rhs = thresholds.to_vec();
    for (bound, value) in [(1.0, 0.0), (-1.0, -1.0)] {
        for j in 0..active {
            let mut row = vec![0.0; active];
            row[j] = bound;
            matrix.push(row);
            rhs.push(value);
        }
    }
    let count = combination_count(matrix.len(), active)?;
    check_work(
        count,
        options.maximum_candidates,
        "planar slice plane choices",
    )?;
    // A vertex on a box face can round just outside [0, 1]; this allowance keeps it.
    let bound_tolerance = 10.0 * f64::EPSILON;
    let groups = exact_dependence_groups(&matrix);
    let mut vertices: Vec<Vec<f64>> = Vec::new();
    let mut indices: Vec<usize> = (0..active).collect();
    loop {
        let dependent =
            (0..active).any(|i| (0..i).any(|k| groups[indices[i]] == groups[indices[k]]));
        if !dependent {
            let equality = DMatrix::from_fn(active, active, |i, k| matrix[indices[i]][k]);
            let lu = equality.clone().lu();
            // An exactly zero pivot has no unique solution. Near dependence is tested below.
            if lu.is_invertible() {
                let right = DVector::from_iterator(active, indices.iter().map(|&i| rhs[i]));
                let point: Vec<f64> = lu
                    .solve(&right)
                    .map(|solution| solution.iter().copied().collect())
                    .unwrap_or_else(|| vec![f64::NAN; active]);
                if point.iter().any(|value| !value.is_finite()) {
                    // Near-dependent planes can meet beyond the floating-point range. A matrix of full numerical
                    // rank then fixes a vertex that cannot be represented, which must not disappear silently.
                    if numerical_rank(&equality) == active {
                        return Err(unavailable(
                            GeometryStatus::ArithmeticUnavailable,
                            "planar intersection arithmetic is unavailable",
                        ));
                    }
                } else {
                    let inside_box = point
                        .iter()
                        .all(|&value| value >= -bound_tolerance && value <= 1.0 + bound_tolerance);
                    let accepted = inside_box
                        && rows.iter().zip(thresholds).all(|(row, &threshold)| {
                            row.iter().zip(&point).map(|(a, b)| a * b).sum::<f64>()
                                >= threshold - options.tolerance
                        });
                    if accepted && numerical_rank(&equality) == active {
                        // Adding zero turns a clipped -0.0 into +0.0, so equal vertices compare equal bit for bit.
                        vertices.push(
                            point
                                .iter()
                                .map(|value| value.clamp(0.0, 1.0) + 0.0)
                                .collect(),
                        );
                    }
                }
            }
        }
        if !next_combination(&mut indices, matrix.len()) {
            break;
        }
    }
    vertices.sort_by(|first, second| compare_rows(first, second));
    vertices.dedup();
    Ok(vertices)
}

/// Fit the hull of full-rank unit vertices with the native incremental hull (step 12).
///
/// Inputs: the unit vertices as a matrix and as sorted rows (the same values). Output: the sorted positions of the
/// hull vertices among the rows, the facets as rows of indices into those positions, and the unit hull volume.
/// Errors: every failure of the native fit or of its volume is `RegionError::GeometryUnavailable`; its status is
/// `WorkLimit` for the facet cap of the default `GeometryWorkPolicy`.
fn unit_hull(
    unit_matrix: &Array2<f64>,
    unit: &[Vec<f64>],
) -> RegionResult<(Vec<usize>, Array2<usize>, f64)> {
    let active = unit_matrix.ncols();
    let unit_box = DesignBox::new(Array1::zeros(active), Array1::ones(active))?;
    let policy = GeometryWorkPolicy::default();
    let hull = ConvexHullRegion::fit(
        unit_box,
        unit_matrix.view(),
        Array1::from_elem(unit.len(), true).view(),
        &policy,
    )?;
    let volume = hull.exact_measure(&policy)?.ok_or_else(|| {
        unavailable(
            GeometryStatus::ArithmeticUnavailable,
            "the unit slice hull has no volume",
        )
    })?;
    // Each hull vertex is a copy of one sorted unit row, so a binary search finds its position.
    let positions: Vec<usize> = hull
        .vertices()
        .rows()
        .into_iter()
        .map(|vertex| {
            let vertex: Vec<f64> = vertex.to_vec();
            unit.binary_search_by(|row| compare_rows(row, &vertex))
                .map_err(|_| {
                    unavailable(
                        GeometryStatus::HullConsistency,
                        "a slice hull vertex is not an enumerated vertex",
                    )
                })
        })
        .collect::<RegionResult<_>>()?;
    let mut used = positions.clone();
    used.sort_unstable();
    used.dedup();
    let rank: HashMap<usize, usize> = used
        .iter()
        .enumerate()
        .map(|(index, &position)| (position, index))
        .collect();
    let facets = Array2::from_shape_fn((hull.facets().len(), active), |(f, k)| {
        rank[&positions[hull.facets()[f].vertices[k]]]
    });
    Ok((used, facets, volume))
}

/// Return the group of each plane row: two rows share a group exactly when one equals the other or its
/// negation, bit for bit, with signed zeros equal.
///
/// A row is scaled by the sign of its first nonzero entry; the bits of the result, with `-0.0` turned into `+0.0`,
/// are its key. Two rows of one group are linearly dependent in exact arithmetic, so a plane choice that holds both
/// has no unique intersection point.
fn exact_dependence_groups(matrix: &[Vec<f64>]) -> Vec<usize> {
    let mut keys: HashMap<Vec<u64>, usize> = HashMap::new();
    matrix
        .iter()
        .map(|row| {
            let negate = row
                .iter()
                .find(|value| **value != 0.0)
                .is_some_and(|value| *value < 0.0);
            let key: Vec<u64> = row
                .iter()
                .map(|&value| ((if negate { -value } else { value }) + 0.0).to_bits())
                .collect();
            let next = keys.len();
            *keys.entry(key).or_insert(next)
        })
        .collect()
}

/// Return the numerical rank of a finite matrix: the count of singular values above
/// `max(rows, cols) * eps * largest singular value` (the NumPy `matrix_rank` rule). An empty matrix has rank zero.
fn numerical_rank(matrix: &DMatrix<f64>) -> usize {
    let (rows, cols) = matrix.shape();
    if rows == 0 || cols == 0 {
        return 0;
    }
    let singular = matrix.clone().svd(false, false).singular_values;
    let largest = singular
        .iter()
        .fold(0.0_f64, |value, &entry| value.max(entry));
    let threshold = rows.max(cols) as f64 * f64::EPSILON * largest;
    singular.iter().filter(|&&value| value > threshold).count()
}

/// Order two finite rows of equal length lexicographically by their values.
fn compare_rows(first: &[f64], second: &[f64]) -> Ordering {
    first
        .iter()
        .zip(second)
        .map(|(a, b)| a.total_cmp(b))
        .find(|order| *order != Ordering::Equal)
        .unwrap_or(Ordering::Equal)
}
