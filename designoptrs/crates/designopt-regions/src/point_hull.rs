//! Convex hulls of point matrices without a design domain.
//!
//! Behavior: these functions take a plain point matrix with one point per row. They need no `DesignBox`,
//! no labels, and no region object, so a caller can build, inspect, and query a hull directly.
//! [`compute_convex_hull`] returns the facets of the hull and its measure. [`find_facet_reference_point_normal`]
//! returns a reference point and a unit normal for caller-supplied facets. [`find_convex_hull_facet_normal_inside`]
//! combines both, turns every normal into the hull, and returns the facet offsets that keep every input point inside.
//! [`is_in_convex_hull_with_facet_normal`] classifies query points against such facets.
//! [`is_in_convex_hull_linear_programming`] classifies query points with one linear program per query instead,
//! which also works for point sets of lower dimension, such as a segment in three coordinates.
//! `ConvexHullRegion` keeps the stateful, domain-bound form of the same hull.
//!
//! Theory: a facet is one flat boundary piece of the hull, here a simplex of `d` input rows in `d` coordinates.
//! Each facet lies in a plane with a unit normal `n` and a reference point `p` on the plane. The inward half-space
//! of the facet is the set of points `q` with `(q - p) . n >= 0` for the inward normal. A convex hull is the
//! intersection of the inward half-spaces of all its facets, so a point is inside when it passes every facet.
//! The affine rank of a point set is the dimension of the smallest affine subspace (point, line, plane, ...) that
//! contains it. Facets exist only when the affine rank equals the coordinate count `d`. A point set of lower rank
//! has zero measure and no facets, but the linear-programming test still decides membership: a point lies in the
//! hull exactly when it is a convex combination of the hull points, that is, when nonnegative weights that sum
//! to one reproduce it (barycentric weights). Rounding moves computed planes slightly. The facet tests therefore
//! form each projection `(q - p) . n` with a fixed-order projection: the coordinate products are added one
//! coordinate at a time, from zero, in coordinate order. A row then gets the same rounded projection in every
//! call and every batch, so the offsets that place a plane at an input point keep that point inside later.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::base::{
    check_work, linear_program_iteration_limit, projection_rounding_factor,
    sorted_unique_last_rows, unavailable,
};
use crate::hull::{NativeHull, native_hull, physical_measure};
use crate::{
    GeometryStatus, GeometryWorkPolicy, RegionClassification, RegionError, RegionResult,
    RegionScoringOptions,
};
use designopt_core::DeficitScore;
use designopt_point::OptimizationStatus;
use designopt_point::programming::{
    LinearConstraints, LinearProgram, PivotRule, ProgramBounds, SimplexOptions,
    solve_linear_program,
};
use nalgebra::DMatrix;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis, Slice};
use serde::{Deserialize, Serialize};
use std::time::Instant;

/// Choice of the point that represents each facet. The shared option values are `"center"` and `"vertex"`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FacePointPreference {
    /// The facet center, the mean of its `d` vertices, computed as `sum(v / d)`. This is the default.
    #[default]
    Center,
    /// The first indexed vertex of the facet.
    Vertex,
}

impl FacePointPreference {
    /// Return the shared option value of this choice: `"center"` or `"vertex"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Center => "center",
            Self::Vertex => "vertex",
        }
    }

    /// Return the choice that a name selects under the choice-name rule of `designopt_core::choice_names`, or None.
    pub fn from_name(name: &str) -> Option<Self> {
        match designopt_core::choice!(name, ["center", "vertex"]) {
            Some("center") => Some(Self::Center),
            Some("vertex") => Some(Self::Vertex),
            _ => None,
        }
    }
}

/// Facets and measure of the convex hull of a point matrix.
#[derive(Debug, Clone, Serialize)]
pub struct ConvexHullFacets {
    /// Zero-based input-row indices, one facet per row, `d` indices per facet. One coordinate gives two facets:
    /// the first row of the minimum, then the first row of the maximum. Facet order and the triangulation of a
    /// flat face are otherwise unspecified.
    pub facet_indices: Array2<usize>,
    /// Length, area, volume, or hypervolume in `[0, +inf]`. `+inf` means only that the measure exceeds the
    /// float64 range; the facets stay valid. A positive measure below the float64 range rounds to zero.
    pub measure: f64,
}

/// Reference points and unit normals of supplied facets.
#[derive(Debug, Clone, Serialize)]
pub struct FacetReferences {
    /// One reference point per facet, shape `(n_facets, d)`: the facet center or its first vertex.
    pub reference_points: Array2<f64>,
    /// One unit normal per facet, shape `(n_facets, d)`. Normal signs are arbitrary.
    pub normals: Array2<f64>,
}

/// Hull facets with inward unit normals and the offsets that keep every input point inside.
#[derive(Debug, Clone, Serialize)]
pub struct InwardHullFacets {
    /// Facet reference points, shape `(n_facets, d)`: the facet centers with [`FacePointPreference::Center`],
    /// or the first indexed vertex of each facet, the row `points[facet_indices[f, 0]]`, with
    /// [`FacePointPreference::Vertex`].
    pub facet_points: Array2<f64>,
    /// Inward unit normals, shape `(n_facets, d)`.
    pub inward_normals: Array2<f64>,
    /// Zero-based input-row indices of the facets, as [`ConvexHullFacets::facet_indices`].
    pub facet_indices: Array2<usize>,
    /// Hull measure in `[0, +inf]`, as [`ConvexHullFacets::measure`].
    pub measure: f64,
    /// Nonnegative outward plane shift of each facet in projection units:
    /// `max(0, max over input points x of -((x - p) . n))`. For a valid hull it is at the rounding level.
    pub facet_offsets: Array1<f64>,
}

/// Options of the facet-normal membership test [`is_in_convex_hull_with_facet_normal`].
#[derive(Debug, Clone, Default, Serialize)]
pub struct FacetMembershipOptions {
    /// Finite nonnegative tolerance in projection units. None (default) selects the automatic tolerance:
    /// `K * spacing(max(|q - p| . |n|, |n| . w, tiny))` per query and facet, with `K = max(10, d + 2)` and `w`
    /// the range of `coordinate_range`, or of the facet reference points when that is None.
    pub tolerance: Option<f64>,
    /// One finite nonnegative outward plane shift per facet, in projection units. None (default) shifts no plane.
    /// [`find_convex_hull_facet_normal_inside`] returns offsets that keep every hull point inside.
    pub facet_offset: Option<Array1<f64>>,
    /// One finite nonnegative range per coordinate, the width `w` of the automatic tolerance. None (default)
    /// uses the range `max - min` of the facet reference points. A caller that knows the hull points passes
    /// their range, so the allowance does not depend on which reference points the facets happen to use.
    /// It applies only to the automatic tolerance: supplying it with an explicit `tolerance` is invalid input.
    pub coordinate_range: Option<Array1<f64>>,
    /// Variant score of the deficit matrix. Default: disabled, and the score is the largest deficit of a row.
    /// `enabled` passes the deficits to the shared deficit scorer with `weights` (one per facet, or one scalar)
    /// and the built-in `policy.good` and `policy.bad` scorers. Labels do not change.
    pub scoring: RegionScoringOptions,
    /// Positive maximum number of query rows in one deficit matrix. None (default) processes every row in one
    /// batch. With `scoring.enabled`, consecutive row batches form their own deficit matrices, and the scorer
    /// receives each batch separately, so a custom scorer must score each row from its own deficits. Without
    /// scoring, labels and the largest deficit are folded per row and no deficit matrix is formed, so every
    /// bound holds already. Labels and scores do not depend on the batch size.
    pub membership_batch_size: Option<usize>,
}

impl FacetMembershipOptions {
    /// Check the options that do not depend on the facets.
    ///
    /// Requires a finite nonnegative tolerance, finite nonnegative offsets, and a finite nonnegative coordinate
    /// range when supplied; a coordinate range only without an explicit tolerance; and a positive batch size
    /// when supplied. Every failure is `InvalidInput`. The offset count and the range length are checked against
    /// the facet count and the coordinate count by the membership function, which knows them.
    pub fn validate(&self) -> RegionResult<()> {
        if self
            .tolerance
            .is_some_and(|value| !value.is_finite() || value < 0.0)
        {
            return Err(RegionError::InvalidInput(
                "tolerance must be finite and nonnegative when supplied".into(),
            ));
        }
        if self.facet_offset.as_ref().is_some_and(|offsets| {
            offsets
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0)
        }) {
            return Err(RegionError::InvalidInput(
                "facet_offset must contain one nonnegative finite value per facet".into(),
            ));
        }
        if let Some(range) = &self.coordinate_range {
            if range.iter().any(|value| !value.is_finite() || *value < 0.0) {
                return Err(RegionError::InvalidInput(
                    "coordinate_range must contain one nonnegative finite value per coordinate"
                        .into(),
                ));
            }
            // A range with an explicit tolerance would be ignored, so it is rejected instead.
            if self.tolerance.is_some() {
                return Err(RegionError::InvalidInput(
                    "coordinate_range applies only to the automatic tolerance; omit it with an explicit tolerance"
                        .into(),
                ));
            }
        }
        if self.membership_batch_size == Some(0) {
            return Err(RegionError::InvalidInput(
                "membership_batch_size must be positive when supplied".into(),
            ));
        }
        Ok(())
    }
}

/// Options of the linear-programming membership test [`is_in_convex_hull_linear_programming`].
#[derive(Debug, Clone, Serialize)]
pub struct LinearProgrammingMembershipOptions {
    /// Finite nonnegative feasibility tolerance. Default `1e-9`. The solver uses `max(tolerance, 1e-10)` as its
    /// relative feasibility and optimality tolerance, so queries within it of the hull boundary can go either way.
    pub tolerance: f64,
    /// Solve each program with the hull vertices only. Default false: every hull point is a column.
    ///
    /// True first reduces the points to the facet vertices of [`compute_convex_hull`], which needs points that
    /// span every coordinate. The vertices describe the same convex set with fewer columns, so each program is
    /// smaller. Tradeoff: the solver works on another program, so a query within the feasibility tolerance of the
    /// boundary can change its label, and an inconclusive result (NaN score) can appear or disappear.
    pub hull_vertices_only: bool,
}

impl Default for LinearProgrammingMembershipOptions {
    /// Return the DesignOptPy defaults: tolerance `1e-9` and every hull point as a column.
    fn default() -> Self {
        Self {
            tolerance: 1e-9,
            hull_vertices_only: false,
        }
    }
}

impl LinearProgrammingMembershipOptions {
    /// Require a finite nonnegative tolerance.
    pub fn validate(&self) -> RegionResult<()> {
        if !self.tolerance.is_finite() || self.tolerance < 0.0 {
            return Err(RegionError::InvalidInput(
                "tolerance must be finite and nonnegative".into(),
            ));
        }
        Ok(())
    }
}

/// Labels, categorical scores, and work counts of linear-programming membership.
#[derive(Debug, Clone, Serialize)]
pub struct LinearProgrammingMembership {
    /// True only for a query whose program is feasible: a convex combination of the hull points reproduces it.
    pub is_inside: Array1<bool>,
    /// `-1` for a feasible program, `1` for certified infeasibility, and NaN for any other solver end (pivot cap,
    /// numerical failure). NaN is inconclusive: it does not prove that the query is outside.
    pub score: Array1<f64>,
    /// Programs solved, one per query row.
    pub linear_programs: usize,
    /// Simplex pivots over all programs.
    pub pivots: usize,
    /// Wall-clock seconds of the call.
    pub elapsed_seconds: f64,
}

/// Construct the convex hull of a point matrix and return its facet indices and measure.
///
/// Inputs: `points` with one point per row, finite, at least one column; and `policy`, whose `maximum_facets`
/// limits the live facets as in a `ConvexHullRegion` fit. Output: [`ConvexHullFacets`] with `(n_facets, d)`
/// zero-based row indices and the measure in `[0, +inf]`.
///
/// Steps:
/// 1. Rank test on the unique rows in lexicographic order (rows that compare equal, with `-0.0 == 0.0`, are one
///    row) with `designopt_core::compute_affine_rank`. The rank counts singular values above
///    `(max(rows, d) * eps) * s_max` of the offsets from the first unique row.
/// 2. One coordinate: the facets are the first row of the minimum and the first row of the maximum, in this
///    order, and the measure is `max - min`.
/// 3. More coordinates: the native incremental construction of `ConvexHullRegion` on all rows, in the
///    coordinates of their bounding box. Boundary points that are not vertices, such as a point in the middle of
///    an edge, are dropped. No facet has zero volume, also above three coordinates. The measure is the sum of the
///    cones from an interior point to the facets, times the box spans.
///
/// Facet order and the triangulation of a flat face are not part of the contract.
/// Errors: `InvalidInput` for a nonfinite entry, zero columns, or an invalid policy. `GeometryUnavailable` with
/// `ArithmeticUnavailable` when the rank is unavailable (point offsets or the coordinate range exceed the float64
/// range) or a measure is NaN; with `Degenerate` when the rank is below `d` (the message states `d` and the
/// rank), which includes fewer than `d + 1` distinct rows; with `Degenerate`, `HullConsistency`, or
/// `ArithmeticUnavailable` when the construction is unreliable; and with `WorkLimit` above `maximum_facets`.
/// Numeric domain: finite float64 values of engineering scale. Nearly degenerate points can be unavailable.
pub fn compute_convex_hull(
    points: ArrayView2<'_, f64>,
    policy: &GeometryWorkPolicy,
) -> RegionResult<ConvexHullFacets> {
    policy.validate()?;
    let dimension = points.ncols();
    if dimension == 0 || points.iter().any(|value| !value.is_finite()) {
        return Err(RegionError::InvalidInput(
            "hull points must be finite with at least one coordinate".into(),
        ));
    }
    let unique = points.select(Axis(0), &sorted_unique_last_rows(points));
    // The points were validated above, so the rank test returns no input error here.
    match designopt_core::compute_affine_rank(unique.view())? {
        None => {
            return Err(unavailable(
                GeometryStatus::ArithmeticUnavailable,
                "point offsets exceed the floating-point range; rescale the coordinates",
            ));
        }
        Some(rank) if rank < dimension => {
            return Err(unavailable(
                GeometryStatus::Degenerate,
                format!(
                    "points must span all {dimension} coordinate dimensions; their affine rank is {rank}"
                ),
            ));
        }
        Some(_) => {}
    }
    if dimension == 1 {
        // The rank test proved a finite positive length. The two endpoints are the two facets.
        check_work(2, policy.maximum_facets, "initial hull facets")?;
        let column = points.column(0);
        let (mut lowest, mut highest) = (0, 0);
        for (row, value) in column.iter().enumerate() {
            if *value < column[lowest] {
                lowest = row;
            }
            if *value > column[highest] {
                highest = row;
            }
        }
        return Ok(ConvexHullFacets {
            facet_indices: Array2::from_shape_fn(
                (2, 1),
                |(facet, _)| {
                    if facet == 0 { lowest } else { highest }
                },
            ),
            measure: column[highest] - column[lowest],
        });
    }
    let lower = Array1::from_iter(
        points
            .columns()
            .into_iter()
            .map(|column| column.iter().copied().fold(f64::INFINITY, f64::min)),
    );
    let upper = Array1::from_iter(
        points
            .columns()
            .into_iter()
            .map(|column| column.iter().copied().fold(f64::NEG_INFINITY, f64::max)),
    );
    let spans = &upper - &lower;
    if spans.iter().any(|span| !span.is_finite()) {
        return Err(unavailable(
            GeometryStatus::ArithmeticUnavailable,
            "the coordinate range of the points exceeds the floating-point range; rescale the coordinates",
        ));
    }
    if spans.iter().any(|span| *span <= 0.0) {
        return Err(unavailable(
            GeometryStatus::Degenerate,
            "points must vary in every coordinate",
        ));
    }
    let NativeHull {
        facets,
        scaled_measure,
    } = native_hull(points, lower.view(), spans.view(), policy)?;
    let measure = physical_measure(scaled_measure, spans.view());
    if measure.is_nan() {
        return Err(unavailable(
            GeometryStatus::ArithmeticUnavailable,
            "hull measure is not a number",
        ));
    }
    let facet_indices = Array2::from_shape_fn((facets.len(), dimension), |(facet, k)| {
        facets[facet].vertices[k]
    });
    Ok(ConvexHullFacets {
        facet_indices,
        measure,
    })
}

/// Return a reference point and a unit normal for each supplied facet.
///
/// Inputs: `facet_vertices` with one available vertex per row, finite, at least one column; `facet_indices`
/// with one facet per row and exactly `d` zero-based vertex rows per facet; and the reference-point choice.
/// Output: [`FacetReferences`] with `(n_facets, d)` reference points and unit normals. Zero facets give `(0, d)`.
///
/// Reference point: [`FacePointPreference::Vertex`] takes the first indexed vertex. [`FacePointPreference::Center`]
/// takes `sum(v / d)` over the facet vertices in index order. Dividing first keeps the center of vertices near
/// the float64 limit finite.
/// Normal: one coordinate gives `+1`. More coordinates form the edges from the first facet vertex to the others.
/// Each edge is divided by its largest absolute entry and then by its Euclidean norm, so the squares cannot
/// overflow or underflow. The unit edges must have rank `d - 1`: the singular values above `s_max * d * eps` (the
/// default tolerance of a numerical matrix rank) must number at least `d - 1`. Unit edges make this decision depend
/// on the angles between the edges, not on their lengths, so a long and thin valid facet passes. The normal is the
/// right singular vector of the smallest singular value: the unique direction perpendicular to every edge.
/// Normal signs are arbitrary; [`find_convex_hull_facet_normal_inside`] orients them.
///
/// Check order: first the reference points of all facets, then, facet by facet, its edges, its rank, and its
/// normal. The error names the first failing facet with the first check that it fails.
/// Errors: `InvalidInput` for nonfinite vertices, zero columns, a facet width other than `d`, or an index at or
/// above the vertex count. `ArithmeticUnavailable` for a nonfinite reference point or a normal whose length is
/// not finite or not above `eps`. `Degenerate` for a zero or nonfinite edge or a unit-edge rank below `d - 1`.
pub fn find_facet_reference_point_normal(
    facet_vertices: ArrayView2<'_, f64>,
    facet_indices: ArrayView2<'_, usize>,
    face_point_preference: FacePointPreference,
) -> RegionResult<FacetReferences> {
    let dimension = facet_vertices.ncols();
    if dimension == 0 || facet_vertices.iter().any(|value| !value.is_finite()) {
        return Err(RegionError::InvalidInput(
            "facet vertices must be finite with at least one coordinate".into(),
        ));
    }
    if facet_indices.ncols() != dimension {
        return Err(RegionError::InvalidInput(
            "facet_indices must hold one vertex index per coordinate".into(),
        ));
    }
    if facet_indices
        .iter()
        .any(|&index| index >= facet_vertices.nrows())
    {
        return Err(RegionError::InvalidInput(
            "facet_indices contain an index outside the facet vertex rows".into(),
        ));
    }
    let n_facets = facet_indices.nrows();
    let mut reference_points = Array2::zeros((n_facets, dimension));
    for facet in 0..n_facets {
        let indices = facet_indices.row(facet);
        for j in 0..dimension {
            reference_points[[facet, j]] = match face_point_preference {
                FacePointPreference::Vertex => facet_vertices[[indices[0], j]],
                FacePointPreference::Center => {
                    let mut center = 0.0;
                    for &vertex in indices {
                        center += facet_vertices[[vertex, j]] / dimension as f64;
                    }
                    center
                }
            };
        }
        if reference_points
            .row(facet)
            .iter()
            .any(|value| !value.is_finite())
        {
            return Err(unavailable(
                GeometryStatus::ArithmeticUnavailable,
                format!("facet {facet} reference point is not finite"),
            ));
        }
    }
    let mut normals = Array2::zeros((n_facets, dimension));
    if dimension == 1 {
        normals.fill(1.0);
        return Ok(FacetReferences {
            reference_points,
            normals,
        });
    }
    for facet in 0..n_facets {
        let normal = facet_normal(facet_vertices, facet_indices.row(facet), facet)?;
        normals.row_mut(facet).assign(&normal);
    }
    Ok(FacetReferences {
        reference_points,
        normals,
    })
}

/// Return the unit normal of one facet of `d >= 2` finite vertices (see [`find_facet_reference_point_normal`]).
///
/// `facet` numbers the facet in error messages. The `(d - 1) x d` unit-edge matrix gets one zero row, as in the
/// native hull construction: a full singular value decomposition of a `(d - 1) x d` matrix returns only `d - 1`
/// right singular vectors, and the square matrix returns all `d`. The zero row adds one zero singular value, which
/// changes neither the largest singular value nor the count above the tolerance. The singular values come in
/// decreasing order, so the last right singular vector is the null direction.
fn facet_normal(
    vertices: ArrayView2<'_, f64>,
    indices: ArrayView1<'_, usize>,
    facet: usize,
) -> RegionResult<Array1<f64>> {
    let dimension = vertices.ncols();
    let first = vertices.row(indices[0]);
    let mut matrix = DMatrix::zeros(dimension, dimension);
    for edge in 0..dimension - 1 {
        let other = vertices.row(indices[edge + 1]);
        for j in 0..dimension {
            matrix[(edge, j)] = other[j] - first[j];
        }
        let scale = (0..dimension).fold(0.0_f64, |largest, j| largest.max(matrix[(edge, j)].abs()));
        if !scale.is_finite() || scale == 0.0 {
            return Err(unavailable(
                GeometryStatus::Degenerate,
                format!("facet {facet} is degenerate: an edge is zero or not finite"),
            ));
        }
        for j in 0..dimension {
            matrix[(edge, j)] /= scale;
        }
        let norm = (0..dimension)
            .fold(0.0, |sum, j| sum + matrix[(edge, j)] * matrix[(edge, j)])
            .sqrt();
        for j in 0..dimension {
            matrix[(edge, j)] /= norm;
        }
    }
    let decomposition = matrix.svd(false, true);
    let largest = decomposition
        .singular_values
        .iter()
        .copied()
        .fold(0.0_f64, f64::max);
    let tolerance = largest * dimension as f64 * f64::EPSILON;
    let rank = decomposition
        .singular_values
        .iter()
        .filter(|value| **value > tolerance)
        .count();
    if rank < dimension - 1 {
        return Err(unavailable(
            GeometryStatus::Degenerate,
            format!("facet {facet} is degenerate"),
        ));
    }
    let not_finite = || {
        unavailable(
            GeometryStatus::ArithmeticUnavailable,
            format!("facet {facet} does not define a finite nonzero normal"),
        )
    };
    let right = decomposition.v_t.ok_or_else(not_finite)?;
    let candidate = Array1::from_iter((0..dimension).map(|j| right[(dimension - 1, j)]));
    let length = candidate
        .iter()
        .fold(0.0, |sum, value| sum + value * value)
        .sqrt();
    if !length.is_finite() || length <= f64::EPSILON {
        return Err(not_finite());
    }
    Ok(candidate / length)
}

/// Add `(point_j - reference_j) * normal_j` in coordinate order, from zero: the fixed-order projection.
fn fixed_order_projection(
    point: ArrayView1<'_, f64>,
    reference: ArrayView1<'_, f64>,
    normal: ArrayView1<'_, f64>,
) -> f64 {
    let mut projection = 0.0;
    for j in 0..point.len() {
        projection += (point[j] - reference[j]) * normal[j];
    }
    projection
}

/// Construct a hull and return its facet reference points, inward unit normals, facet indices, measure, and offsets.
///
/// Inputs: `points` as for [`compute_convex_hull`]; `face_point_preference`, the reference point of each facet:
/// [`FacePointPreference::Center`] (the default choice) gives the mean of the `d` facet vertices, computed as
/// `sum(v / d)`, and [`FacePointPreference::Vertex`] gives the first indexed vertex, the row
/// `points[facet_indices[f, 0]]`; and the work `policy` of [`compute_convex_hull`].
/// Output: [`InwardHullFacets`], whose `facet_points` hold the chosen reference points.
/// Steps:
/// 1. [`compute_convex_hull`] gives the facets and the measure.
/// 2. [`find_facet_reference_point_normal`] with `face_point_preference` gives the reference points and unit normals.
/// 3. The point mean `c = sum(x / n_points)`, added in row order, lies inside the hull. A normal `n` of facet
///    reference point `p` with `(p - c) . n > 0` points outward, so it is reversed. Every normal then points into
///    the hull.
/// 4. Each offset is `max(0, max over all input points x of -((x - p) . n))`, with the fixed-order projection.
///
/// Hull construction and normal computation round, so an input point can lie slightly outside its own facet
/// plane. The offset moves each plane outward to the outermost input point. The membership test uses the same
/// fixed-order projection, so with these offsets every input point classifies inside for any nonnegative
/// tolerance. For a valid hull the offsets are at the rounding level.
///
/// Theory: both reference-point choices name a point on the same facet plane. The normals come from the facet
/// edges, and the point mean lies strictly inside the hull, so the normals, their orientation, the facet indices,
/// and the measure do not depend on the choice. The choice changes only the rounding. A vertex reference is an
/// input row, so the plane passes exactly through that row. A center reference is rounded by the division and
/// the sum, but it lies in the middle of the facet, so nearby queries have smaller distances `|q - p|`.
/// The offsets and the automatic tolerance of [`is_in_convex_hull_with_facet_normal`] use the reference point.
/// The automatic tolerance depends on it in two ways: through the distances `|q - p|`, and, by default, through
/// the range `max - min` of the reference points. Vertex references are hull vertices, so their range is at most
/// the hull range; center references usually have a smaller range. Pass the range of `points` as
/// [`FacetMembershipOptions::coordinate_range`] to remove the second effect. Labels can therefore differ between
/// the choices only for queries within the rounding allowance of a facet plane.
/// Errors: those of steps 1 and 2, and `ArithmeticUnavailable` for a projection that is not finite.
pub fn find_convex_hull_facet_normal_inside(
    points: ArrayView2<'_, f64>,
    face_point_preference: FacePointPreference,
    policy: &GeometryWorkPolicy,
) -> RegionResult<InwardHullFacets> {
    let ConvexHullFacets {
        facet_indices,
        measure,
    } = compute_convex_hull(points, policy)?;
    let FacetReferences {
        reference_points,
        mut normals,
    } = find_facet_reference_point_normal(points, facet_indices.view(), face_point_preference)?;
    let dimension = points.ncols();
    // Divide before summing, so the mean of points near the float64 limit stays finite.
    let mut center = Array1::zeros(dimension);
    for row in points.rows() {
        for j in 0..dimension {
            center[j] += row[j] / points.nrows() as f64;
        }
    }
    let mut facet_offsets = Array1::zeros(facet_indices.nrows());
    for facet in 0..facet_indices.nrows() {
        let reference = reference_points.row(facet);
        if fixed_order_projection(reference, center.view(), normals.row(facet)) > 0.0 {
            normals.row_mut(facet).mapv_inplace(|value| -value);
        }
        let normal = normals.row(facet);
        let mut smallest = f64::INFINITY;
        for (row, point) in points.rows().into_iter().enumerate() {
            let projection = fixed_order_projection(point, reference, normal);
            if !projection.is_finite() {
                return Err(unavailable(
                    GeometryStatus::ArithmeticUnavailable,
                    format!(
                        "facet {facet} projection of point {row} is not finite, outside the supported numeric domain"
                    ),
                ));
            }
            smallest = smallest.min(projection);
        }
        // The largest outward shift is the negated smallest inward projection.
        facet_offsets[facet] = (-smallest).max(0.0);
    }
    Ok(InwardHullFacets {
        facet_points: reference_points,
        inward_normals: normals,
        facet_indices,
        measure,
        facet_offsets,
    })
}

/// Validated facets and the row-independent parts of the facet deficits of one membership query.
struct FacetTerms<'a> {
    /// Facet reference points, one per row.
    references: ArrayView2<'a, f64>,
    /// Inward facet normals, one per row.
    normals: ArrayView2<'a, f64>,
    /// Outward plane shift of each facet.
    offsets: Array1<f64>,
    /// Explicit tolerance, or None for the automatic allowance.
    tolerance: Option<f64>,
    /// Per-facet magnitude `sum(|n_j| * w_j)` of the automatic allowance. Empty with an explicit tolerance.
    spans: Vec<f64>,
    /// Allowance factor `K = max(10, d + 2)`.
    factor: f64,
}

impl FacetTerms<'_> {
    /// Return the deficit `-(q - p) . n - o - t` of query row `row` at facet `facet`.
    ///
    /// One coordinate loop forms the fixed-order projection and the magnitude `sum(|q_j - p_j| * |n_j|)`, each in
    /// coordinate order. The automatic allowance `t` is `K * spacing(max(magnitude, span, tiny))`, where
    /// `spacing(x)` is the distance from `x` to the next larger float64 and `tiny` is the smallest positive normal
    /// float64. Errors, all `ArithmeticUnavailable` and in this order: a projection that is not finite, an
    /// allowance that is not finite, and a deficit that is not finite. The message names the row and the facet.
    fn deficit(&self, query: ArrayView1<'_, f64>, row: usize, facet: usize) -> RegionResult<f64> {
        let reference = self.references.row(facet);
        let normal = self.normals.row(facet);
        let mut projection = 0.0;
        let mut magnitude = 0.0;
        for j in 0..query.len() {
            let difference = query[j] - reference[j];
            projection += difference * normal[j];
            magnitude += difference.abs() * normal[j].abs();
        }
        if !projection.is_finite() {
            return Err(unavailable(
                GeometryStatus::ArithmeticUnavailable,
                format!(
                    "facet {facet} projection of query {row} is not finite, outside the supported numeric domain"
                ),
            ));
        }
        let allowance = match self.tolerance {
            Some(value) => value,
            None => {
                let span = self.spans[facet];
                let scale = magnitude.max(span).max(f64::MIN_POSITIVE);
                let allowance = self.factor * (scale.next_up() - scale);
                if !magnitude.is_finite() || !span.is_finite() || !allowance.is_finite() {
                    return Err(unavailable(
                        GeometryStatus::ArithmeticUnavailable,
                        format!(
                            "facet {facet} rounding allowance of query {row} is not finite, outside the supported numeric domain; rescale the coordinates or pass an explicit tolerance"
                        ),
                    ));
                }
                allowance
            }
        };
        let deficit = -projection - self.offsets[facet] - allowance;
        if !deficit.is_finite() {
            return Err(unavailable(
                GeometryStatus::ArithmeticUnavailable,
                format!(
                    "facet {facet} deficit of query {row} is not finite, outside the supported numeric domain"
                ),
            ));
        }
        Ok(deficit)
    }
}

/// Classify query points against facet reference points and inward normals.
///
/// Inputs: `facet_points` and `inward_normals` of equal shape `(n_facets, d)`, finite, with `n_facets >= 1`,
/// `d >= 1`, and a nonzero entry in every normal row; `query_points` of shape `(n_queries, d)`, finite, zero rows
/// allowed; and [`FacetMembershipOptions`]. Output: [`RegionClassification`] with one label and one score per query.
///
/// The deficit of query `q` at facet `f` with reference `p`, inward normal `n`, offset `o`, and tolerance `t` is
/// `-(q - p) . n - o - t`. A deficit at or below zero passes the facet, and a query is inside when it passes every
/// facet. The default score is the largest deficit of the row, so a nonpositive score means inside. Deficits scale
/// with the normal lengths. With `options.scoring.enabled`, the deficit matrix goes to the shared deficit scorer
/// instead (default: inside rows score the negative weighted geometric mean of their facet margins, outside rows
/// the Euclidean norm of their positive deficits); the labels do not change. Without scoring, the labels and the
/// largest deficit are folded per row, so no `n_queries x n_facets` matrix is formed. With scoring,
/// `options.membership_batch_size` bounds the rows of one deficit matrix: consecutive row batches of at most this
/// many rows each form their own matrix and go to the scorer separately.
///
/// Theory of the automatic tolerance `K * spacing(max(|q - p| . |n|, |n| . w, tiny))`, with `K = max(10, d + 2)`
/// and `w` the per-coordinate range of `options.coordinate_range`, or else the range `max - min` of the facet
/// reference points: a computed dot product of `d` terms with rounded differences has a forward error of at most
/// `gamma_(d+1) * |q - p| . |n|`, with `gamma_k = k*u/(1 - k*u)` and the unit roundoff `u = eps/2`.
/// `K * spacing(L)` exceeds this bound for every practical dimension, so a query exactly on a facet plane
/// classifies inside. The term `|n| . w` covers the rounding of the facet data and keeps the allowance positive at
/// the reference point. A supplied hull range makes it independent of the reference points that the facets happen
/// to use. Each facet uses its own scale, so a wide coordinate does not relax a thin facet. Local differences make
/// the tolerance independent of a common translation of all coordinates.
///
/// Theory of batch independence: every deficit uses the fixed-order projection of its own row and facet, so it
/// does not depend on the other rows of a call or of a batch. The built-in scorers score each row from its own
/// deficits. Labels and scores are therefore the same for every batch size. A custom scorer of
/// [`is_in_convex_hull_with_facet_normal_with_callbacks`] must also score each row from its own deficits.
///
/// Numeric domain: finite float64 values of engineering scale. A projection, an automatic allowance, or a deficit
/// that is not finite is `ArithmeticUnavailable`, never a label. Rows are checked in row order and, within a row,
/// facets in facet order. An explicit tolerance needs no automatic allowance, so it also works where
/// `|q - p| . |n|` or the reference range overflows. An empty query gives empty labels and scores; with scoring,
/// the scorer receives one `(0, n_facets)` matrix.
/// Errors: `InvalidInput` for shapes, nonfinite values, zero facets, zero columns, a zero normal row, an invalid
/// tolerance, an offset vector without one finite nonnegative value per facet, a coordinate range without one
/// finite nonnegative value per coordinate or together with an explicit tolerance, or a batch size of zero; the
/// errors of the shared deficit scorer with scoring (invalid weights); and the `ArithmeticUnavailable` errors
/// above. With several batches, an earlier batch is scored before the deficits of a later batch are checked.
pub fn is_in_convex_hull_with_facet_normal(
    facet_points: ArrayView2<'_, f64>,
    inward_normals: ArrayView2<'_, f64>,
    query_points: ArrayView2<'_, f64>,
    options: &FacetMembershipOptions,
) -> RegionResult<RegionClassification> {
    is_in_convex_hull_with_facet_normal_with_callbacks(
        facet_points,
        inward_normals,
        query_points,
        options,
        None,
        None,
    )
}

/// Classify query points as [`is_in_convex_hull_with_facet_normal`] does, with optional custom scorers.
///
/// `good` scores the inside rows and `bad` the outside rows of the deficit matrix, through
/// `designopt_core::score_deficits_with_callbacks` with `options.scoring.weights` and `options.scoring.policy`.
/// An absent callback uses the built-in scorer of the policy. A custom good scorer receives the inside rows with
/// inactive entries as NaN; a custom bad scorer receives the outside rows with negative entries replaced by zero.
/// Each scorer is called at most once per batch of `options.membership_batch_size` rows, with the rows of its
/// group in that batch, and not for a batch without such rows. None gives one batch with every row, so each
/// scorer is called at most once. A scorer must score each row from its own deficits. Labels do not change.
/// Errors: those of [`is_in_convex_hull_with_facet_normal`]; `InvalidInput` when a callback is supplied while
/// `options.scoring.enabled` is false, so no supplied input is ignored; and the errors of the callbacks.
pub fn is_in_convex_hull_with_facet_normal_with_callbacks(
    facet_points: ArrayView2<'_, f64>,
    inward_normals: ArrayView2<'_, f64>,
    query_points: ArrayView2<'_, f64>,
    options: &FacetMembershipOptions,
    good: Option<&mut dyn DeficitScore>,
    bad: Option<&mut dyn DeficitScore>,
) -> RegionResult<RegionClassification> {
    options.validate()?;
    let (n_facets, dimension) = facet_points.dim();
    if inward_normals.dim() != facet_points.dim()
        || n_facets == 0
        || dimension == 0
        || facet_points
            .iter()
            .chain(inward_normals.iter())
            .any(|value| !value.is_finite())
    {
        return Err(RegionError::InvalidInput(
            "facet points and inward normals must be finite arrays of equal shape with at least one facet and one coordinate".into(),
        ));
    }
    if inward_normals
        .rows()
        .into_iter()
        .any(|normal| normal.iter().all(|value| *value == 0.0))
    {
        return Err(RegionError::InvalidInput(
            "inward_normals must have a nonzero entry in every row".into(),
        ));
    }
    if query_points.ncols() != dimension || query_points.iter().any(|value| !value.is_finite()) {
        return Err(RegionError::InvalidInput(
            "queries must be finite points matching the facet coordinates".into(),
        ));
    }
    let offsets = match &options.facet_offset {
        Some(offsets) if offsets.len() != n_facets => {
            return Err(RegionError::InvalidInput(
                "facet_offset must contain one nonnegative finite value per facet".into(),
            ));
        }
        Some(offsets) => offsets.clone(),
        None => Array1::zeros(n_facets),
    };
    if options
        .coordinate_range
        .as_ref()
        .is_some_and(|range| range.len() != dimension)
    {
        return Err(RegionError::InvalidInput(
            "coordinate_range must contain one nonnegative finite value per coordinate".into(),
        ));
    }
    if (good.is_some() || bad.is_some()) && !options.scoring.enabled {
        return Err(RegionError::InvalidInput(
            "score callbacks require scoring.enabled".into(),
        ));
    }
    let mut spans = Vec::new();
    if options.tolerance.is_none() {
        // The supplied range, or else the range of the facet reference points; an overflow of the latter
        // reaches the allowance check of each deficit.
        let extent: Vec<f64> = match &options.coordinate_range {
            Some(range) => range.to_vec(),
            None => facet_points
                .columns()
                .into_iter()
                .map(|column| {
                    column.iter().copied().fold(f64::NEG_INFINITY, f64::max)
                        - column.iter().copied().fold(f64::INFINITY, f64::min)
                })
                .collect(),
        };
        spans = inward_normals
            .rows()
            .into_iter()
            .map(|normal| {
                let mut span = 0.0;
                for j in 0..dimension {
                    span += normal[j].abs() * extent[j];
                }
                span
            })
            .collect();
    }
    let terms = FacetTerms {
        references: facet_points,
        normals: inward_normals,
        offsets,
        tolerance: options.tolerance,
        spans,
        factor: projection_rounding_factor(dimension),
    };
    let n_queries = query_points.nrows();
    if !options.scoring.enabled {
        let mut is_inside = Array1::from_elem(n_queries, false);
        let mut score = Array1::from_elem(n_queries, f64::NEG_INFINITY);
        for (row, query) in query_points.rows().into_iter().enumerate() {
            let mut passes = true;
            for facet in 0..n_facets {
                let deficit = terms.deficit(query, row, facet)?;
                // The expressions of `RegionScoringOptions::score`, so a tie of the two zeros keeps its sign.
                passes &= deficit <= 0.0;
                score[row] = score[row].max(deficit);
            }
            is_inside[row] = passes;
        }
        return Ok(RegionClassification { is_inside, score });
    }
    // With scoring, each batch of consecutive rows forms its own deficit matrix and goes to the scorer.
    let batch_rows = options
        .membership_batch_size
        .unwrap_or(n_queries)
        .min(n_queries)
        .max(1);
    let (mut good, mut bad) = (good, bad);
    let mut is_inside = Array1::from_elem(n_queries, false);
    let mut score = Array1::zeros(n_queries);
    // Zero query rows form one empty batch, so the scorer still receives one `(0, n_facets)` matrix.
    for start in (0..n_queries.max(1)).step_by(batch_rows) {
        let end = (start + batch_rows).min(n_queries);
        let mut deficits = Array2::zeros((end - start, n_facets));
        for row in start..end {
            let query = query_points.row(row);
            for facet in 0..n_facets {
                // The global row number names a failing query in the error message.
                deficits[[row - start, facet]] = terms.deficit(query, row, facet)?;
            }
        }
        let (labels, scores) = designopt_core::score_deficits_with_callbacks(
            deficits.view(),
            options
                .scoring
                .weights
                .as_ref()
                .map(|weights| weights.view()),
            &options.scoring.policy,
            // Lend each callback to this batch only, so the next batch can use it again.
            good.as_mut()
                .map(|scorer| &mut **scorer as &mut dyn DeficitScore),
            bad.as_mut()
                .map(|scorer| &mut **scorer as &mut dyn DeficitScore),
        )?;
        is_inside
            .slice_axis_mut(Axis(0), Slice::from(start..end))
            .assign(&labels);
        score
            .slice_axis_mut(Axis(0), Slice::from(start..end))
            .assign(&scores);
    }
    Ok(RegionClassification { is_inside, score })
}

/// Classify query points by one feasibility linear program per query over convex-combination weights.
///
/// Inputs: `hull_points` with at least one finite point and one column; `query_points` of the same width, finite,
/// zero rows allowed; [`LinearProgrammingMembershipOptions`]; and `policy`, whose
/// `maximum_linear_program_iterations` caps the simplex pivots of each program (None: `10 * (d + 1 + n_points)`,
/// at least 1000). Output: [`LinearProgrammingMembership`] with one label and one categorical score per query,
/// and the work counts.
///
/// Each query `q` solves one program over the weights `w` of the hull points `p_j`: `w >= 0`, `sum(w) = 1`, and
/// `sum_j w_j * (p_j - p_0) = q - p_0`. The objective is zero: the program measures no distance. A feasible program
/// means that `q` is a convex combination of the points, so `q` lies in their hull. Subtracting the first point
/// `p_0` keeps the rows independent of the coordinate origin. No rank test applies, so segments, planes, and
/// repeated or single points are supported. The native two-phase simplex method uses Bland's pivot rule, which
/// prevents cycling in these degenerate programs, and qualifies its endpoint independently.
/// Classification: an optimal, successful, and feasible result gives label true and score `-1`. A certified
/// infeasible result gives false and `1`. Every other end (pivot cap, numerical failure) gives false and NaN.
/// A NaN score is inconclusive; it does not prove that the query is outside. No warning is emitted: the NaN
/// score is the signal. The solver tolerance `max(tolerance, 1e-10)` decides queries near the boundary.
/// Errors: `InvalidInput` for invalid options, policy, or points, or unequal widths; with `hull_vertices_only`,
/// the errors of [`compute_convex_hull`] (for example `Degenerate` for points of lower rank); and
/// `ArithmeticUnavailable` when an offset from the first hull point exceeds the float64 range.
pub fn is_in_convex_hull_linear_programming(
    hull_points: ArrayView2<'_, f64>,
    query_points: ArrayView2<'_, f64>,
    options: &LinearProgrammingMembershipOptions,
    policy: &GeometryWorkPolicy,
) -> RegionResult<LinearProgrammingMembership> {
    let started = Instant::now();
    options.validate()?;
    policy.validate()?;
    let dimension = hull_points.ncols();
    if hull_points.nrows() == 0
        || dimension == 0
        || hull_points.iter().any(|value| !value.is_finite())
    {
        return Err(RegionError::InvalidInput(
            "hull_points must contain at least one finite point with at least one coordinate"
                .into(),
        ));
    }
    if query_points.ncols() != dimension || query_points.iter().any(|value| !value.is_finite()) {
        return Err(RegionError::InvalidInput(
            "query_points must be finite rows of the hull point width".into(),
        ));
    }
    let generators = if options.hull_vertices_only {
        // Points inside the hull add columns but no new convex combinations.
        let hull = compute_convex_hull(hull_points, policy)?;
        let mut rows: Vec<usize> = hull.facet_indices.iter().copied().collect();
        rows.sort_unstable();
        rows.dedup();
        hull_points.select(Axis(0), &rows)
    } else {
        hull_points.to_owned()
    };
    let n_queries = query_points.nrows();
    let mut result = LinearProgrammingMembership {
        is_inside: Array1::from_elem(n_queries, false),
        score: Array1::from_elem(n_queries, f64::NAN),
        linear_programs: 0,
        pivots: 0,
        elapsed_seconds: 0.0,
    };
    if n_queries == 0 {
        result.elapsed_seconds = started.elapsed().as_secs_f64();
        return Ok(result);
    }
    let n_points = generators.nrows();
    let origin = generators.row(0);
    // Rows 0..d hold the coordinate offsets from the first point; row d holds the weight sum.
    let mut equality = Array2::zeros((dimension + 1, n_points));
    for point in 0..n_points {
        for j in 0..dimension {
            equality[[j, point]] = generators[[point, j]] - origin[j];
        }
        equality[[dimension, point]] = 1.0;
    }
    if equality.iter().any(|value| !value.is_finite()) {
        return Err(unavailable(
            GeometryStatus::ArithmeticUnavailable,
            "hull point offsets exceed the floating-point range; rescale the coordinates",
        ));
    }
    let mut program = LinearProgram::new(
        Array1::zeros(n_points),
        ProgramBounds::new(
            Array1::zeros(n_points),
            Array1::from_elem(n_points, f64::INFINITY),
        )?,
    )?;
    program.constraints = LinearConstraints::new(
        Array2::zeros((0, n_points)),
        Array1::zeros(0),
        equality,
        Array1::zeros(dimension + 1),
    )?;
    let tolerance = options.tolerance.max(1e-10);
    let simplex = SimplexOptions {
        max_iterations: policy
            .maximum_linear_program_iterations
            .unwrap_or_else(|| linear_program_iteration_limit(dimension + 1, n_points)),
        pivot_rule: PivotRule::Bland,
        feasibility_tolerance: tolerance,
        optimality_tolerance: tolerance,
        retain_history: false,
        ..SimplexOptions::default()
    };
    for (row, query) in query_points.rows().into_iter().enumerate() {
        for j in 0..dimension {
            program.constraints.equality_rhs[j] = query[j] - origin[j];
        }
        program.constraints.equality_rhs[dimension] = 1.0;
        if program
            .constraints
            .equality_rhs
            .iter()
            .any(|value| !value.is_finite())
        {
            return Err(unavailable(
                GeometryStatus::ArithmeticUnavailable,
                format!(
                    "offset of query {row} from the first hull point exceeds the floating-point range"
                ),
            ));
        }
        let solved = solve_linear_program(&program, &simplex)?;
        result.linear_programs += 1;
        result.pivots = result.pivots.saturating_add(solved.n_iterations);
        if solved.status == OptimizationStatus::Optimal
            && solved.success
            && solved.feasible == Some(true)
        {
            result.is_inside[row] = true;
            result.score[row] = -1.0;
        } else if solved.status == OptimizationStatus::Infeasible {
            result.score[row] = 1.0;
        }
    }
    result.elapsed_seconds = started.elapsed().as_secs_f64();
    Ok(result)
}
