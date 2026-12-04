//! Geometry comparisons: change, containment, and canonical descriptions of regions.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::base::{check_work, linear_program_iteration_limit, unavailable};
use crate::cuts::combination_count;
use crate::{
    CandidateRegion, CornerRemovalRegion, GeometryStatus, GeometryWorkPolicy, Region, RegionError,
    RegionResult,
};
use designopt_core::DesignBox;
use designopt_point::OptimizationStatus;
use designopt_point::programming::{
    LinearConstraints, LinearProgram, PivotRule, ProgramBounds, SimplexOptions,
    solve_linear_program,
};
use nalgebra::DMatrix;
use ndarray::{Array1, Array2, ArrayView1};
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive};
use serde::Serialize;

// Fixed allowance of verified exact-to-float model conversion error, `6.25e-11` normalized units: a sixteenth of
// the default solver tolerance. It bounds the conversion error, not the solver error, so it does not follow
// `GeometryWorkPolicy::linear_program_tolerance`: a larger solver tolerance must not loosen the conversion check.
// Below the default tolerance the allowance is a larger part of it, and near `1e-10` it is comparable to it.
const MODEL_ERROR_TOLERANCE: f64 = 1e-9 / 16.0;

/// Return box descriptions without corner enumeration for boxes, pending hulls, and uncut planar regions.
fn box_description(region: &Region) -> Option<&DesignBox> {
    match region {
        Region::BoundingBox(value) => value.membership_box(),
        Region::ConvexHull(value) if !value.is_fitted() => Some(value.envelope()),
        Region::Planar(value) if value.cuts().is_empty() => value.membership_box(),
        _ => None,
    }
}

/// Round normalized endpoints at the declared comparison resolution, with ties to even. This is a description, not unrounded containment.
fn rounded_box(domain: &DesignBox, bounds: &DesignBox, digits: u32) -> RegionResult<Array2<f64>> {
    let scale = 10.0_f64.powi(digits as i32);
    Ok(domain
        .unit_coordinates(bounds.as_array().view())?
        .mapv(|value| (value * scale).round_ties_even() / scale))
}

/// Refuse a nominal-boundary comparison when positive configured tolerance changes the accepted set.
fn reject_membership_tolerance(region: &Region) -> RegionResult<()> {
    let positive = match region {
        Region::ConvexHull(value) => {
            value.is_fitted()
                && value
                    .classification_tolerance()
                    .is_some_and(|value| value > 0.0)
        }
        Region::Planar(value) => {
            !value.cuts().is_empty() && value.options().tolerance.is_some_and(|value| value > 0.0)
        }
        _ => false,
    };
    if positive {
        return Err(unavailable(
            GeometryStatus::MembershipTolerance,
            "configured membership tolerance cannot be certified from nominal boundary vertices",
        ));
    }
    Ok(())
}

/// Round reconstructed vertices only after exact model-conversion qualification. Keep exact rational rounded coordinates.
///
/// Inputs: exact vertices and the decimal precision `digits`. Output: the rounded vertices, sorted and unique, and
/// their rounding radius `rho`. The radius is the largest coordinate change `|rounded - exact|` over every vertex and
/// coordinate, measured in exact arithmetic and then raised to the next binary64 value. It is None when no binary64
/// value bounds it. The measurement covers the binary64 projection and the decimal rounding arithmetic together,
/// so `rho` needs no separate error analysis. `proven_interior` uses it.
fn rounded_vertices(
    vertices: ConvexVertices,
    digits: u32,
) -> RegionResult<(ConvexVertices, Option<BigRational>)> {
    let scale = 10.0_f64.powi(digits as i32);
    let mut largest_change = exact_float(0.0);
    let mut rows = Vec::with_capacity(vertices.nrows());
    for (row, exact) in vertices.points.rows().into_iter().zip(&vertices.nominal) {
        let rounded: Vec<BigRational> = row
            .iter()
            .map(|value| exact_float((value * scale).round_ties_even() / scale))
            .collect();
        for (value, exact) in rounded.iter().zip(exact) {
            let change = (value - exact).abs();
            if change > largest_change {
                largest_change = change;
            }
        }
        rows.push(rounded);
    }
    let rounded = ConvexVertices::new(rows, vertices.points.ncols())?;
    Ok((rounded, binary_upper_bound(&largest_change)))
}

/// Return the smallest binary64 value at or above a nonnegative exact value, as an exact rational.
///
/// The conversion rounds to nearest, so one step up suffices. A short binary64 radius keeps the rational numbers
/// of the interior test short. Return None for a value outside the finite binary64 range.
fn binary_upper_bound(value: &BigRational) -> Option<BigRational> {
    let mut bound = value.to_f64().filter(|bound| bound.is_finite())?;
    if exact_float(bound) < *value {
        bound = bound.next_up();
    }
    (bound.is_finite() && exact_float(bound) >= *value).then(|| exact_float(bound))
}

/// Return the exact polytope of the points whose distance to the rounded vertices of `region` is proven zero.
///
/// Inputs: the target region, its exact polytope `P` (`ConvexPolytope::nominal`), and the rounding radius `rho` of
/// its vertices from `rounded_vertices`. Output: the inner polytope `P_rho`, or None when no proof applies.
///
/// Behavior: `P_rho` holds the points `s` whose box `B(s, rho) = {x : |x - s|_inf <= rho}` lies in `P`.
/// Each coordinate bound moves inward by `rho`, and each half-space `a.x <= b` becomes `a.x <= b - rho * |a|_1`.
/// These are the exact conditions, because the largest value of `a.x` over the box is `a.s + rho * |a|_1`.
/// A source vertex inside `P_rho` needs no distance program. All tests use exact rational arithmetic.
///
/// Theory (a Hausdorff margin): let `T` be the exact vertices of `P`, so `P = hull(T)`, and let `T_r` be the
/// rounded vertices, with `|t_r - t|_inf <= rho` for each vertex `t`. Take `s` in `P_rho` and assume that `s` is not
/// in `hull(T_r)`. A separating direction `c` then gives `c.s > max c.t_r`. Each `c.t_r >= c.t - rho * |c|_1`, so
/// `c.s > h(c) - rho * |c|_1`, where `h(c) = max c.t` is the support function of `P`. The point
/// `y = s + rho * sign(c)` lies in `B(s, rho)` and has `c.y = c.s + rho * |c|_1 > h(c)`, so `y` is outside `P`.
/// This contradicts `B(s, rho)` in `P`. Hence `s` lies in `hull(T_r)`, and its distance is exactly zero.
/// In short: the rounding moves the hull boundary by at most `rho` in the maximum norm, so a point that keeps
/// a margin of `rho` from every face of `P` stays inside the hull of the rounded vertices.
///
/// Limits: the proof needs `P = hull(T)`. That holds for boxes, pending hulls, and planar regions, because their
/// vertices are the exact vertices of their exact half-spaces. A fitted hull keeps its sample vertices, and its
/// facets are rounded planes, so it returns None and every source vertex keeps its program. A target with a fixed
/// coordinate has an empty `P_rho` when `rho > 0`, so no source vertex skips its program.
fn proven_interior(
    region: &Region,
    polytope: &ConvexPolytope,
    radius: Option<&BigRational>,
) -> Option<ExactPolytope> {
    if matches!(region, Region::ConvexHull(hull) if hull.is_fitted()) {
        return None;
    }
    let radius = radius?;
    let exact = &polytope.nominal;
    Some(ExactPolytope {
        lower: exact.lower.iter().map(|value| value + radius).collect(),
        upper: exact.upper.iter().map(|value| value - radius).collect(),
        normals: exact.normals.clone(),
        offsets: exact
            .normals
            .iter()
            .zip(&exact.offsets)
            .map(|(normal, offset)| {
                let length: BigRational = normal.iter().map(|value| value.abs()).sum();
                offset - length * radius
            })
            .collect(),
    })
}

/// Calculate directed L-infinity distance between rounded convex vertex descriptions using barycentric linear programs.
/// Nonnegative weights sum to one. Reconstruct the selected point with rational arithmetic before reporting separation.
/// This preserves small nonzero residuals that a tolerant linear-program objective can round to zero.
///
/// Two exact tests give a source vertex distance exactly zero without a program. It can equal an exact target
/// vertex. Or it can lie in `interior`, the proven interior of the target from `proven_interior`; None disables
/// this test. A skipped vertex reports zero, where its program would report zero up to the rounding of its weights.
/// `work.solves` counts the programs that ran.
fn directed_vertex_distance(
    source: &ConvexVertices,
    target: &ConvexVertices,
    interior: Option<&ExactPolytope>,
    policy: &GeometryWorkPolicy,
    work: &mut ComparisonWork,
) -> RegionResult<f64> {
    if source.nrows() == 0 {
        return Ok(0.0);
    }
    if target.nrows() == 0 {
        return Ok(1.0);
    }
    let dimension = source.points.ncols();
    let vertices = target.nrows();
    let variables = vertices + 1;
    let mut objective = Array1::zeros(variables);
    objective[vertices] = 1.0;
    let mut matrix = Array2::zeros((2 * dimension, variables));
    let mut equality = Array2::zeros((1, variables));
    for vertex in 0..vertices {
        equality[[0, vertex]] = 1.0;
        for j in 0..dimension {
            matrix[[2 * j, vertex]] = target.points[[vertex, j]];
            matrix[[2 * j + 1, vertex]] = -target.points[[vertex, j]];
        }
    }
    for j in 0..dimension {
        matrix[[2 * j, vertices]] = -1.0;
        matrix[[2 * j + 1, vertices]] = -1.0;
    }
    let mut program = LinearProgram::new(
        objective,
        ProgramBounds::new(Array1::zeros(variables), Array1::ones(variables))?,
    )?;
    program.constraints = LinearConstraints::new(
        matrix,
        Array1::zeros(2 * dimension),
        equality,
        Array1::ones(1),
    )?;
    // Degenerate distance models retain Bland's pivot rule independently of the public solver default.
    // Endpoint certification still decides success; feasible points alone do not prove a minimum.
    let options = SimplexOptions {
        max_iterations: policy
            .maximum_linear_program_iterations
            .unwrap_or_else(|| linear_program_iteration_limit(2 * dimension + 1, variables)),
        pivot_rule: PivotRule::Bland,
        feasibility_tolerance: policy.linear_program_tolerance,
        optimality_tolerance: policy.linear_program_tolerance,
        retain_history: false,
        ..SimplexOptions::default()
    };
    let mut largest = 0.0_f64;
    for (index, point) in source.points.rows().into_iter().enumerate() {
        // A source vertex that is also an exact target vertex lies in the target hull, so its distance is
        // exactly zero and it needs no program. Both exact row lists are sorted, so a binary search finds it.
        // A program would report the same zero up to the rounding of its weights.
        if target.nominal.binary_search(&source.nominal[index]).is_ok() {
            continue;
        }
        // A source vertex in the proven interior lies in the target hull too (see `proven_interior`).
        if interior.is_some_and(|interior| exact_model_inside(interior, &source.nominal[index])) {
            continue;
        }
        for j in 0..dimension {
            program.constraints.inequality_rhs[2 * j] = point[j];
            program.constraints.inequality_rhs[2 * j + 1] = -point[j];
        }
        work.solves += 1;
        let result = solve_linear_program(&program, &options)?;
        work.pivots = work.pivots.saturating_add(result.n_iterations);
        if result.status == OptimizationStatus::MaxIterations {
            return Err(unavailable(
                GeometryStatus::WorkLimit,
                "convex distance reached its simplex pivot cap",
            ));
        }
        if result.status != OptimizationStatus::Optimal
            || !result.success
            || result.feasible != Some(true)
        {
            return Err(unavailable(
                GeometryStatus::ArithmeticUnavailable,
                "rounded convex distance lacks an optimality certificate",
            ));
        }
        // Negative weights count as zero. A zero weight adds nothing to an exact sum, so only the positive
        // weights enter the rational reconstruction. A simplex vertex has at most `2 * dimension + 1` of them.
        let weights: Vec<(usize, BigRational)> = result
            .point
            .iter()
            .take(vertices)
            .enumerate()
            .filter(|(_, value)| value.max(0.0) > 0.0)
            .map(|(vertex, value)| (vertex, exact_float(*value)))
            .collect();
        let total: BigRational = weights.iter().map(|(_, weight)| weight).sum();
        if total <= exact_float(0.0) {
            return Err(unavailable(
                GeometryStatus::ArithmeticUnavailable,
                "convex distance has no positive barycentric weight",
            ));
        }
        let mut distance = exact_float(0.0);
        for j in 0..dimension {
            let fitted: BigRational = weights
                .iter()
                .map(|(vertex, weight)| weight * &target.nominal[*vertex][j])
                .sum::<BigRational>()
                / &total;
            distance = distance.max((&source.nominal[index][j] - fitted).abs());
        }
        largest = largest.max(rounded_projection(distance)?);
    }
    Ok(largest)
}

/// Select how a convex comparison builds the exact vertices of a planar region.
///
/// Both methods return the same sorted unique exact vertices when both complete. They differ in work,
/// in the work limit, and in which row systems take part in the conditioning test.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum PlanarVertexMethod {
    /// Solve every choice of `k` boundary rows for `k` free coordinates, and keep the solutions inside
    /// the region. This is the default. `maximum_combinations` caps the planned number of choices before any work.
    /// Every independent choice takes part in the conditioning test, also when its point lies outside the region.
    #[default]
    Enumeration,
    /// Build the vertices one cut row at a time from the corners of the envelope box (the double
    /// description method). The work follows the number of vertices, not the number of row choices.
    /// `maximum_combinations` caps the vertex classifications, the tested vertex pairs, and the
    /// conditioning checks as they occur. Only the row choices that define a returned vertex take part in
    /// the conditioning test. Tradeoff: a comparison that the enumeration reports as `WorkLimit` or
    /// `ArithmeticUnavailable` can complete, so a search can then converge on geometry.
    Incremental,
}

impl PlanarVertexMethod {
    /// Return the public option name used by every binding.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Enumeration => "enumeration",
            Self::Incremental => "incremental",
        }
    }

    /// Parse a public option name under the choice-name rule of `designopt_core::choice_names`. Unknown names return an input error.
    pub fn parse(name: &str) -> RegionResult<Self> {
        match designopt_core::choice!(name, ["enumeration", "incremental"]) {
            Some("enumeration") => Ok(Self::Enumeration),
            Some("incremental") => Ok(Self::Incremental),
            _ => Err(RegionError::InvalidInput(
                "planar_vertex_method must be enumeration or incremental".into(),
            )),
        }
    }
}

/// State which geometric comparison produced the scalar change.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum GeometryMetric {
    /// Largest normalized displacement of corresponding box endpoints.
    BoxEndpoints,
    /// Symmetric maximum nearest-set distance using the largest absolute coordinate difference.
    ConvexHausdorff,
    /// Largest difference of the canonical rounded exposed-face rows, or one when the face rows do not
    /// correspond. This is a representation surrogate, not a Hausdorff distance.
    CornerExposedFaces,
    /// Convention: zero for two empty convex sets and one when only one set is empty.
    EmptySetConvention,
    /// A provider-defined metric. Inspect `provider_metric` and its work and tolerance evidence.
    ProviderDefined,
}

/// Complete or unavailable geometry evidence, independent of optional solver histories.
#[derive(Debug, Clone, Serialize)]
pub struct GeometryComparisonEvidence {
    /// Finite nonnegative normalized change, or None when the calculation could not complete.
    pub change: Option<f64>,
    /// True only when the requested comparison completed.
    pub complete: bool,
    /// Geometry failure status. None for complete comparisons.
    pub status: Option<GeometryStatus>,
    /// Comparison definition, including the explicit empty-set convention.
    pub metric: GeometryMetric,
    /// Planned convex-distance solves, one per source vertex in each direction, including both directions when symmetric.
    /// `maximum_linear_programs` caps this planned count before any solve.
    pub planned_linear_programs: usize,
    /// Actual solver calls, including an unsuccessful last call. A source vertex that is also an exact target vertex,
    /// or that keeps the rounding margin inside every half-space of a box or planar target, has distance zero and
    /// needs no call, so this count can be below the planned count.
    pub linear_programs: usize,
    /// Actual completed simplex pivots.
    pub linear_program_iterations: usize,
    /// Reconstructed vertices/intersections or partition pieces examined.
    /// With `PlanarVertexMethod::Incremental`, a planar region adds its vertex classifications, tested
    /// vertex pairs, and conditioning checks instead of its row choices.
    pub geometry_cells: usize,
    /// Numerical feasibility and optimality tolerance of convex distance solves, the
    /// `GeometryWorkPolicy::linear_program_tolerance` of a native comparison. None for other metrics.
    /// These solver settings do not establish exact equality or nominal containment.
    pub numerical_tolerance: Option<f64>,
    /// False for provider comparisons. Numeric native counters then describe no native work, not provider cost.
    pub native_work_applicable: bool,
    /// Provider metric name for custom geometry, otherwise None.
    pub provider_metric: Option<String>,
    /// Provider-reported work. None means it supplied no work evidence.
    pub provider_work: Option<crate::DynamicWorkEvidence>,
}

/// Count completed comparison work without storing dense solver histories.
#[derive(Default)]
struct ComparisonWork {
    planned: usize,
    solves: usize,
    pivots: usize,
    cells: usize,
}

/// Return the normalized change between two regions of the same domain, a finite nonnegative scalar.
///
/// Each region enters the comparison as its [`describe_geometry`] description, in coordinates normalized
/// to the domain and rounded to [`GeometryWorkPolicy::precision_digits`]. The rounding sets the comparison
/// resolution, so equal sets compare as zero. The [`GeometryMetric`] depends on the descriptions:
///
/// - Two box descriptions (boxes, pending hulls, uncut planar regions) compare their rounded endpoints
///   directly, without enumerating corners.
/// - Convex descriptions use the symmetric L-infinity Hausdorff distance. Each directed distance solves
///   one linear program per source vertex: the nearest convex combination of the target vertices. The
///   selected point is rebuilt in rational arithmetic, so a small nonzero residual does not round to
///   zero. The programs use Bland's pivot rule, which prevents cycling on the degenerate programs that
///   these distances produce but can need more pivots. Exact model-conversion checks run before the
///   rounded comparison. Two empty sets give zero, and one empty set gives one.
/// - Corner-removal regions compare their canonical exposed coordinate faces, including isolated
///   boundary pieces.
/// - A custom region uses its provider's comparison.
///
/// Work limits report [`GeometryStatus::WorkLimit`]; they never select a cheaper proof.
/// [`geometry_change_evidence`] returns the same comparison with its work counts.
///
/// # Errors
///
/// `InvalidInput` for different domains, an invalid policy, or a corner region compared with convex
/// geometry. Unavailable geometry with the status of an incomplete comparison, for example
/// [`GeometryStatus::MembershipTolerance`] for a positive configured membership tolerance of a vertex
/// comparison. Callback failures propagate unchanged.
pub fn geometry_change(
    prior: &Region,
    current: &Region,
    policy: &GeometryWorkPolicy,
) -> RegionResult<f64> {
    let evidence = geometry_change_evidence(prior, current, policy)?;
    match evidence.change {
        Some(change) if evidence.complete => Ok(change),
        _ => Err(unavailable(
            evidence
                .status
                .unwrap_or(GeometryStatus::CapabilityUnavailable),
            "geometry comparison did not produce a complete scalar result",
        )),
    }
}

/// Compare two regions as [`geometry_change`] does, and keep the actual work also when the comparison cannot complete.
///
/// A geometry failure returns `change` `None` with its status and `complete` false.
///
/// # Errors
///
/// Invalid inputs and callback failures.
pub fn geometry_change_evidence(
    prior: &Region,
    current: &Region,
    policy: &GeometryWorkPolicy,
) -> RegionResult<GeometryComparisonEvidence> {
    if let Some(dynamic) = prior.as_dynamic().or_else(|| current.as_dynamic()) {
        if prior.bounds() != current.bounds() {
            return Err(RegionError::InvalidInput(
                "geometry comparison domains must match".into(),
            ));
        }
        let counterpart = if prior.as_dynamic().is_some() {
            current
        } else {
            prior
        };
        let value = match dynamic.geometry_change(counterpart, policy) {
            Ok(value) => value,
            Err(RegionError::GeometryUnavailable { status, .. }) => {
                return Ok(GeometryComparisonEvidence {
                    change: None,
                    complete: false,
                    status: Some(status),
                    metric: GeometryMetric::ProviderDefined,
                    provider_metric: None,
                    provider_work: None,
                    numerical_tolerance: None,
                    native_work_applicable: false,
                    planned_linear_programs: 0,
                    linear_programs: 0,
                    linear_program_iterations: 0,
                    geometry_cells: 0,
                });
            }
            Err(error) => return Err(error),
        };
        return Ok(GeometryComparisonEvidence {
            change: value.change,
            complete: value.complete,
            status: value.status,
            metric: GeometryMetric::ProviderDefined,
            provider_metric: Some(value.metric),
            provider_work: value.work,
            numerical_tolerance: value.numerical_tolerance,
            native_work_applicable: false,
            planned_linear_programs: 0,
            linear_programs: 0,
            linear_program_iterations: 0,
            geometry_cells: 0,
        });
    }
    let mut work = ComparisonWork::default();
    let initial_metric = match (prior, current) {
        (Region::BoundingBox(_), Region::BoundingBox(_)) => GeometryMetric::BoxEndpoints,
        (Region::CornerRemoval(_), Region::CornerRemoval(_)) => GeometryMetric::CornerExposedFaces,
        _ => GeometryMetric::ConvexHausdorff,
    };
    let (change, status, metric) = match change_impl(prior, current, policy, &mut work) {
        Ok((value, metric)) => (Some(value), None, metric),
        Err(RegionError::GeometryUnavailable { status, .. }) => {
            (None, Some(status), initial_metric)
        }
        Err(error) => return Err(error),
    };
    Ok(GeometryComparisonEvidence {
        change,
        complete: status.is_none(),
        status,
        metric,
        planned_linear_programs: work.planned,
        linear_programs: work.solves,
        linear_program_iterations: work.pivots,
        geometry_cells: work.cells,
        numerical_tolerance: matches!(metric, GeometryMetric::ConvexHausdorff)
            .then_some(policy.linear_program_tolerance),
        native_work_applicable: true,
        provider_metric: None,
        provider_work: None,
    })
}

/// Return whether `proposed` lies inside `container`, proved for the whole set.
///
/// Box descriptions compare rounded normalized endpoints. Other convex descriptions solve the distance
/// programs of [`geometry_change`] and accept a proposed vertex whose distance to the container is at
/// most [`GeometryWorkPolicy::linear_program_tolerance`]. Exact model-conversion checks still reject
/// arithmetic that cannot represent the nominal equations reliably. Corner containment checks every
/// partition piece exactly. Different domains return false. An empty convex proposal is contained; a
/// nonempty proposal is not contained in an empty set.
///
/// # Errors
///
/// `InvalidInput` for an invalid policy or a corner region compared with convex geometry. Unavailable
/// geometry when the proof cannot complete. Callback failures propagate unchanged.
pub fn geometry_is_subset(
    proposed: &Region,
    container: &Region,
    policy: &GeometryWorkPolicy,
) -> RegionResult<bool> {
    policy.validate()?;
    if proposed.bounds() != container.bounds() {
        return Ok(false);
    }
    if std::ptr::eq(proposed, container) {
        return Ok(true);
    }
    if let (Some(inner), Some(outer)) = (box_description(proposed), box_description(container)) {
        let first = rounded_box(proposed.bounds(), inner, policy.precision_digits)?;
        let second = rounded_box(container.bounds(), outer, policy.precision_digits)?;
        return Ok((0..inner.dimension())
            .all(|j| second[[0, j]] <= first[[0, j]] && first[[1, j]] <= second[[1, j]]));
    }
    reject_membership_tolerance(proposed)?;
    reject_membership_tolerance(container)?;
    if let Some(dynamic) = proposed.as_dynamic() {
        return dynamic.geometry_is_subset(container, policy);
    }
    if container.as_dynamic().is_some() {
        return Err(unavailable(
            GeometryStatus::CapabilityUnavailable,
            "native geometry cannot prove containment in an opaque dynamic container",
        ));
    }
    match (proposed, container) {
        (Region::CornerRemoval(first), Region::CornerRemoval(second)) => {
            corner_subset(first, second, policy)
        }
        (Region::CornerRemoval(_), _) | (_, Region::CornerRemoval(_)) => Err(
            RegionError::InvalidInput("mixed corner/convex containment is unsupported".into()),
        ),
        _ => {
            check_coordinate_resolution(proposed, container)?;
            let mut work = ComparisonWork::default();
            let first = convex_polytope(proposed)?;
            let second = convex_polytope(container)?;
            let source = convex_vertices(proposed, &first, policy, &mut work)?;
            let target = convex_vertices(container, &second, policy, &mut work)?;
            if source.nrows() == 0 {
                return Ok(true);
            }
            if target.nrows() == 0 {
                return Ok(false);
            }
            let (source, _) = rounded_vertices(source, policy.precision_digits)?;
            let (target, target_radius) = rounded_vertices(target, policy.precision_digits)?;
            work.planned = source.nrows();
            check_work(
                work.planned,
                policy.maximum_linear_programs,
                "convex containment linear programs",
            )?;
            let interior = proven_interior(container, &second, target_radius.as_ref());
            Ok(
                directed_vertex_distance(&source, &target, interior.as_ref(), policy, &mut work)?
                    <= policy.linear_program_tolerance,
            )
        }
    }
}

/// Kind of description that a region enters the geometry comparisons with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum GeometryDescriptionKind {
    /// Rounded normalized box endpoints: bounding boxes, unfitted hulls, and planar regions without cuts.
    Box,
    /// Rounded normalized vertices of a convex set: fitted hulls and planar regions with cuts.
    Convex,
    /// Merged exposed coordinate faces of a corner-removal region.
    Corner,
}

impl GeometryDescriptionKind {
    /// Return the public kind name used by every binding: `"box"`, `"convex"`, or `"corner"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Box => "box",
            Self::Convex => "convex",
            Self::Corner => "corner",
        }
    }
}

/// Normalized description of one region, exactly as `geometry_change` and `geometry_is_subset` compare it.
///
/// Coordinates are normalized to the declared domain, `(x - lower) / width`, and rounded to
/// `GeometryWorkPolicy::precision_digits` decimal places with ties to even. Vertex and face rows are unique and
/// sorted in increasing lexicographic order.
#[derive(Debug, Clone, Serialize)]
pub struct GeometryDescription {
    /// Kind of the description, also when the description is incomplete.
    pub kind: GeometryDescriptionKind,
    /// Shape `(2, d)`: the lower and upper limits of the description in normalized coordinates. `Box`: equal to
    /// `boundary`. `Convex`: the columnwise minimum and maximum of the vertex rows. `Corner`: the plane coordinate
    /// of each face row updates the column of its face axis, and its other-axis limits update the other columns.
    /// None when the description is incomplete, or when `boundary` has no row (empty geometry).
    pub bounds: Option<Array2<f64>>,
    /// `Box`: the `(2, d)` matrix of the rounded lower and upper endpoints. `Convex`: the `(n, d)` sorted unique
    /// rounded vertices. `Corner`: the `(n, 2d)` merged exposed-face rows of `corner_boundary_faces`: the
    /// zero-based face axis, the plane coordinate, then the lower limits and the upper limits of the other
    /// coordinates in increasing coordinate order. Zero rows describe complete empty geometry. None when incomplete.
    pub boundary: Option<Array2<f64>>,
    /// True when the description was built within the work and arithmetic limits.
    pub complete: bool,
    /// None when complete. Otherwise the status of the unavailable-geometry error that stopped the description.
    pub status: Option<GeometryStatus>,
}

/// Return the canonical normalized description of `region` that the geometry comparisons use.
///
/// One normalized format lets one metric compare different representations. A box enters a comparison
/// with convex geometry as its corners, and a convex set is the convex hull of its vertices, so redundant
/// points can be dropped without changing the set. Rounding to `policy.precision_digits` gives every path
/// one resolution, so rows that differ only by floating-point error become one row. The description
/// follows the steps of [`geometry_change`], so the record is exactly what the comparisons compare:
///
/// - a bounding box, an unfitted hull, and a planar region without cuts give `Box`: the fitted box, the pending
///   box, or the envelope; an uninitialized region gives its domain, the unit box;
/// - a fitted hull and a planar region with cuts give `Convex`, described by their vertices. A positive configured
///   membership tolerance gives `MembershipTolerance`. The planar reconstruction is limited by
///   `maximum_combinations` (`WorkLimit`) and by its exact model-conversion and arithmetic checks
///   (`ArithmeticUnavailable`). A region without vertices gives a complete `0 x d` boundary and no bounds;
///   a fitted hull gives its sample vertices, which the comparisons read in the same way;
/// - a corner-removal region gives `Corner`, its merged exposed faces, limited by `maximum_cells` (`WorkLimit`).
///
/// Every unavailable-geometry error of these steps (`RegionError::GeometryUnavailable`) gives an incomplete record:
/// `complete` false, `bounds` and `boundary` None, the kind of the attempted description, and the error status.
/// Defining coordinates that normalization cannot keep apart, or unrepresentable plane equations, give
/// an incomplete record with `ArithmeticUnavailable`.
///
/// # Errors
///
/// `InvalidInput` for an invalid policy or a dynamic region. Every other error of the steps propagates unchanged.
pub fn describe_geometry(
    region: &Region,
    policy: &GeometryWorkPolicy,
) -> RegionResult<GeometryDescription> {
    policy.validate()?;
    if region.as_dynamic().is_some() {
        return Err(RegionError::InvalidInput(
            "dynamic regions have no native geometry description".into(),
        ));
    }
    let endpoints = box_description(region);
    let kind = match (endpoints, region) {
        (Some(_), _) => GeometryDescriptionKind::Box,
        (None, Region::CornerRemoval(_)) => GeometryDescriptionKind::Corner,
        (None, _) => GeometryDescriptionKind::Convex,
    };
    // The steps and their order are those of `change_impl`, with the region in both roles.
    let boundary = match (endpoints, region) {
        (Some(bounds), _) => rounded_box(region.bounds(), bounds, policy.precision_digits),
        (None, Region::CornerRemoval(corner)) => reject_membership_tolerance(region)
            .and_then(|()| corner_faces(corner, policy, &mut ComparisonWork::default())),
        (None, _) => reject_membership_tolerance(region).and_then(|()| {
            check_coordinate_resolution(region, region)?;
            let polytope = convex_polytope(region)?;
            let vertices =
                convex_vertices(region, &polytope, policy, &mut ComparisonWork::default())?;
            Ok(rounded_vertices(vertices, policy.precision_digits)?
                .0
                .points)
        }),
    };
    let boundary = match boundary {
        Ok(boundary) => boundary,
        Err(RegionError::GeometryUnavailable { status, .. }) => {
            return Ok(GeometryDescription {
                kind,
                bounds: None,
                boundary: None,
                complete: false,
                status: Some(status),
            });
        }
        Err(error) => return Err(error),
    };
    let bounds = match kind {
        GeometryDescriptionKind::Box => Some(boundary.clone()),
        GeometryDescriptionKind::Convex => vertex_bounds(&boundary),
        GeometryDescriptionKind::Corner => face_bounds(&boundary),
    };
    Ok(GeometryDescription {
        kind,
        bounds,
        boundary: Some(boundary),
        complete: true,
        status: None,
    })
}

/// Return the `(2, d)` columnwise minimum and maximum of vertex rows, or None for zero rows.
fn vertex_bounds(vertices: &Array2<f64>) -> Option<Array2<f64>> {
    if vertices.nrows() == 0 {
        return None;
    }
    let mut bounds = Array2::zeros((2, vertices.ncols()));
    for (j, column) in vertices.columns().into_iter().enumerate() {
        bounds[[0, j]] = column.fold(f64::INFINITY, |low, &value| low.min(value));
        bounds[[1, j]] = column.fold(f64::NEG_INFINITY, |high, &value| high.max(value));
    }
    Some(bounds)
}

/// Return the `(2, d)` limits of corner face rows `[axis, plane, other lower, other upper]`, or None for zero rows.
///
/// The plane coordinate of each row updates the lower and upper limit of its axis column. Its other-axis lower and
/// upper limits update the other columns, in increasing coordinate order.
fn face_bounds(faces: &Array2<f64>) -> Option<Array2<f64>> {
    if faces.nrows() == 0 {
        return None;
    }
    let dimension = faces.ncols() / 2;
    let mut bounds = Array2::zeros((2, dimension));
    bounds.row_mut(0).fill(f64::INFINITY);
    bounds.row_mut(1).fill(f64::NEG_INFINITY);
    for face in faces.rows() {
        // The axis column holds a small exact integer, so the conversion is exact.
        let axis = face[0] as usize;
        let mut update = |column: usize, low: f64, high: f64| {
            bounds[[0, column]] = bounds[[0, column]].min(low);
            bounds[[1, column]] = bounds[[1, column]].max(high);
        };
        update(axis, face[1], face[1]);
        for (k, column) in (0..dimension).filter(|&column| column != axis).enumerate() {
            update(column, face[2 + k], face[1 + dimension + k]);
        }
    }
    Some(bounds)
}

/// Select the real set comparison and return its scalar and metric identity.
fn change_impl(
    prior: &Region,
    current: &Region,
    policy: &GeometryWorkPolicy,
    work: &mut ComparisonWork,
) -> RegionResult<(f64, GeometryMetric)> {
    if prior.bounds() != current.bounds() {
        return Err(RegionError::InvalidInput(
            "geometry comparison domains must match".into(),
        ));
    }
    policy.validate()?;
    if let (Some(first), Some(second)) = (box_description(prior), box_description(current)) {
        let first = rounded_box(prior.bounds(), first, policy.precision_digits)?;
        let second = rounded_box(current.bounds(), second, policy.precision_digits)?;
        return Ok((
            first
                .iter()
                .zip(&second)
                .fold(0.0_f64, |largest, (&a, &b)| largest.max((a - b).abs())),
            GeometryMetric::BoxEndpoints,
        ));
    }
    reject_membership_tolerance(prior)?;
    reject_membership_tolerance(current)?;
    match (prior, current) {
        (Region::CornerRemoval(first), Region::CornerRemoval(second)) => {
            let first = corner_faces(first, policy, work)?;
            let second = corner_faces(second, policy, work)?;
            let change = if first.nrows() != second.nrows() || first.column(0) != second.column(0) {
                1.0
            } else {
                first
                    .iter()
                    .zip(&second)
                    .fold(0.0_f64, |largest, (&a, &b)| largest.max((a - b).abs()))
            };
            Ok((change, GeometryMetric::CornerExposedFaces))
        }
        (Region::CornerRemoval(_), _) | (_, Region::CornerRemoval(_)) => Err(
            RegionError::InvalidInput("mixed corner/convex comparison is unsupported".into()),
        ),
        _ => {
            check_coordinate_resolution(prior, current)?;
            let first = convex_polytope(prior)?;
            let second = convex_polytope(current)?;
            let source = convex_vertices(prior, &first, policy, work)?;
            let target = convex_vertices(current, &second, policy, work)?;
            if source.nrows() == 0 || target.nrows() == 0 {
                return Ok((
                    if source.nrows() == target.nrows() {
                        0.0
                    } else {
                        1.0
                    },
                    GeometryMetric::EmptySetConvention,
                ));
            }
            let (source, source_radius) = rounded_vertices(source, policy.precision_digits)?;
            let (target, target_radius) = rounded_vertices(target, policy.precision_digits)?;
            work.planned = source.nrows().checked_add(target.nrows()).ok_or_else(|| {
                unavailable(GeometryStatus::WorkLimit, "convex solve count overflowed")
            })?;
            check_work(
                work.planned,
                policy.maximum_linear_programs,
                "symmetric convex linear programs",
            )?;
            let inside_current = proven_interior(current, &second, target_radius.as_ref());
            let inside_prior = proven_interior(prior, &first, source_radius.as_ref());
            let forward =
                directed_vertex_distance(&source, &target, inside_current.as_ref(), policy, work)?;
            let reverse =
                directed_vertex_distance(&target, &source, inside_prior.as_ref(), policy, work)?;
            Ok((forward.max(reverse), GeometryMetric::ConvexHausdorff))
        }
    }
}

/// Store nominal convex half-spaces and their containing bounds in domain unit coordinates.
struct ConvexPolytope {
    bounds: DesignBox,
    normals: Vec<Array1<f64>>,
    offsets: Vec<f64>,
    nominal: ExactPolytope,
}

/// Preserve the bounded nominal plane equations before any coordinate or coefficient conversion.
#[derive(PartialEq, Eq)]
struct ExactPolytope {
    lower: Vec<BigRational>,
    upper: Vec<BigRational>,
    normals: Vec<Vec<BigRational>>,
    offsets: Vec<BigRational>,
}

/// Normalize finite envelope coordinates and construct the defining inequalities without an envelope approximation.
fn convex_polytope(region: &Region) -> RegionResult<ConvexPolytope> {
    let envelope = match region {
        Region::Planar(planar) => planar.membership_box().unwrap(),
        Region::BoundingBox(bounded) => bounded.membership_box().ok_or_else(|| {
            unavailable(
                GeometryStatus::CapabilityUnavailable,
                "convex box membership certificate is unavailable",
            )
        })?,
        _ => comparison_envelope(region),
    };
    let unit = region
        .bounds()
        .unit_coordinates(envelope.as_array().view())?;
    let bounds = DesignBox::new(unit.row(0).to_owned(), unit.row(1).to_owned())?;
    let mut result = ConvexPolytope {
        bounds,
        normals: Vec::new(),
        offsets: Vec::new(),
        nominal: exact_normalized_box(region.bounds(), envelope),
    };
    match region {
        Region::BoundingBox(_) => (),
        Region::ConvexHull(hull) => {
            for facet in hull.facets() {
                result
                    .nominal
                    .normals
                    .push(facet.normal.iter().map(|&x| exact_float(x)).collect());
                result.nominal.offsets.push(exact_float(facet.offset));
                result.normals.push(facet.normal.clone());
                result.offsets.push(facet.offset);
            }
        }
        Region::Planar(planar) => {
            let domain_lower: Vec<_> = region
                .bounds()
                .lower()
                .iter()
                .map(|&x| exact_float(x))
                .collect();
            let widths: Vec<_> = region
                .bounds()
                .upper()
                .iter()
                .enumerate()
                .map(|(j, &x)| exact_float(x) - &domain_lower[j])
                .collect();
            let mut exact = ExactPolytope {
                lower: envelope
                    .lower()
                    .iter()
                    .enumerate()
                    .map(|(j, &x)| (exact_float(x) - &domain_lower[j]) / &widths[j])
                    .collect(),
                upper: envelope
                    .upper()
                    .iter()
                    .enumerate()
                    .map(|(j, &x)| (exact_float(x) - &domain_lower[j]) / &widths[j])
                    .collect(),
                normals: Vec::new(),
                offsets: Vec::new(),
            };
            for cut in planar.cuts() {
                let direction = cut.direction();
                let normal = -(&direction * &region.bounds().lengths());
                if normal.iter().any(|value| !value.is_finite())
                    || normal
                        .iter()
                        .zip(&direction)
                        .any(|(&a, &b)| a == 0.0 && b != 0.0)
                {
                    return Err(unavailable(
                        GeometryStatus::ArithmeticUnavailable,
                        "normalized plane direction is unrepresentable",
                    ));
                }
                let scale = normal
                    .iter()
                    .fold(0.0_f64, |maximum, &value| maximum.max(value.abs()));
                let exact_offset = exact_plane_offset(
                    direction.view(),
                    region.bounds().lower().view(),
                    cut.anchor().view(),
                );
                let physical_offset = rounded_projection(exact_offset.clone())?;
                let offset = physical_offset / scale;
                let scaled = &normal / scale;
                if scale == 0.0
                    || !offset.is_finite()
                    || (offset == 0.0 && physical_offset != 0.0)
                    || scaled
                        .iter()
                        .zip(&normal)
                        .any(|(&value, &original)| value == 0.0 && original != 0.0)
                {
                    return Err(unavailable(
                        GeometryStatus::ArithmeticUnavailable,
                        "normalized plane offset is unavailable",
                    ));
                }
                exact.normals.push(
                    direction
                        .iter()
                        .enumerate()
                        .map(|(j, &x)| -exact_float(x) * &widths[j] / exact_float(scale))
                        .collect(),
                );
                exact.offsets.push(exact_offset / exact_float(scale));
                result.normals.push(scaled);
                result.offsets.push(offset);
            }
            result.nominal = exact;
        }
        Region::Dynamic(_) => {
            return Err(unavailable(
                GeometryStatus::CapabilityUnavailable,
                "opaque dynamic geometry cannot be reconstructed as a native convex polytope",
            ));
        }
        Region::CornerRemoval(_) => {
            return Err(RegionError::InvalidInput(
                "corner geometry is not convex".into(),
            ));
        }
    }
    Ok(result)
}

/// Keep rounded solver rows and their aligned exact nominal vertices.
struct ConvexVertices {
    points: Array2<f64>,
    nominal: Vec<Vec<BigRational>>,
}

impl ConvexVertices {
    /// Project finite normalized rational vertices once. Retain every exact row for zero-distance proofs.
    /// Empty rows use the supplied dimension. Distinct exact vertices remain separate even if their projections agree.
    fn new(mut nominal: Vec<Vec<BigRational>>, dimension: usize) -> RegionResult<Self> {
        nominal.sort();
        nominal.dedup();
        let values = nominal
            .iter()
            .flat_map(|row| row.iter().cloned())
            .map(rounded_projection)
            .collect::<RegionResult<Vec<_>>>()?;
        let points = Array2::from_shape_vec((nominal.len(), dimension), values)
            .map_err(|error| RegionError::InvalidInput(error.to_string()))?;
        Ok(Self { points, nominal })
    }

    /// Return the number of exact source vertices, including coincident binary64 projections.
    fn nrows(&self) -> usize {
        self.nominal.len()
    }
}

/// Express a finite bounded box exactly in a positive-width domain's unit coordinates.
/// Return exact bounds and no additional half-spaces.
fn exact_normalized_box(domain: &DesignBox, envelope: &DesignBox) -> ExactPolytope {
    let lower = exact_unit_point(domain, envelope.lower().view());
    let upper = exact_unit_point(domain, envelope.upper().view());
    ExactPolytope {
        lower,
        upper,
        normals: Vec::new(),
        offsets: Vec::new(),
    }
}

/// Normalize one finite matching-dimensional physical point without losing defining coordinate differences.
fn exact_unit_point(domain: &DesignBox, point: ArrayView1<'_, f64>) -> Vec<BigRational> {
    point
        .iter()
        .enumerate()
        .map(|(j, &x)| {
            (exact_float(x) - exact_float(domain.lower()[j]))
                / (exact_float(domain.upper()[j]) - exact_float(domain.lower()[j]))
        })
        .collect()
}

/// Retain actual normalized vertices and certify any projected planar model before solver use.
/// Boxes keep their direct corner path. Hulls retain their actual vertices.
fn convex_vertices(
    region: &Region,
    polytope: &ConvexPolytope,
    policy: &GeometryWorkPolicy,
    work: &mut ComparisonWork,
) -> RegionResult<ConvexVertices> {
    if let Region::ConvexHull(hull) = region
        && hull.is_fitted()
    {
        let vertices = hull
            .vertices()
            .rows()
            .into_iter()
            .map(|row| exact_unit_point(region.bounds(), row))
            .collect();
        return ConvexVertices::new(vertices, region.bounds().dimension());
    }
    if polytope.normals.is_empty() {
        {
            let exact = &polytope.nominal;
            let tolerance = exact_float(MODEL_ERROR_TOLERANCE);
            for j in 0..exact.lower.len() {
                if (&exact.lower[j] - exact_float(polytope.bounds.lower()[j])).abs() > tolerance
                    || (&exact.upper[j] - exact_float(polytope.bounds.upper()[j])).abs() > tolerance
                {
                    return Err(model_conversion_error());
                }
            }
        }
        let active: Vec<usize> = (0..polytope.bounds.dimension())
            .filter(|&j| polytope.nominal.lower[j] != polytope.nominal.upper[j])
            .collect();
        let corners = corner_count(active.len())?;
        check_work(corners, policy.maximum_cells, "convex box vertices")?;
        check_matrix_allocation(corners, polytope.bounds.dimension())?;
        work.cells = work.cells.saturating_add(corners);
        let vertices = (0..corners)
            .map(|i| {
                (0..polytope.bounds.dimension())
                    .map(|j| {
                        if active
                            .iter()
                            .position(|&axis| axis == j)
                            .is_none_or(|axis| (i >> axis) & 1 == 0)
                        {
                            polytope.nominal.lower[j].clone()
                        } else {
                            polytope.nominal.upper[j].clone()
                        }
                    })
                    .collect()
            })
            .collect();
        return ConvexVertices::new(vertices, polytope.bounds.dimension());
    }
    // A planar region keeps the exact vertices of its last description. The rows depend only on the domain,
    // the envelope, and the cuts, so equal keys give the same rows. A reuse runs the work checks again and
    // adds the stored work count, so the limits and `geometry_cells` are those of a new run of the same method.
    // Each method has its own key, because the two methods count work differently.
    let planar = match region {
        Region::Planar(planar) => Some(planar),
        _ => None,
    };
    let method = policy.planar_vertex_method;
    if let Some(planar) = planar
        && let Some(cached) = planar.vertex_cache().borrow().as_ref()
        && cached.method == method
        && cached.bounds == *planar.bounds()
        && Some(&cached.envelope) == planar.membership_box()
        && cached.cuts.as_slice() == planar.cuts()
    {
        check_work(
            cached.count,
            policy.maximum_combinations,
            "exact planar reconstruction and model validation",
        )?;
        check_matrix_allocation(cached.count, polytope.bounds.dimension())?;
        work.cells = work.cells.saturating_add(cached.cells);
        return ConvexVertices::new(cached.rows.clone(), polytope.bounds.dimension());
    }
    let cells_before = work.cells;
    let nominal = &polytope.nominal;
    let projected = ExactPolytope {
        lower: polytope
            .bounds
            .lower()
            .iter()
            .map(|&x| exact_float(x))
            .collect(),
        upper: polytope
            .bounds
            .upper()
            .iter()
            .map(|&x| exact_float(x))
            .collect(),
        normals: polytope
            .normals
            .iter()
            .map(|normal| normal.iter().map(|&x| exact_float(x)).collect())
            .collect(),
        offsets: polytope.offsets.iter().map(|&x| exact_float(x)).collect(),
    };
    let system = ExactBoundarySystem::new(nominal);
    let projected_system = (nominal != &projected).then(|| ExactBoundarySystem::new(&projected));
    // Each method returns the vertices of the nominal system and, when the projection changed the model,
    // of the projected system, with the work count of the work-limit check.
    let (count, vertices, projected_vertices) = match method {
        PlanarVertexMethod::Enumeration => {
            let count = system
                .cell_count()?
                .checked_add(match &projected_system {
                    Some(system) => system.cell_count()?,
                    None => 0,
                })
                .ok_or_else(|| {
                    unavailable(
                        GeometryStatus::WorkLimit,
                        "planar validation work overflowed",
                    )
                })?;
            check_work(
                count,
                policy.maximum_combinations,
                "exact planar reconstruction and model validation",
            )?;
            check_matrix_allocation(count, polytope.bounds.dimension())?;
            let vertices = exact_model_vertices(nominal, &system, work)?;
            let projected_vertices = projected_system
                .map(|system| exact_model_vertices(&projected, &system, work))
                .transpose()?;
            (count, vertices, projected_vertices)
        }
        PlanarVertexMethod::Incremental => {
            let mut budget = IncrementalWork {
                used: 0,
                limit: policy.maximum_combinations,
            };
            let vertices = incremental_model_vertices(nominal, &system, &mut budget, work)?;
            let projected_vertices = projected_system
                .map(|system| incremental_model_vertices(&projected, &system, &mut budget, work))
                .transpose()?;
            (budget.used, vertices, projected_vertices)
        }
    };
    if let Some(projected_vertices) = projected_vertices {
        // A pairing of every vertex in both directions bounds the distance between their convex hulls.
        // Exact lexicographic pairing is sufficient, but may conservatively reject a close unpaired representation.
        let tolerance = exact_float(MODEL_ERROR_TOLERANCE);
        if vertices.len() != projected_vertices.len()
            || vertices
                .iter()
                .zip(&projected_vertices)
                .any(|(nominal, projected)| {
                    nominal
                        .iter()
                        .zip(projected)
                        .any(|(a, b)| (a - b).abs() > tolerance)
                })
        {
            return Err(model_conversion_error());
        }
    }
    if let Some(planar) = planar
        && let Some(envelope) = planar.membership_box()
    {
        planar
            .vertex_cache()
            .replace(Some(Box::new(crate::cuts::PlanarVertexCache {
                bounds: planar.bounds().clone(),
                envelope: envelope.clone(),
                cuts: planar.cuts().to_vec(),
                method,
                rows: vertices.clone(),
                count,
                cells: work.cells.saturating_sub(cells_before),
            })));
    }
    ConvexVertices::new(vertices, polytope.bounds.dimension())
}

/// Keep a reduced exact boundary system after eliminating genuinely fixed physical coordinates.
struct ExactBoundarySystem {
    active: Vec<usize>,
    normals: Vec<Vec<BigRational>>,
    offsets: Vec<BigRational>,
    inconsistent: bool,
}

impl ExactBoundarySystem {
    /// Reduce finite rational inequalities without rounding fixed-coordinate contributions.
    /// The returned system includes every active coordinate bound and every nonconstant plane.
    fn new(model: &ExactPolytope) -> Self {
        let active: Vec<usize> = (0..model.lower.len())
            .filter(|&j| model.lower[j] != model.upper[j])
            .collect();
        let k = active.len();
        let zero = exact_float(0.0);
        let mut result = Self {
            active,
            normals: Vec::new(),
            offsets: Vec::new(),
            inconsistent: false,
        };
        for (axis, &j) in result.active.iter().enumerate() {
            let mut lower = vec![zero.clone(); k];
            lower[axis] = exact_float(-1.0);
            let mut upper = vec![zero.clone(); k];
            upper[axis] = exact_float(1.0);
            result.normals.push(lower);
            result.offsets.push(-&model.lower[j]);
            result.normals.push(upper);
            result.offsets.push(model.upper[j].clone());
        }
        for (normal, offset) in model.normals.iter().zip(&model.offsets) {
            let mut rhs = offset.clone();
            for (j, coefficient) in normal.iter().enumerate() {
                if model.lower[j] == model.upper[j] {
                    rhs -= coefficient * &model.lower[j];
                }
            }
            let reduced: Vec<_> = result.active.iter().map(|&j| normal[j].clone()).collect();
            if reduced.iter().all(|value| value == &zero) {
                result.inconsistent |= rhs < zero;
            } else {
                result.normals.push(reduced);
                result.offsets.push(rhs);
            }
        }
        result
    }

    /// Count complete intersection work, including one examined fixed point.
    /// A constant inconsistent inequality needs no boundary reconstruction.
    fn cell_count(&self) -> RegionResult<usize> {
        if self.active.is_empty() {
            Ok(1)
        } else if self.inconsistent {
            Ok(0)
        } else {
            combination_count(self.normals.len(), self.active.len())
        }
    }
}

/// Enumerate every independent boundary intersection and classify it against exact nominal inequalities.
/// Return sorted unique rational vertices, including fixed points and lower-dimensional bounded intersections.
/// Nearly singular full-rank systems remain unavailable under the established numerical conditioning policy.
fn exact_model_vertices(
    model: &ExactPolytope,
    system: &ExactBoundarySystem,
    work: &mut ComparisonWork,
) -> RegionResult<Vec<Vec<BigRational>>> {
    if system.active.is_empty() {
        work.cells = work.cells.saturating_add(1);
        return Ok(if exact_model_inside(model, &model.lower) {
            vec![model.lower.clone()]
        } else {
            Vec::new()
        });
    }
    if system.inconsistent {
        return Ok(Vec::new());
    }
    let k = system.active.len();
    let mut indices: Vec<usize> = (0..k).collect();
    let mut rows = Vec::new();
    loop {
        work.cells = work.cells.saturating_add(1);
        if let Some(solution) = exact_boundary_intersection(system, &indices) {
            check_conditioning(system, &indices)?;
            let mut point = model.lower.clone();
            for (axis, &j) in system.active.iter().enumerate() {
                point[j] = solution[axis].clone();
            }
            if exact_model_inside(model, &point) {
                rows.push(point);
            }
        }
        if !advance_combination(&mut indices, system.normals.len()) {
            break;
        }
    }
    rows.sort();
    rows.dedup();
    Ok(rows)
}

/// Reject one independent choice of `k` boundary rows whose binary64 matrix is nearly singular.
///
/// Inputs are the reduced system and `k` row indices whose exact normals are independent.
/// The rows are rounded to binary64 values, and the smallest singular value of the `k x k` matrix must exceed
/// `256 * eps * k^1.5`. A smaller value returns `ArithmeticUnavailable`: the rounded rows then cannot
/// represent the vertex of the exact rows reliably. This is the numerical conditioning policy of both vertex methods.
fn check_conditioning(system: &ExactBoundarySystem, indices: &[usize]) -> RegionResult<()> {
    let k = indices.len();
    let tolerance = 256.0 * f64::EPSILON * (k as f64).powf(1.5);
    let entries = indices
        .iter()
        .flat_map(|&i| system.normals[i].iter().cloned())
        .map(rounded_projection)
        .collect::<RegionResult<Vec<_>>>()?;
    let matrix = DMatrix::from_row_slice(k, k, &entries);
    if matrix.svd(false, false).singular_values[k - 1] <= tolerance {
        return Err(unavailable(
            GeometryStatus::ArithmeticUnavailable,
            "a convex boundary system is nearly singular",
        ));
    }
    Ok(())
}

/// Count the work units of the incremental vertex method against `maximum_combinations`.
struct IncrementalWork {
    /// Work units used so far, over the nominal and the projected system of one region.
    used: usize,
    /// `maximum_combinations` of the policy. None disables the cap.
    limit: Option<usize>,
}

impl IncrementalWork {
    /// Add `units` to the used work and to `geometry_cells`, and return `WorkLimit` above the cap.
    fn charge(&mut self, units: usize, work: &mut ComparisonWork) -> RegionResult<()> {
        self.used = self.used.saturating_add(units);
        work.cells = work.cells.saturating_add(units);
        check_work(
            self.used,
            self.limit,
            "incremental planar vertex construction",
        )
    }
}

/// Return whether every row in the bit set `subset` is also in the bit set `set`.
fn contains_rows(set: &[u64], subset: &[u64]) -> bool {
    set.iter().zip(subset).all(|(a, b)| a & b == *b)
}

/// Build the exact vertices of a reduced boundary system one cut row at a time (the double description method).
///
/// Inputs: the nominal model, its reduced system, the work budget, and the comparison counters.
/// Output: the sorted unique rational vertices in full coordinates, as [`exact_model_vertices`] returns them
/// when it completes. An empty list means an empty region. Errors: `WorkLimit` above the budget, and
/// `ArithmeticUnavailable` when a row choice that defines a returned vertex is nearly singular ([`check_conditioning`]).
///
/// Behavior: the method starts from the `2^k` corners of the envelope box. Each corner knows its tight rows,
/// the `k` box rows that hold with equality. Then it inserts one cut row at a time:
/// 1. Classify each vertex by its exact slack `offset - normal · v`: positive, zero, or negative.
/// 2. Keep the vertices with a nonnegative slack. A zero slack adds the new row to the tight rows.
/// 3. For each pair of a positive and a negative vertex that are adjacent, add the point where their edge
///    meets the plane, with the common tight rows and the new row as its tight rows.
///
/// After the last row, every independent choice of `k` tight rows of each vertex takes the conditioning test.
///
/// Theory: a bounded polytope is the convex hull of its vertices, so the cut `a · v <= b` keeps the old vertices
/// with `a · v <= b`, and its new vertices lie on the edges that cross the plane. An edge meets the plane once,
/// inside the edge, so no new vertex repeats an old one. Two vertices are adjacent when no third vertex is tight
/// on all their common tight rows (the combinatorial adjacency test). This test is exact also for degenerate
/// vertices, which have more than `k` tight rows. The common rows of adjacent vertices need at least `k - 1`
/// rows, which gives a cheap first filter. All arithmetic is rational, so the returned vertices are the
/// feasible intersections of `k` independent boundary rows, which are the vertices of the enumeration.
/// The work grows with the vertex count and the tested pairs, not with the `C(rows, k)` row choices.
/// Limit: an intermediate polytope can have more vertices than the final one, so the work depends on the row order.
fn incremental_model_vertices(
    model: &ExactPolytope,
    system: &ExactBoundarySystem,
    budget: &mut IncrementalWork,
    work: &mut ComparisonWork,
) -> RegionResult<Vec<Vec<BigRational>>> {
    if system.active.is_empty() {
        budget.charge(1, work)?;
        return Ok(if exact_model_inside(model, &model.lower) {
            vec![model.lower.clone()]
        } else {
            Vec::new()
        });
    }
    if system.inconsistent {
        return Ok(Vec::new());
    }
    let k = system.active.len();
    let row_count = system.normals.len();
    let words = row_count.div_ceil(64);
    let zero = exact_float(0.0);
    // The first `2 * k` rows are the box rows: row `2a` is `-y[a] <= -lower[a]`, and row `2a + 1` is `y[a] <= upper[a]`.
    let corners = corner_count(k)?;
    budget.charge(corners, work)?;
    let mut points: Vec<Vec<BigRational>> = Vec::with_capacity(corners);
    let mut tight: Vec<Vec<u64>> = Vec::with_capacity(corners);
    for corner in 0..corners {
        let mut point = Vec::with_capacity(k);
        let mut rows = vec![0_u64; words];
        for axis in 0..k {
            let at_upper = (corner >> axis) & 1 == 1;
            let row = 2 * axis + usize::from(at_upper);
            point.push(if at_upper {
                system.offsets[row].clone()
            } else {
                -&system.offsets[row]
            });
            rows[row / 64] |= 1 << (row % 64);
        }
        points.push(point);
        tight.push(rows);
    }
    for row in 2 * k..row_count {
        let normal = &system.normals[row];
        budget.charge(points.len(), work)?;
        // Step 1: the exact slack of every vertex.
        let slack: Vec<BigRational> = points
            .iter()
            .map(|point| {
                normal
                    .iter()
                    .zip(point)
                    .fold(system.offsets[row].clone(), |total, (a, x)| total - a * x)
            })
            .collect();
        let positive: Vec<usize> = (0..points.len()).filter(|&i| slack[i] > zero).collect();
        let negative: Vec<usize> = (0..points.len()).filter(|&i| slack[i] < zero).collect();
        // Step 2: keep the vertices on the kept side. A vertex on the plane gets the new tight row.
        let mut next_points = Vec::new();
        let mut next_tight = Vec::new();
        for i in 0..points.len() {
            if slack[i] >= zero {
                let mut rows = tight[i].clone();
                if slack[i] == zero {
                    rows[row / 64] |= 1 << (row % 64);
                }
                next_points.push(points[i].clone());
                next_tight.push(rows);
            }
        }
        // Step 3: one new vertex on each edge that crosses the plane.
        if !positive.is_empty() && !negative.is_empty() {
            budget.charge(positive.len().saturating_mul(negative.len()), work)?;
            for &inside in &positive {
                for &outside in &negative {
                    let common: Vec<u64> = tight[inside]
                        .iter()
                        .zip(&tight[outside])
                        .map(|(a, b)| a & b)
                        .collect();
                    let shared = common.iter().map(|rows| rows.count_ones()).sum::<u32>();
                    if (shared as usize) + 1 < k {
                        continue;
                    }
                    let adjacent = (0..points.len()).all(|other| {
                        other == inside
                            || other == outside
                            || !contains_rows(&tight[other], &common)
                    });
                    if !adjacent {
                        continue;
                    }
                    let fraction = &slack[inside] / (&slack[inside] - &slack[outside]);
                    let point = points[inside]
                        .iter()
                        .zip(&points[outside])
                        .map(|(a, b)| a + &fraction * (b - a))
                        .collect();
                    let mut rows = common;
                    rows[row / 64] |= 1 << (row % 64);
                    next_points.push(point);
                    next_tight.push(rows);
                }
            }
        }
        points = next_points;
        tight = next_tight;
        if points.is_empty() {
            return Ok(Vec::new());
        }
    }
    // Conditioning test of every independent choice of `k` tight rows that defines a returned vertex.
    for rows in &tight {
        let members: Vec<usize> = (0..row_count)
            .filter(|&row| (rows[row / 64] >> (row % 64)) & 1 == 1)
            .collect();
        let mut choice: Vec<usize> = (0..k).collect();
        loop {
            budget.charge(1, work)?;
            let indices: Vec<usize> = choice.iter().map(|&i| members[i]).collect();
            if exact_boundary_intersection(system, &indices).is_some() {
                check_conditioning(system, &indices)?;
            }
            if !advance_combination(&mut choice, members.len()) {
                break;
            }
        }
    }
    let mut rows: Vec<Vec<BigRational>> = points
        .into_iter()
        .map(|reduced| {
            let mut point = model.lower.clone();
            for (axis, &j) in system.active.iter().enumerate() {
                point[j] = reduced[axis].clone();
            }
            point
        })
        .collect();
    debug_assert!(rows.iter().all(|point| exact_model_inside(model, point)));
    rows.sort();
    rows.dedup();
    Ok(rows)
}

/// Solve one square finite rational boundary system without coefficient or offset projection.
/// Return None exactly for dependent normals. Offsets do not change that rank decision.
fn exact_boundary_intersection(
    system: &ExactBoundarySystem,
    indices: &[usize],
) -> Option<Vec<BigRational>> {
    let k = indices.len();
    let zero = exact_float(0.0);
    let mut matrix: Vec<Vec<BigRational>> = indices
        .iter()
        .map(|&i| {
            let mut row = system.normals[i].clone();
            row.push(system.offsets[i].clone());
            row
        })
        .collect();
    for j in 0..k {
        let pivot = (j..k).find(|&i| matrix[i][j] != zero)?;
        matrix.swap(j, pivot);
        let diagonal = matrix[j][j].clone();
        for value in matrix[j].iter_mut().skip(j) {
            *value /= &diagonal;
        }
        let pivot_row = matrix[j].clone();
        for (i, row) in matrix.iter_mut().enumerate() {
            if i != j {
                let factor = row[j].clone();
                for (value, pivot_value) in row.iter_mut().zip(&pivot_row).skip(j) {
                    *value -= &factor * pivot_value;
                }
            }
        }
    }
    Some(matrix.into_iter().map(|row| row[k].clone()).collect())
}

/// Classify a finite exact point against every coordinate bound and every nominal retained half-space.
fn exact_model_inside(model: &ExactPolytope, point: &[BigRational]) -> bool {
    if point
        .iter()
        .enumerate()
        .any(|(j, x)| x < &model.lower[j] || x > &model.upper[j])
    {
        return false;
    }
    model
        .normals
        .iter()
        .zip(&model.offsets)
        .all(|(normal, offset)| {
            normal
                .iter()
                .zip(point)
                .fold(exact_float(0.0), |total, (a, b)| total + a * b)
                <= *offset
        })
}

/// Convert a validated finite binary input to its exact rational value.
fn exact_float(value: f64) -> BigRational {
    BigRational::from_float(value).expect("validated finite geometry coefficient")
}

/// Reject solver geometry whose finite-vertex certificate exceeds the reserved coordinate error allowance.
fn model_conversion_error() -> RegionError {
    unavailable(
        GeometryStatus::ArithmeticUnavailable,
        "plane coefficient conversion cannot certify bounded geometry within the supported coordinate tolerance",
    )
}

/// Form the exact plane offset sum(direction*(domain_lower-anchor)) without floating-point conversion.
/// All inputs are finite validated defining coordinates. Return a rational retained through model validation.
fn exact_plane_offset(
    direction: ArrayView1<'_, f64>,
    lower: ArrayView1<'_, f64>,
    anchor: ArrayView1<'_, f64>,
) -> BigRational {
    let mut exact = BigRational::from_integer(0.into());
    for (&normal, (&origin, &plane)) in direction.iter().zip(lower.iter().zip(anchor)) {
        exact += BigRational::from_float(normal).unwrap()
            * (BigRational::from_float(origin).unwrap() - BigRational::from_float(plane).unwrap());
    }
    exact
}

/// Convert an exact finite rational projection to f64, rejecting infinity and lost nonzero residuals.
fn rounded_projection(exact: BigRational) -> RegionResult<f64> {
    let nonzero = exact != BigRational::from_integer(0.into());
    match exact.to_f64() {
        Some(value) if value.is_finite() && (value != 0.0 || !nonzero) => Ok(value),
        _ => Err(unavailable(
            GeometryStatus::ArithmeticUnavailable,
            "exact geometry projection is outside the floating-point range",
        )),
    }
}

/// Return the envelope box that a geometry comparison reads for a region.
///
/// A bounding box gives its fitted box and a hull gives its evidence or pending box. These are their sampling
/// boxes without `sampling_box_slack`, which changes proposals only and so must not change a comparison.
/// Other regions give their sampling box.
fn comparison_envelope(region: &Region) -> &DesignBox {
    match region {
        Region::BoundingBox(bounded) => bounded.fitted_box(),
        Region::ConvexHull(hull) => hull.envelope(),
        _ => region.sampling_box(),
    }
}

/// Reject normalization that collapses distinct finite defining coordinates in either region.
fn check_coordinate_resolution(first: &Region, second: &Region) -> RegionResult<()> {
    let dimension = first.bounds().dimension();
    let mut physical = Vec::new();
    for region in [first, second] {
        let envelope = comparison_envelope(region);
        physical.push(envelope.lower().to_vec());
        physical.push(envelope.upper().to_vec());
        match region {
            Region::ConvexHull(hull) => {
                physical.extend(hull.vertices().rows().into_iter().map(|row| row.to_vec()))
            }
            Region::Planar(planar) => {
                physical.extend(planar.cuts().iter().map(|cut| cut.anchor().to_vec()))
            }
            _ => (),
        }
    }
    let samples = Array2::from_shape_vec(
        (physical.len(), dimension),
        physical.iter().flatten().copied().collect(),
    )
    .unwrap();
    let unit = first.bounds().unit_coordinates(samples.view())?;
    for j in 0..dimension {
        let mut pairs: Vec<(f64, f64)> = physical
            .iter()
            .enumerate()
            .map(|(i, row)| (row[j], unit[[i, j]]))
            .collect();
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        if pairs
            .windows(2)
            .any(|pair| pair[0].0 != pair[1].0 && pair[0].1 == pair[1].1)
        {
            return Err(unavailable(
                GeometryStatus::ArithmeticUnavailable,
                "distinct geometry coordinates collapse after domain normalization",
            ));
        }
    }
    Ok(())
}

/// Return the canonical rounded exposed-face rows of a corner-removal region.
///
/// Each row holds the zero-based face axis, the plane coordinate, then the lower and the upper limits of
/// the other coordinates, in unit-domain coordinates. The rows include isolated faces, edges, and points.
///
/// # Errors
///
/// `WorkLimit` when the partition exceeds [`GeometryWorkPolicy::maximum_cells`], checked before
/// allocation. `ArithmeticUnavailable` when normalization cannot keep distinct coordinates apart.
pub fn corner_boundary_faces(
    region: &CornerRemovalRegion,
    policy: &GeometryWorkPolicy,
) -> RegionResult<Array2<f64>> {
    corner_faces(region, policy, &mut ComparisonWork::default())
}

/// Reconstruct occupied cell boundaries and maximal isolated lower-dimensional pieces, then merge coplanar neighbors.
///
/// The faces of the last successful call are kept in the region with their description as the key (domain,
/// sampling box, cuts, and `precision_digits`). A call on the same description, also on a clone, runs the same
/// partition-size checks first, then adds the stored partition work to `work.cells` and returns the stored faces.
/// The faces and the work equal those of a new reconstruction, because both depend only on that description.
fn corner_faces(
    region: &CornerRemovalRegion,
    policy: &GeometryWorkPolicy,
    work: &mut ComparisonWork,
) -> RegionResult<Array2<f64>> {
    let axes = corner_axes(region.bounds(), &[region], false);
    let shape: Vec<usize> = axes.iter().map(|axis| (axis.len() - 1).max(1)).collect();
    let strata_shape: Vec<usize> = axes.iter().map(|axis| 2 * axis.len() - 1).collect();
    let cells = grid_count(&shape)?;
    let strata = grid_count(&strata_shape)?;
    let total = cells.checked_add(strata).ok_or_else(|| {
        unavailable(
            GeometryStatus::WorkLimit,
            "corner partition work overflowed",
        )
    })?;
    check_work(total, policy.maximum_cells, "corner comparison partition")?;
    if let Some(cached) = region.face_cache().borrow().as_ref()
        && cached.describes(region, policy.precision_digits)
    {
        work.cells += cached.cells;
        return Ok(cached.faces.clone());
    }
    let faces = corner_face_rows(region, policy, &axes, total, work)?;
    region
        .face_cache()
        .replace(Some(Box::new(crate::cuts::CornerFaceCache::new(
            region,
            policy.precision_digits,
            faces.clone(),
            total,
        ))));
    Ok(faces)
}

/// Return the canonical exposed-face rows of `corner_faces` for the partition `axes` of `region`.
///
/// `total` is the partition work, cells plus boundary strata, which the caller has checked against the cap.
/// Each examined cell and stratum adds one unit to `work.cells`, so a complete call adds `total` units.
fn corner_face_rows(
    region: &CornerRemovalRegion,
    policy: &GeometryWorkPolicy,
    axes: &[Vec<f64>],
    total: usize,
    work: &mut ComparisonWork,
) -> RegionResult<Array2<f64>> {
    let dimension = axes.len();
    let shape: Vec<usize> = axes.iter().map(|axis| (axis.len() - 1).max(1)).collect();
    let strata_shape: Vec<usize> = axes.iter().map(|axis| 2 * axis.len() - 1).collect();
    let cells = grid_count(&shape)?;
    let strata = total - cells;
    let unit = normalize_axes(region.bounds(), axes)?;
    let mut occupied = vec![false; cells];
    for (index, inside) in occupied.iter_mut().enumerate() {
        let cell = grid_index(index, &shape);
        let pieces: Vec<usize> = cell
            .iter()
            .enumerate()
            .map(|(j, &i)| if axes[j].len() > 1 { 2 * i + 1 } else { 0 })
            .collect();
        *inside = corner_piece_inside(region, axes, &pieces);
        work.cells += 1;
    }
    let strides = grid_strides(&shape);
    let mut faces = Vec::new();
    for (index, &inside) in occupied.iter().enumerate() {
        if !inside {
            continue;
        }
        let cell = grid_index(index, &shape);
        for axis in 0..dimension {
            for side in [0usize, 1] {
                let neighbor = if side == 0 {
                    if cell[axis] == 0 {
                        None
                    } else {
                        Some(index - strides[axis])
                    }
                } else if cell[axis] + 1 == shape[axis] {
                    None
                } else {
                    Some(index + strides[axis])
                };
                if neighbor.is_some_and(|neighbor| occupied[neighbor]) {
                    continue;
                }
                let mut low = Vec::new();
                let mut high = Vec::new();
                for j in 0..dimension {
                    low.push(unit[j][cell[j]]);
                    high.push(unit[j][(cell[j] + 1).min(unit[j].len() - 1)]);
                }
                let plane = unit[axis][(cell[axis] + side).min(unit[axis].len() - 1)];
                faces.push(face_row(axis, plane, &low, &high));
            }
        }
    }
    let mut retained = vec![false; strata];
    for (index, inside) in retained.iter_mut().enumerate() {
        *inside = corner_piece_inside(region, axes, &grid_index(index, &strata_shape));
        work.cells += 1;
    }
    let strides = grid_strides(&strata_shape);
    for (index, &inside) in retained.iter().enumerate() {
        if !inside {
            continue;
        }
        let piece = grid_index(index, &strata_shape);
        let mut fixed = None;
        let mut covered = false;
        for j in 0..dimension {
            if piece[j].is_multiple_of(2) {
                fixed.get_or_insert(j);
                if (piece[j] > 0 && retained[index - strides[j]])
                    || (piece[j] + 1 < strata_shape[j] && retained[index + strides[j]])
                {
                    covered = true;
                }
            }
        }
        if covered {
            continue;
        }
        if let Some(axis) = fixed {
            let low: Vec<f64> = (0..dimension).map(|j| unit[j][piece[j] / 2]).collect();
            let high: Vec<f64> = (0..dimension)
                .map(|j| unit[j][piece[j].div_ceil(2)])
                .collect();
            faces.push(face_row(axis, unit[axis][piece[axis] / 2], &low, &high));
        }
    }
    let mut canonical = canonical_faces(faces, policy.precision_digits);
    for coordinate in 0..dimension - 1 {
        canonical = merge_faces(canonical, coordinate, dimension);
    }
    rows_to_array(
        canonical_faces(canonical, policy.precision_digits),
        2 * dimension,
    )
}

/// Check all open cells and fixed-coordinate boundary pieces in a common exact corner partition.
fn corner_subset(
    proposed: &CornerRemovalRegion,
    container: &CornerRemovalRegion,
    policy: &GeometryWorkPolicy,
) -> RegionResult<bool> {
    let axes = corner_axes(proposed.bounds(), &[proposed, container], true);
    let shape: Vec<usize> = axes.iter().map(|axis| 2 * axis.len() - 1).collect();
    let count = grid_count(&shape)?;
    check_work(count, policy.maximum_cells, "corner containment partition")?;
    for index in 0..count {
        let piece = grid_index(index, &shape);
        if corner_piece_inside(proposed, &axes, &piece)
            && !corner_piece_inside(container, &axes, &piece)
        {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Build sorted physical partition knots from envelopes and every relevant strict-cut anchor.
fn corner_axes(
    domain: &DesignBox,
    regions: &[&CornerRemovalRegion],
    include_domain: bool,
) -> Vec<Vec<f64>> {
    (0..domain.dimension())
        .map(|j| {
            let mut knots = Vec::new();
            if include_domain {
                knots.extend([domain.lower()[j], domain.upper()[j]]);
            }
            for region in regions {
                let envelope = region.sampling_box();
                knots.extend([envelope.lower()[j], envelope.upper()[j]]);
                knots.extend(
                    region
                        .cuts()
                        .iter()
                        .map(|cut| cut.anchor()[j])
                        .filter(|&value| {
                            if include_domain {
                                value > domain.lower()[j] && value < domain.upper()[j]
                            } else {
                                value > envelope.lower()[j] && value < envelope.upper()[j]
                            }
                        }),
                );
            }
            knots.sort_by(f64::total_cmp);
            knots.dedup();
            knots
        })
        .collect()
}

/// Classify a whole partition piece symbolically; no midpoint or representable interior sample is required.
fn corner_piece_inside(region: &CornerRemovalRegion, axes: &[Vec<f64>], pieces: &[usize]) -> bool {
    let dimension = axes.len();
    let envelope = region.sampling_box();
    for j in 0..dimension {
        let low = axes[j][pieces[j] / 2];
        let high = axes[j][pieces[j].div_ceil(2)];
        if low < envelope.lower()[j] || high > envelope.upper()[j] {
            return false;
        }
    }
    !region.cuts().iter().any(|cut| {
        (0..dimension).all(|j| {
            let low = axes[j][pieces[j] / 2];
            let high = axes[j][pieces[j].div_ceil(2)];
            if pieces[j].is_multiple_of(2) {
                if cut.direction()[j] {
                    low > cut.anchor()[j]
                } else {
                    low < cut.anchor()[j]
                }
            } else if cut.direction()[j] {
                low >= cut.anchor()[j]
            } else {
                high <= cut.anchor()[j]
            }
        })
    })
}

/// Normalize sorted partition knots and reject lost distinct coordinates before decimal rounding.
fn normalize_axes(domain: &DesignBox, axes: &[Vec<f64>]) -> RegionResult<Vec<Vec<f64>>> {
    let mut result = Vec::new();
    for (j, axis) in axes.iter().enumerate() {
        let samples = Array2::from_shape_fn((axis.len(), domain.dimension()), |(i, k)| {
            if k == j { axis[i] } else { domain.lower()[k] }
        });
        let unit = domain.unit_coordinates(samples.view())?.column(j).to_vec();
        if unit.windows(2).any(|pair| pair[0] == pair[1]) {
            return Err(unavailable(
                GeometryStatus::ArithmeticUnavailable,
                "corner partition coordinates collapse after normalization",
            ));
        }
        result.push(unit);
    }
    Ok(result)
}

/// Encode an exposed face with its axis, plane, and ordered in-plane coordinate limits.
fn face_row(axis: usize, plane: f64, lower: &[f64], upper: &[f64]) -> Vec<f64> {
    let mut row = vec![axis as f64, plane];
    row.extend((0..lower.len()).filter(|&j| j != axis).map(|j| lower[j]));
    row.extend((0..upper.len()).filter(|&j| j != axis).map(|j| upper[j]));
    row
}

/// Round face coordinates to `digits` decimal places, with ties to even, and keep unique lexicographically sorted rows.
fn canonical_faces(mut rows: Vec<Vec<f64>>, digits: u32) -> Vec<Vec<f64>> {
    for row in &mut rows {
        for value in row {
            let rounded = (*value * 10.0_f64.powi(digits as i32)).round_ties_even()
                / 10.0_f64.powi(digits as i32);
            *value = if rounded == 0.0 { 0.0 } else { rounded };
        }
    }
    rows.sort_by(|a, b| compare_rows(a, b));
    rows.dedup();
    rows
}

/// Merge consecutive touching coplanar rectangles along one in-plane coordinate.
fn merge_faces(mut rows: Vec<Vec<f64>>, coordinate: usize, dimension: usize) -> Vec<Vec<f64>> {
    let lower = 2 + coordinate;
    let upper = dimension + 1 + coordinate;
    let line: Vec<usize> = (0..2 * dimension)
        .filter(|&j| j != lower && j != upper)
        .collect();
    rows.sort_by(|a, b| {
        line.iter()
            .map(|&j| a[j].total_cmp(&b[j]))
            .find(|order| !order.is_eq())
            .unwrap_or_else(|| {
                a[lower]
                    .total_cmp(&b[lower])
                    .then(a[upper].total_cmp(&b[upper]))
            })
    });
    let mut merged: Vec<Vec<f64>> = Vec::new();
    for row in rows {
        if let Some(prior) = merged.last_mut()
            && line.iter().all(|&j| prior[j] == row[j])
            && prior[upper] == row[lower]
        {
            prior[upper] = prior[upper].max(row[upper]);
            continue;
        }
        merged.push(row);
    }
    merged
}

/// Compare equal-length finite coordinate rows in lexicographic order.
fn compare_rows(first: &[f64], second: &[f64]) -> std::cmp::Ordering {
    first
        .iter()
        .zip(second)
        .map(|(a, b)| a.total_cmp(b))
        .find(|order| !order.is_eq())
        .unwrap_or(std::cmp::Ordering::Equal)
}

/// Convert finite coordinate rows to a unique sorted sample-major array with the supplied width.
fn rows_to_array(mut rows: Vec<Vec<f64>>, width: usize) -> RegionResult<Array2<f64>> {
    rows.sort_by(|a, b| compare_rows(a, b));
    rows.dedup();
    let count = rows.len();
    Array2::from_shape_vec((count, width), rows.into_iter().flatten().collect())
        .map_err(|error| RegionError::InvalidInput(error.to_string()))
}

/// Count every Cartesian grid piece before allocation, rejecting address overflow.
fn grid_count(shape: &[usize]) -> RegionResult<usize> {
    shape.iter().try_fold(1usize, |total, &size| {
        total.checked_mul(size).ok_or_else(|| {
            unavailable(
                GeometryStatus::WorkLimit,
                "geometry grid exceeds addressable memory",
            )
        })
    })
}

/// Return row-major grid strides. The caller already checked the complete grid product.
fn grid_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1; shape.len()];
    for j in (0..shape.len().saturating_sub(1)).rev() {
        strides[j] = strides[j + 1] * shape[j + 1];
    }
    strides
}

/// Decode a row-major flat grid index with the last coordinate changing fastest.
fn grid_index(mut index: usize, shape: &[usize]) -> Vec<usize> {
    let mut result = vec![0; shape.len()];
    for j in (0..shape.len()).rev() {
        result[j] = index % shape[j];
        index /= shape[j];
    }
    result
}

/// Count all box corners without overflowing the machine address width.
fn corner_count(dimension: usize) -> RegionResult<usize> {
    1usize
        .checked_shl(dimension.try_into().unwrap_or(u32::MAX))
        .ok_or_else(|| {
            unavailable(
                GeometryStatus::WorkLimit,
                "box vertex count exceeds addressable memory",
            )
        })
}

/// Reject matrix shapes whose f64 storage exceeds the addressable allocation range.
fn check_matrix_allocation(rows: usize, columns: usize) -> RegionResult<()> {
    if rows
        .checked_mul(columns)
        .and_then(|entries| entries.checked_mul(std::mem::size_of::<f64>()))
        .is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        return Err(unavailable(
            GeometryStatus::WorkLimit,
            "geometry matrix exceeds addressable memory",
        ));
    }
    Ok(())
}

/// Advance a sorted boundary-plane combination. Return false after the final combination.
fn advance_combination(indices: &mut [usize], n: usize) -> bool {
    for j in (0..indices.len()).rev() {
        if indices[j] < n - indices.len() + j {
            indices[j] += 1;
            for k in j + 1..indices.len() {
                indices[k] = indices[k - 1] + 1;
            }
            return true;
        }
    }
    false
}
