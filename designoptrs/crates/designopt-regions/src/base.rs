//! Shared region contracts, evidence, errors, and coordinate validation.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use serde::Serialize;
use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::BTreeMap;

use crate::{
    BoundingBoxRegion, ConvexHullRegion, CornerRemovalRegion, DynamicRegion, PlanarRegion,
};

/// Reason why geometry could not be calculated reliably.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum GeometryStatus {
    /// The configured work cap prevents the complete algorithm.
    WorkLimit,
    /// The evidence does not span the full ambient dimension.
    Degenerate,
    /// Required arithmetic is outside the reliable floating-point range.
    ArithmeticUnavailable,
    /// Constructed facets or topology fail consistency checks.
    HullConsistency,
    /// The selected operation has no provider or no complete geometric proof.
    CapabilityUnavailable,
    /// A positive configured membership tolerance is not described by nominal boundary vertices.
    MembershipTolerance,
}

/// Invalid configuration or explicitly unavailable region geometry.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum RegionError {
    /// A detached provider operation failed. This is not a geometric stop or an empty result.
    #[error("region callback {operation} failed: {message}")]
    CallbackFailure {
        /// Operation that failed, including snapshot cloning when applicable.
        operation: String,
        /// Provider error without fabricated numerical output.
        message: String,
    },
    /// The caller supplied invalid data or options.
    #[error("invalid region input: {0}")]
    InvalidInput(String),
    /// A complete geometry result is unavailable. Inspect the status before stopping a workflow.
    #[error("geometry unavailable ({status:?}): {message}")]
    GeometryUnavailable {
        /// Machine-readable failure reason.
        status: GeometryStatus,
        /// Description of the failed operation.
        message: String,
    },
    /// Rejection sampling used its proposal or batch limit before it filled the sample.
    /// The counts hold the work that was done. This does not prove that the region is empty.
    #[error(
        "rejection sampling stopped at {limit:?} after {batches} batches and {attempted_count} proposals; accepted {accepted} of {requested} rows"
    )]
    SamplingLimit {
        /// `ProposalLimit` or `BatchLimit`.
        limit: crate::RegionSamplingTermination,
        /// Membership rows evaluated before the stop.
        attempted_count: usize,
        /// Proposal batches completed before the stop.
        batches: usize,
        /// Rows accepted before the stop. These rows are not returned.
        accepted: usize,
        /// Requested row count.
        requested: usize,
    },
}

impl From<DesignOptError> for RegionError {
    /// Preserve core validation errors and map arithmetic failures to unavailable geometry.
    fn from(error: DesignOptError) -> Self {
        match error {
            DesignOptError::InvalidInput(message) => Self::InvalidInput(message),
            other => unavailable(GeometryStatus::ArithmeticUnavailable, other.to_string()),
        }
    }
}

/// A region value or a typed validation/geometry failure.
pub type RegionResult<T> = std::result::Result<T, RegionError>;

/// Work limits and the solver tolerance of exact geometry calculations.
///
/// A calculation that reaches a limit returns [`GeometryStatus::WorkLimit`]. A limit never selects a
/// cheaper hull or a shorter candidate search. `None` disables a limit, except
/// `maximum_linear_program_iterations`, which then uses its size-based default.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GeometryWorkPolicy {
    /// Decimal places of normalized comparison descriptions, in `0..=15`. Default: `12`.
    pub precision_digits: u32,
    /// Maximum planar boundary combinations, positive or `None`. Default: `Some(1_000_000)`.
    /// With [`PlanarVertexMethod::Incremental`](crate::PlanarVertexMethod::Incremental) it caps the
    /// work units of that method instead.
    pub maximum_combinations: Option<usize>,
    /// Method that builds the exact vertices of a planar region in a convex comparison.
    /// Default: `Enumeration`, which solves every boundary row choice. `Incremental` is the opt-in
    /// double description method. Its work follows the vertex count, so it can complete where the
    /// enumeration reports `WorkLimit` or `ArithmeticUnavailable`.
    pub planar_vertex_method: crate::PlanarVertexMethod,
    /// Maximum live hull facets, including facets created by one insertion. Default: `Some(100_000)`.
    /// The facet count of a hull can grow as `rows^(dimension / 2)`, so this cap reports `WorkLimit`
    /// before the memory ends.
    pub maximum_facets: Option<usize>,
    /// Maximum coordinate cells or half-space intersections in an exact calculation.
    /// Default: `Some(100_000)`.
    pub maximum_cells: Option<usize>,
    /// Maximum convex-distance linear programs per complete comparison. Default: `None` (no cap).
    pub maximum_linear_programs: Option<usize>,
    /// Maximum simplex pivots per convex-distance solve, and per program of
    /// [`is_in_convex_hull_linear_programming`](crate::is_in_convex_hull_linear_programming).
    /// Default: `None`, which allows `max(1000, 10 * (rows + variables))` pivots for a program with
    /// `rows` constraints and `variables` variables. A zero cap permits no pivot work. A convex distance that reaches the cap
    /// reports `WorkLimit`. A membership program that reaches it gives that query the inconclusive score NaN.
    pub maximum_linear_program_iterations: Option<usize>,
    /// Solver tolerance of the convex comparisons, in `[1e-10, 1e-3]` normalized domain units. Default: `1e-9`.
    ///
    /// It sets the feasibility and optimality tolerances of every convex-distance linear program of
    /// `geometry_change`, `geometry_change_evidence`, and `geometry_is_subset`, and the evidence field
    /// `GeometryComparisonEvidence::numerical_tolerance`. It is also the containment allowance of
    /// `geometry_is_subset` for convex geometry: a proposed vertex is contained when its infinity-norm distance to the
    /// container is at most this value. The allowance follows the tolerance because it exists to absorb solver error:
    /// a solve at tolerance `t` can report a boundary vertex at a distance of order `t`.
    ///
    /// It does not change the metric, box-to-box comparisons (rounded endpoints without a tolerance), corner
    /// comparisons, or the planar redundancy proofs, which use `redundancy_margin`. It does not change
    /// `is_in_convex_hull_linear_programming` either, which takes its own `LinearProgrammingMembershipOptions::tolerance`,
    /// although `maximum_linear_program_iterations` caps both. The exact model-conversion check keeps its fixed
    /// allowance of `6.25e-11` normalized units (`1e-9 / 16`), because it bounds conversion error, not solver error.
    /// For a tolerance near `1e-10`, the accepted conversion error is therefore comparable to the containment
    /// allowance itself.
    ///
    /// Above `1e-3`, a containment claim would admit vertices a thousandth of a domain width outside the
    /// container. [`GeometryWorkPolicy::validate`] rejects a value outside the domain, also NaN or an infinity.
    pub linear_program_tolerance: f64,
}

impl Default for GeometryWorkPolicy {
    /// Return the defaults that each field states.
    fn default() -> Self {
        Self {
            precision_digits: 12,
            maximum_combinations: Some(1_000_000),
            planar_vertex_method: crate::PlanarVertexMethod::Enumeration,
            maximum_facets: Some(100_000),
            maximum_cells: Some(100_000),
            maximum_linear_programs: None,
            maximum_linear_program_iterations: None,
            linear_program_tolerance: 1e-9,
        }
    }
}

impl GeometryWorkPolicy {
    /// Check the policy before geometry work.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when `precision_digits` exceeds 15, `maximum_combinations` is `Some(0)`, or
    /// `linear_program_tolerance` is outside `[1e-10, 1e-3]` (NaN included).
    pub fn validate(&self) -> RegionResult<()> {
        if self.precision_digits > 15 || self.maximum_combinations == Some(0) {
            return Err(RegionError::InvalidInput("precision_digits must be in 0..=15 and maximum_combinations must be positive or None".into()));
        }
        if !(1e-10..=1e-3).contains(&self.linear_program_tolerance) {
            return Err(RegionError::InvalidInput(
                "linear_program_tolerance must lie in [1e-10, 1e-3]".into(),
            ));
        }
        Ok(())
    }
}

/// Return the default pivot limit of one internal linear program
/// (`GeometryWorkPolicy::maximum_linear_program_iterations`).
///
/// The floor of 1000 pivots exists because the native comparison programs use Bland's rule.
/// Bland's rule prevents cycling, but it can need more pivots than a dual simplex method.
pub(crate) fn linear_program_iteration_limit(rows: usize, variables: usize) -> usize {
    rows.saturating_add(variables).saturating_mul(10).max(1000)
}

/// Return the factor `K = max(10, dimension + 2)` of the automatic rounding allowance of a projection.
///
/// Plane, facet, and witness membership tests add `K * eps * L` (or `K` units in the last place of a
/// local scale) to their keep side, where `L` is the sum of the absolute projection terms.
///
/// A `d`-term projection `sum((a - x) * c)` rounds each term at most `d + 1` times (one
/// subtraction, one product, and at most `d - 1` additions). Its forward error is at most
/// `gamma_(d+1) * L`, with `gamma_n = n*u/(1 - n*u)` and the unit roundoff `u = eps/2`.
/// `K * eps = 2*K*u` exceeds `gamma_(d+1)` for every `d` below `2^50`, so a query exactly on a plane,
/// or exactly on its retained side, always gets a nonpositive deficit. A constant factor 10 would
/// bound this error only up to about 19 coordinates.
pub(crate) fn projection_rounding_factor(dimension: usize) -> f64 {
    dimension.saturating_add(2).max(10) as f64
}

/// Ranking policy for facet or cut deficits. Labels always come from the unweighted deficit signs.
///
/// A deficit is the signed violation of one facet or cut: nonpositive on the kept side.
/// The derived `Default` disables aggregate scoring.
#[derive(Debug, Clone, Default, Serialize)]
pub struct RegionScoringOptions {
    /// Score with the aggregate rule of `policy` (the variant score) instead of the maximum deficit. Default: `false`.
    pub enabled: bool,
    /// Positive finite scalar or per-facet ranking weights. Default: `None` (unit weights).
    pub weights: Option<Array1<f64>>,
    /// Independent built-in good and bad score rules. Default: the `DeficitScoringPolicy` default.
    pub policy: designopt_core::DeficitScoringPolicy,
}

/// Cached inside counts for one immutable native geometry, keyed by proposal count and seed.
#[derive(Debug, Clone, Default)]
pub struct MeasureCountCache(RefCell<BTreeMap<(usize, u64), usize>>);

impl MeasureCountCache {
    /// Discard estimates after geometry or evidence changes.
    pub fn clear(&self) {
        self.0.borrow_mut().clear();
    }
    /// Return prior inside evidence without performing membership work.
    pub fn get(&self, count: usize, seed: u64) -> Option<usize> {
        self.0.borrow().get(&(count, seed)).copied()
    }
    /// Store the actual inside count from a completed estimate.
    pub fn insert(&self, count: usize, seed: u64, inside: usize) {
        self.0.borrow_mut().insert((count, seed), inside);
    }
}

impl RegionScoringOptions {
    /// Return the labels and the ranking scores of a finite deficit matrix (one row per query).
    ///
    /// A row is inside when every deficit is nonpositive. Without aggregate scoring, the score is
    /// the largest deficit of the row.
    ///
    /// # Errors
    ///
    /// The scoring errors of `designopt_core::score_deficits_with_policy`, such as invalid weights.
    pub fn score(
        &self,
        deficits: ArrayView2<'_, f64>,
    ) -> RegionResult<(Array1<bool>, Array1<f64>)> {
        if self.enabled {
            return Ok(designopt_core::score_deficits_with_policy(
                deficits,
                self.weights.as_ref().map(|weights| weights.view()),
                &self.policy,
            )?);
        }
        Ok((
            Array1::from_iter(
                deficits
                    .rows()
                    .into_iter()
                    .map(|row| row.iter().all(|value| *value <= 0.0)),
            ),
            Array1::from_iter(
                deficits
                    .rows()
                    .into_iter()
                    .map(|row| row.iter().copied().fold(f64::NEG_INFINITY, f64::max)),
            ),
        ))
    }
}

/// Finite sample-major region evidence and aligned geometric labels.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RegionDefinition {
    samples: Array2<f64>,
    is_inside: Array1<bool>,
    is_shape: Array1<bool>,
}

impl RegionDefinition {
    /// Take finite sample rows and one label per row. Mark all coordinate extrema as shape rows.
    ///
    /// Zero evidence rows are valid.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for zero coordinates, a nonfinite value, or a label count that differs from the row count.
    pub fn new(samples: Array2<f64>, is_inside: Array1<bool>) -> RegionResult<Self> {
        validate_points(samples.view(), samples.ncols())?;
        if is_inside.len() != samples.nrows() {
            return Err(RegionError::InvalidInput(
                "evidence labels must match sample rows".into(),
            ));
        }
        let mut definition = Self {
            is_shape: Array1::from_elem(samples.nrows(), false),
            samples,
            is_inside,
        };
        definition.is_shape = definition.coordinate_extreme_mask();
        Ok(definition)
    }

    /// Return the mask of rows at the coordinate extrema of all and of inside evidence.
    pub(crate) fn coordinate_extreme_mask(&self) -> Array1<bool> {
        let mut is_shape = Array1::from_elem(self.samples.nrows(), false);
        for index in self.coordinate_extreme_rows() {
            is_shape[index] = true;
        }
        is_shape
    }

    /// Return row indices of the smallest and largest value of each coordinate.
    /// All rows come first, then inside rows. An exact tie keeps the first row, and an index can repeat.
    pub(crate) fn coordinate_extreme_rows(&self) -> Vec<usize> {
        let mut extreme_rows = Vec::new();
        for select_inside in [false, true] {
            let selected: Vec<usize> = (0..self.samples.nrows())
                .filter(|&i| !select_inside || self.is_inside[i])
                .collect();
            let Some(&first) = selected.first() else {
                continue;
            };
            let mut lows = vec![first; self.samples.ncols()];
            let mut highs = vec![first; self.samples.ncols()];
            for j in 0..self.samples.ncols() {
                for &i in &selected {
                    if self.samples[[i, j]] < self.samples[[lows[j], j]] {
                        lows[j] = i;
                    }
                    if self.samples[[i, j]] > self.samples[[highs[j], j]] {
                        highs[j] = i;
                    }
                }
            }
            extreme_rows.extend(lows);
            extreme_rows.extend(highs);
        }
        extreme_rows
    }

    /// Return finite sample rows without copying them.
    pub fn samples(&self) -> &Array2<f64> {
        &self.samples
    }

    /// Return one stored label per evidence row. Labels do not define unsampled membership.
    pub fn is_inside(&self) -> &Array1<bool> {
        &self.is_inside
    }

    /// Return the mask of coordinate-extreme shape evidence.
    pub fn is_shape(&self) -> &Array1<bool> {
        &self.is_shape
    }

    /// Replace the shape mask with explicit boundary evidence, one flag per row.
    /// This changes retained diagnostics only. It does not change labels or region membership.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when the mask length differs from the row count.
    pub fn with_shape_mask(mut self, shape: Array1<bool>) -> RegionResult<Self> {
        if shape.len() != self.samples.nrows() {
            return Err(RegionError::InvalidInput(
                "shape evidence mask must match sample rows".into(),
            ));
        }
        self.is_shape = shape;
        Ok(self)
    }

    /// Copy rows labeled inside, preserving their order and coordinate count.
    pub fn active_design(&self) -> Array2<f64> {
        self.samples.select(
            Axis(0),
            &self
                .is_inside
                .iter()
                .enumerate()
                .filter_map(|(i, &inside)| inside.then_some(i))
                .collect::<Vec<_>>(),
        )
    }
}

/// One retained half-space of a linear membership description, in physical coordinates.
///
/// Every point that the region accepts lies in its membership box and satisfies
/// `direction · (point - anchor) >= -allowance`. The allowance is `tolerance` when it is given, and
/// otherwise the automatic rounding allowance `K * eps * sum(|(anchor - point) * direction|)` with
/// `K = max(10, d + 2)`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MembershipHalfSpace {
    /// Finite point on the plane.
    pub anchor: Array1<f64>,
    /// Finite scaled inward direction of the plane.
    pub direction: Array1<f64>,
    /// Explicit nonnegative allowance in projection units, or `None` for the automatic allowance.
    pub tolerance: Option<f64>,
}

/// Inclusive membership and aligned signed ranking scores.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RegionClassification {
    /// One authoritative inside label per query row.
    pub is_inside: Array1<bool>,
    /// Nonpositive inside scores and positive outside scores. Scores need not be distances.
    pub score: Array1<f64>,
}

/// Query, measure, and growth contract shared by native candidate regions.
///
/// A region keeps three boxes with different roles:
///
/// - [`membership_box`](Self::membership_box) certifies that every member lies inside it.
///   It can also hold outside points. Disjoint membership boxes prove an empty intersection.
/// - [`sampling_box`](Self::sampling_box) only bounds sampling proposals. A sampler still tests
///   membership for each proposal. Region options can make it tighter or wider than the membership
///   box, and a custom region's proposal box need not contain every member.
/// - [`plot_envelope`](Self::plot_envelope) only sets the plot extent.
pub trait CandidateRegion {
    /// Return this immutable geometry's optional native inside-count cache.
    fn measure_count_cache(&self) -> Option<&MeasureCountCache> {
        None
    }
    /// Return the proposal count of a measure estimate without an explicit sample count.
    ///
    /// The default is 10000. Planar and corner regions override it with their `measure_samples`
    /// option or `measure_estimation_factor` rows per evidence row.
    fn default_measure_samples(&self) -> usize {
        10_000
    }
    /// Return the plot extent. It is not a membership bound.
    fn plot_envelope(&self) -> &DesignBox {
        self.sampling_box()
    }
    /// Return whether initialization or evidence defines a measure. Undefined geometry must not report a false zero.
    fn measure_is_defined(&self) -> bool {
        true
    }
    /// Return the positive-width outer design domain in local coordinate order.
    fn bounds(&self) -> &DesignBox;
    /// Return the proposal box of samplers.
    fn sampling_box(&self) -> &DesignBox;
    /// Return the certified membership box, or `None` when the region has no certificate.
    fn membership_box(&self) -> Option<&DesignBox> {
        None
    }
    /// Return true for callback-backed or unknown custom geometry. Native mathematical variants return false.
    fn is_dynamic(&self) -> bool {
        true
    }
    /// Return the half-spaces of an exact linear membership description, or `None` without one.
    ///
    /// `Some(rows)` states that membership is the membership box intersected with these half-spaces,
    /// up to their allowances. A box returns no rows; a planar region returns one row per cut.
    /// Hulls, corner removals, and custom geometry return `None`. With `Some`, a linear program can
    /// decide whether an intersection of such regions is empty.
    fn membership_half_spaces(&self) -> Option<Vec<MembershipHalfSpace>> {
        None
    }
    /// Return a complete frozen geometry/dependency revision key, or None to disable callback cache reuse.
    /// A display name, snapshot identity, or proposal envelope is not a complete dependency key.
    fn cache_dependency_key(&self) -> Option<&str> {
        None
    }
    /// Expose the owned frozen dynamic wrapper when present. Borrowed native custom queries default to None.
    fn as_dynamic(&self) -> Option<&DynamicRegion> {
        None
    }
    /// Return retained finite evidence, or `None` before evidence is attached.
    fn definition(&self) -> Option<&RegionDefinition>;
    /// Classify finite sample rows of local dimension, returning aligned labels and scores.
    fn classify(&self, samples: ArrayView2<'_, f64>) -> RegionResult<RegionClassification>;
    /// Return only the inside labels of finite sample rows of local dimension.
    ///
    /// The labels equal those of `classify`. The default calls `classify` and drops the scores. The
    /// native box, hull, planar, and corner regions override it with a score-free path: a box test by
    /// coordinate comparisons, then, for each row still inside, the cut or facet tests in order up to
    /// the first one that removes the row. A label needs only the deficit signs, and one positive
    /// deficit decides it, so this path skips arithmetic that cannot change a label.
    ///
    /// # Errors
    ///
    /// The input errors of `classify`, and the arithmetic errors of the label computation. Errors of
    /// the skipped arithmetic do not occur: a box projection overflow, an outside box score underflow,
    /// and the failure of a cut or facet after the first removing one. A region with variant scoring
    /// ([`RegionScoringOptions::enabled`]) calls `classify` and keeps its errors.
    fn inside_labels(&self, samples: ArrayView2<'_, f64>) -> RegionResult<Array1<bool>> {
        Ok(self.classify(samples)?.is_inside)
    }
    /// Return the exact measure (volume in physical units), or `None` when estimation is required.
    ///
    /// # Errors
    ///
    /// Unavailable geometry for an unrepresentable measure or a work limit. A measure never becomes a false zero.
    fn exact_measure(&self, policy: &GeometryWorkPolicy) -> RegionResult<Option<f64>>;
    /// Grow by `rate`, a finite nonnegative fraction of the domain widths, inside the same domain.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for an invalid rate. Unavailable geometry when a required complete refit exceeds the policy.
    fn expanded(&self, rate: f64, policy: &GeometryWorkPolicy) -> RegionResult<Self>
    where
        Self: Sized;
}

/// Owned native candidate geometry. Each variant retains its concrete mathematical rule.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Region {
    /// An inclusive axis-aligned box.
    BoundingBox(BoundingBoxRegion),
    /// A full-dimensional convex hull with real simplicial boundary facets.
    ConvexHull(ConvexHullRegion),
    /// A box intersected with retained half-spaces.
    Planar(PlanarRegion),
    /// A box with open axis-aligned orthants removed.
    CornerRemoval(CornerRemovalRegion),
    /// A frozen custom geometry provider with detached mutable execution copies and metadata-only export.
    Dynamic(DynamicRegion),
}

macro_rules! dispatch {
    ($self:expr, $region:ident, $body:expr) => {
        match $self {
            Region::BoundingBox($region) => $body,
            Region::ConvexHull($region) => $body,
            Region::Planar($region) => $body,
            Region::CornerRemoval($region) => $body,
            Region::Dynamic($region) => $body,
        }
    };
}

impl CandidateRegion for Region {
    fn plot_envelope(&self) -> &DesignBox {
        dispatch!(self, region, region.plot_envelope())
    }
    fn measure_is_defined(&self) -> bool {
        dispatch!(self, region, region.measure_is_defined())
    }
    fn measure_count_cache(&self) -> Option<&MeasureCountCache> {
        dispatch!(self, region, region.measure_count_cache())
    }
    fn default_measure_samples(&self) -> usize {
        dispatch!(self, region, region.default_measure_samples())
    }
    fn bounds(&self) -> &DesignBox {
        dispatch!(self, region, region.bounds())
    }
    fn sampling_box(&self) -> &DesignBox {
        dispatch!(self, region, region.sampling_box())
    }
    fn membership_box(&self) -> Option<&DesignBox> {
        match self {
            Self::BoundingBox(region) => CandidateRegion::membership_box(region),
            Self::ConvexHull(region) => CandidateRegion::membership_box(region),
            Self::Planar(region) => CandidateRegion::membership_box(region),
            Self::CornerRemoval(region) => CandidateRegion::membership_box(region),
            Self::Dynamic(region) => region.membership_box(),
        }
    }
    fn is_dynamic(&self) -> bool {
        matches!(self, Self::Dynamic(_))
    }
    fn membership_half_spaces(&self) -> Option<Vec<MembershipHalfSpace>> {
        match self {
            Self::BoundingBox(region) => region.membership_half_spaces(),
            Self::Planar(region) => region.membership_half_spaces(),
            Self::ConvexHull(_) | Self::CornerRemoval(_) | Self::Dynamic(_) => None,
        }
    }
    fn cache_dependency_key(&self) -> Option<&str> {
        match self {
            Self::Dynamic(region) => region.cache_dependency_key(),
            _ => None,
        }
    }
    fn as_dynamic(&self) -> Option<&DynamicRegion> {
        match self {
            Self::Dynamic(region) => Some(region),
            _ => None,
        }
    }
    fn definition(&self) -> Option<&RegionDefinition> {
        dispatch!(self, region, region.definition())
    }
    fn classify(&self, samples: ArrayView2<'_, f64>) -> RegionResult<RegionClassification> {
        dispatch!(self, region, region.classify(samples))
    }
    fn inside_labels(&self, samples: ArrayView2<'_, f64>) -> RegionResult<Array1<bool>> {
        dispatch!(self, region, region.inside_labels(samples))
    }
    fn exact_measure(&self, policy: &GeometryWorkPolicy) -> RegionResult<Option<f64>> {
        dispatch!(self, region, region.exact_measure(policy))
    }
    fn expanded(&self, rate: f64, policy: &GeometryWorkPolicy) -> RegionResult<Self> {
        Ok(match self {
            Self::BoundingBox(r) => Self::BoundingBox(r.expanded(rate, policy)?),
            Self::ConvexHull(r) => Self::ConvexHull(r.expanded(rate, policy)?),
            Self::Planar(r) => Self::Planar(r.expanded(rate, policy)?),
            Self::CornerRemoval(r) => Self::CornerRemoval(r.expanded(rate, policy)?),
            Self::Dynamic(r) => Self::Dynamic(r.expanded(rate, policy)?),
        })
    }
}

impl Region {
    /// Return whether native cut or hull geometry lacks both evidence and an explicit seed envelope.
    /// Dynamic providers and already defined native geometry require no implicit evidence attachment.
    pub fn needs_initial_evidence(&self) -> bool {
        match self {
            Self::Planar(region) => !region.measure_is_defined(),
            Self::CornerRemoval(region) => !region.measure_is_defined(),
            Self::ConvexHull(region) => !region.measure_is_defined(),
            _ => false,
        }
    }
    /// Initialize a new candidate from a local box inside the declared domain, preserving provider configuration.
    /// Built-in hulls retain a pending box seed. Dynamic providers execute their own initialization rule.
    pub fn initialize_from_box(
        &self,
        initial: &DesignBox,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<Self> {
        validate_contained(self.bounds(), initial)?;
        Ok(match self {
            Self::BoundingBox(region) => Self::BoundingBox(
                BoundingBoxRegion::from_box(region.bounds().clone(), initial.clone())?
                    .with_options(region.options().clone())?,
            ),
            Self::ConvexHull(region) => Self::ConvexHull(
                ConvexHullRegion::from_box(region.bounds().clone(), initial.clone(), policy)?
                    .with_options(region.options().clone())?,
            ),
            Self::Planar(region) => Self::Planar(region.initialize_from_box(initial)?),
            Self::CornerRemoval(region) => {
                Self::CornerRemoval(region.initialize_from_box(initial)?)
            }
            Self::Dynamic(region) => Self::Dynamic(region.initialize_from_box(initial, policy)?),
        })
    }
}

/// Construct an unavailable-geometry error from its status and explanatory message.
pub(crate) fn unavailable(status: GeometryStatus, message: impl Into<String>) -> RegionError {
    RegionError::GeometryUnavailable {
        status,
        message: message.into(),
    }
}

/// Validate finite query rows against a nonzero dimension. Return no transformed data.
pub(crate) fn validate_points(points: ArrayView2<'_, f64>, dimension: usize) -> RegionResult<()> {
    if dimension == 0 || points.ncols() != dimension || points.iter().any(|x| !x.is_finite()) {
        return Err(RegionError::InvalidInput(
            "samples require finite rows of the region dimension".into(),
        ));
    }
    Ok(())
}

/// Require finite positive domain spans. Fixed coordinates cannot define full-dimensional regions.
pub(crate) fn validate_domain(bounds: &DesignBox) -> RegionResult<()> {
    if bounds.lengths().iter().any(|x| !x.is_finite() || *x <= 0.0) {
        return Err(RegionError::InvalidInput(
            "region bounds require finite positive coordinate spans".into(),
        ));
    }
    Ok(())
}

/// Require an equally sized candidate box contained in its outer domain. Fixed seed coordinates are valid.
pub(crate) fn validate_contained(bounds: &DesignBox, candidate: &DesignBox) -> RegionResult<()> {
    validate_domain(bounds)?;
    if bounds.dimension() != candidate.dimension()
        || (0..bounds.dimension()).any(|j| {
            candidate.lower()[j] < bounds.lower()[j] || candidate.upper()[j] > bounds.upper()[j]
        })
    {
        return Err(RegionError::InvalidInput(
            "candidate box must be contained in its region domain".into(),
        ));
    }
    Ok(())
}

/// Require a finite nonnegative growth fraction. Return no transformed data.
pub(crate) fn validate_rate(rate: f64) -> RegionResult<()> {
    if !rate.is_finite() || rate < 0.0 {
        return Err(RegionError::InvalidInput(
            "growth rate must be finite and nonnegative".into(),
        ));
    }
    Ok(())
}

/// Enforce an optional operation count before enumerating. A cap never returns a partial proof.
pub(crate) fn check_work(count: usize, limit: Option<usize>, operation: &str) -> RegionResult<()> {
    if limit.is_some_and(|maximum| count > maximum) {
        return Err(unavailable(
            GeometryStatus::WorkLimit,
            format!("{operation} needs {count} work units"),
        ));
    }
    Ok(())
}

/// Calculate nonnegative box measure. Final underflow is zero; final overflow is unavailable.
pub(crate) fn checked_volume(bounds: &DesignBox) -> RegionResult<f64> {
    let volume = bounds.measure()?;
    if !volume.is_finite() {
        return Err(unavailable(
            GeometryStatus::ArithmeticUnavailable,
            "box measure is outside the floating-point range",
        ));
    }
    Ok(volume)
}

/// Return inclusive box labels and normalized signed face violations for finite query rows.
///
/// The score of one coordinate is its larger face violation divided by the width of `bounds`.
/// A fixed coordinate has no width, so its score is the absolute physical distance to the fixed value.
/// The row score is the largest coordinate score: negative in the strict interior, zero on a face, and positive outside.
pub(crate) fn classify_box(
    bounds: &DesignBox,
    points: ArrayView2<'_, f64>,
) -> RegionResult<RegionClassification> {
    validate_points(points, bounds.dimension())?;
    let widths = bounds.lengths();
    let mut score = Array1::from_elem(points.nrows(), f64::NEG_INFINITY);
    for (i, row) in points.rows().into_iter().enumerate() {
        for j in 0..row.len() {
            let value = if widths[j] > 0.0 {
                ((bounds.lower()[j] - row[j]) / widths[j])
                    .max((row[j] - bounds.upper()[j]) / widths[j])
            } else {
                (row[j] - bounds.lower()[j]).abs()
            };
            if !value.is_finite() {
                return Err(unavailable(
                    GeometryStatus::ArithmeticUnavailable,
                    "box projection overflowed",
                ));
            }
            score[i] = score[i].max(value);
        }
    }
    let is_inside = bounds.contains(points)?;
    if (0..score.len()).any(|i| !is_inside[i] && score[i] <= 0.0) {
        return Err(unavailable(
            GeometryStatus::ArithmeticUnavailable,
            "outside box score underflowed",
        ));
    }
    Ok(RegionClassification { is_inside, score })
}

/// Return the inclusive box labels of `classify_box` without its scores.
///
/// The validation and the `InvalidInput` errors equal those of `classify_box`. No face score is
/// formed, so its score errors (projection overflow, outside-score underflow) cannot occur here.
pub(crate) fn box_labels(
    bounds: &DesignBox,
    points: ArrayView2<'_, f64>,
) -> RegionResult<Array1<bool>> {
    validate_points(points, bounds.dimension())?;
    Ok(bounds.contains(points)?)
}

/// Order equally sized finite rows lexicographically. Negative and positive zero tie.
pub(crate) fn compare_rows(first: ArrayView1<'_, f64>, second: ArrayView1<'_, f64>) -> Ordering {
    for (left, right) in first.iter().zip(second) {
        if left != right {
            return left.total_cmp(right);
        }
    }
    Ordering::Equal
}

/// Return coordinate equality of equally sized finite rows. Negative and positive zero are equal.
pub(crate) fn equal_rows(first: ArrayView1<'_, f64>, second: ArrayView1<'_, f64>) -> bool {
    first.iter().zip(second).all(|(left, right)| left == right)
}

/// Return a hash key of a row of finite values: the bit pattern of each value, with negative zero
/// mapped to positive zero.
///
/// For finite values, two keys are equal exactly when `equal_rows` holds, because `==` differs from
/// bit equality only for the two zeros (and for NaN, which a finite row does not hold). A hash set of
/// these keys therefore finds an equal row with one lookup instead of one comparison per stored row.
pub(crate) fn finite_row_key(row: ArrayView1<'_, f64>) -> Vec<u64> {
    row.iter()
        .map(|value| if *value == 0.0 { 0 } else { value.to_bits() })
        .collect()
}

/// Return row indices in sorted order, with the last row of each group of equal coordinates.
/// The sort is stable, so the last row is the latest row in the input order.
pub(crate) fn sorted_unique_last_rows(points: ArrayView2<'_, f64>) -> Vec<usize> {
    let mut order: Vec<usize> = (0..points.nrows()).collect();
    order.sort_by(|&first, &second| compare_rows(points.row(first), points.row(second)));
    let mut unique: Vec<usize> = Vec::new();
    for index in order {
        match unique.last_mut() {
            Some(last) if equal_rows(points.row(*last), points.row(index)) => *last = index,
            _ => unique.push(index),
        }
    }
    unique
}

/// Merge prior and new labeled rows into sorted unique rows. The latest label wins at equal coordinates.
/// Inputs are finite rows of one width with aligned labels. Return the rows and their labels.
pub(crate) fn merge_labeled_rows(
    prior: ArrayView2<'_, f64>,
    prior_labels: ArrayView1<'_, bool>,
    samples: ArrayView2<'_, f64>,
    labels: ArrayView1<'_, bool>,
) -> RegionResult<(Array2<f64>, Array1<bool>)> {
    let points = ndarray::concatenate(Axis(0), &[prior, samples])
        .map_err(|error| RegionError::InvalidInput(error.to_string()))?;
    let merged = ndarray::concatenate(Axis(0), &[prior_labels, labels])
        .map_err(|error| RegionError::InvalidInput(error.to_string()))?;
    let unique = sorted_unique_last_rows(points.view());
    Ok((
        points.select(Axis(0), &unique),
        merged.select(Axis(0), &unique),
    ))
}

/// Return the result of `merge_labeled_rows` when the prior rows are already sorted and unique.
///
/// Inputs: prior finite rows sorted by `compare_rows` without two equal rows, their labels, and new finite rows
/// of the same width with their labels. Output: the sorted unique rows of both tables and their labels.
/// The new rows are sorted alone with the stable rule of `sorted_unique_last_rows`. One linear pass then merges
/// the two sorted lists. At equal rows the new row wins, because it comes later in the joined input order,
/// so the rows, their coordinate bits (also the sign of a zero), and their labels equal those of the full sort.
/// The work is `O(N log N + M + N)` row comparisons for `M` prior and `N` new rows, instead of
/// `O((M + N) log(M + N))`.
pub(crate) fn merge_sorted_labeled_rows(
    prior: ArrayView2<'_, f64>,
    prior_labels: ArrayView1<'_, bool>,
    samples: ArrayView2<'_, f64>,
    labels: ArrayView1<'_, bool>,
) -> RegionResult<(Array2<f64>, Array1<bool>)> {
    if prior.ncols() != samples.ncols()
        || prior.nrows() != prior_labels.len()
        || samples.nrows() != labels.len()
    {
        return Err(RegionError::InvalidInput(
            "merged rows need one width and one label per row".into(),
        ));
    }
    let new_order = sorted_unique_last_rows(samples);
    let mut values: Vec<f64> =
        Vec::with_capacity((prior.nrows() + new_order.len()) * prior.ncols());
    let mut merged_labels: Vec<bool> = Vec::with_capacity(prior.nrows() + new_order.len());
    let (mut old, mut new) = (0, 0);
    while old < prior.nrows() || new < new_order.len() {
        let order = if old == prior.nrows() {
            Ordering::Greater
        } else if new == new_order.len() {
            Ordering::Less
        } else {
            compare_rows(prior.row(old), samples.row(new_order[new]))
        };
        if order == Ordering::Less {
            values.extend(prior.row(old).iter().copied());
            merged_labels.push(prior_labels[old]);
            old += 1;
        } else {
            // An equal prior row is replaced by the later new row.
            if order == Ordering::Equal {
                old += 1;
            }
            values.extend(samples.row(new_order[new]).iter().copied());
            merged_labels.push(labels[new_order[new]]);
            new += 1;
        }
    }
    Ok((
        Array2::from_shape_vec((merged_labels.len(), prior.ncols()), values)
            .map_err(|error| RegionError::InvalidInput(error.to_string()))?,
        Array1::from_vec(merged_labels),
    ))
}

/// Find the tight coordinate box of selected finite rows. Require at least one selected row.
pub(crate) fn evidence_box(
    bounds: &DesignBox,
    points: ArrayView2<'_, f64>,
    inside: ArrayView1<'_, bool>,
) -> RegionResult<DesignBox> {
    validate_points(points, bounds.dimension())?;
    if points.nrows() != inside.len() || !inside.iter().any(|x| *x) {
        return Err(RegionError::InvalidInput(
            "a fitted region needs aligned labels and inside evidence".into(),
        ));
    }
    let mut lower = Array1::from_elem(bounds.dimension(), f64::INFINITY);
    let mut upper = Array1::from_elem(bounds.dimension(), f64::NEG_INFINITY);
    for (i, row) in points.rows().into_iter().enumerate() {
        if inside[i] {
            for j in 0..row.len() {
                if row[j] < bounds.lower()[j] || row[j] > bounds.upper()[j] {
                    return Err(RegionError::InvalidInput(
                        "inside evidence must lie within the outer domain".into(),
                    ));
                }
                lower[j] = lower[j].min(row[j]);
                upper[j] = upper[j].max(row[j]);
            }
        }
    }
    Ok(DesignBox::new(lower, upper)?)
}

/// Return the strict and the relaxed evidence boxes of a region definition, both clipped to the domain.
///
/// Inputs: a definition with finite rows of the domain dimension, and the domain `bounds`.
/// Output: `(strict, relaxed)`. Without an inside row, both boxes are the domain.
/// Otherwise the strict box holds the coordinate extrema of the inside rows. Each face of the relaxed box
/// reaches the nearest outside row whose other coordinates lie inside the strict box; without such a row,
/// the face is the extremum of all rows in that coordinate (`designopt_core::bounding_boxes`).
/// Both boxes are then clipped to the domain, so an inside row outside the domain still gives a box face
/// on the domain face. Errors: rows that `bounding_boxes` rejects (nonfinite values).
pub(crate) fn definition_boxes(
    definition: &RegionDefinition,
    bounds: &DesignBox,
) -> RegionResult<(DesignBox, DesignBox)> {
    if !definition.is_inside().iter().any(|inside| *inside) {
        return Ok((bounds.clone(), bounds.clone()));
    }
    let (strict, relaxed) = designopt_core::bounding_boxes(
        definition.samples().view(),
        Some(definition.is_inside().view()),
    )?;
    Ok((
        clipped_box(&strict, bounds)?,
        clipped_box(&relaxed, bounds)?,
    ))
}

/// Return `candidate` clipped to `bounds`, coordinate by coordinate.
///
/// Inputs: two boxes of one dimension. A coordinate of `candidate` that lies wholly outside `bounds`
/// collapses onto the nearest face of `bounds`. Output: a box inside `bounds`.
fn clipped_box(candidate: &DesignBox, bounds: &DesignBox) -> RegionResult<DesignBox> {
    let dimension = bounds.dimension();
    let lower = Array1::from_shape_fn(dimension, |j| {
        candidate.lower()[j]
            .max(bounds.lower()[j])
            .min(bounds.upper()[j])
    });
    let upper = Array1::from_shape_fn(dimension, |j| {
        candidate.upper()[j].min(bounds.upper()[j]).max(lower[j])
    });
    Ok(DesignBox::new(lower, upper)?)
}

/// Interpolate a proposal box between a strict box and a relaxed box (the `sampling_box_slack` rule).
///
/// Inputs: `strict` and `relaxed`, boxes inside `bounds` with `relaxed` containing `strict`, and `slack` in `[0, 1]`.
/// Output: the box with endpoints `strict * (1 - slack) + relaxed * slack`, computed per coordinate for the lower
/// and the upper endpoints, then clipped to `bounds`. The clip changes an endpoint only at rounding level, when
/// the two products round to a sum just outside the domain. Slack zero gives `strict`, and slack one gives `relaxed`.
pub(crate) fn interpolated_box(
    strict: &DesignBox,
    relaxed: &DesignBox,
    slack: f64,
    bounds: &DesignBox,
) -> RegionResult<DesignBox> {
    let lower = strict.lower() * (1.0 - slack) + relaxed.lower() * slack;
    let upper = strict.upper() * (1.0 - slack) + relaxed.upper() * slack;
    clipped_box(&DesignBox::new(lower, upper)?, bounds)
}

/// Validate a `sampling_box_slack` value of box or hull region options.
///
/// Input: the slack. Output: `Ok` for a finite value in `[0, 1]`; otherwise
/// `InvalidInput("sampling_box_slack must lie in [0, 1]")`. NaN is rejected.
pub(crate) fn validate_sampling_box_slack(slack: f64) -> RegionResult<()> {
    if !(0.0..=1.0).contains(&slack) {
        return Err(RegionError::InvalidInput(
            "sampling_box_slack must lie in [0, 1]".into(),
        ));
    }
    Ok(())
}

/// Enumerate the corners of every positive-width coordinate. A fixed coordinate keeps its one value.
/// Return `2^active` rows, or unavailable geometry when the count exceeds addressable memory.
pub fn box_corners(bounds: &DesignBox) -> RegionResult<Array2<f64>> {
    let active: Vec<usize> = (0..bounds.dimension())
        .filter(|&j| bounds.lower()[j] < bounds.upper()[j])
        .collect();
    let count = 1usize
        .checked_shl(active.len().try_into().unwrap_or(u32::MAX))
        .ok_or_else(|| {
            unavailable(
                GeometryStatus::WorkLimit,
                "box corner count exceeds addressable memory",
            )
        })?;
    count.checked_mul(bounds.dimension()).ok_or_else(|| {
        unavailable(
            GeometryStatus::WorkLimit,
            "box corners exceed addressable memory",
        )
    })?;
    Ok(Array2::from_shape_fn(
        (count, bounds.dimension()),
        |(i, j)| {
            if active
                .iter()
                .position(|&axis| axis == j)
                .is_none_or(|axis| (i >> axis) & 1 == 0)
            {
                bounds.lower()[j]
            } else {
                bounds.upper()[j]
            }
        },
    ))
}
