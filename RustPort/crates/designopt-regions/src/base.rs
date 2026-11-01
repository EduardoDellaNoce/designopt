//! Shared region contracts, evidence, errors, and coordinate validation.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use serde::Serialize;
use std::cell::RefCell;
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

/// Explicit enumeration limits. Reaching a limit produces an unavailable result.
///
/// These limits never substitute a cheaper hull or a shorter candidate search.
/// `None` disables a limit. Defaults permit 100,000 live hull facets and geometry cells.
/// Candidate enumeration is unrestricted by default, including every corner orientation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GeometryWorkPolicy {
    /// Decimal places of normalized comparison descriptions, from zero through fifteen. Default twelve.
    pub precision_digits: u32,
    /// Maximum planar boundary combinations. None disables this cap. Default one million.
    pub maximum_combinations: Option<usize>,
    /// Maximum live hull facets, including facets created by one insertion.
    pub maximum_facets: Option<usize>,
    /// Maximum coordinate cells or half-space intersections in an exact calculation.
    pub maximum_cells: Option<usize>,
    /// Maximum trimming directions or box corners per operation.
    pub maximum_candidates: Option<usize>,
    /// Maximum convex-distance linear programs per complete comparison. None disables this count cap.
    pub maximum_linear_programs: Option<usize>,
    /// Maximum simplex pivots per convex-distance solve. A zero cap permits no pivot work.
    pub maximum_linear_program_iterations: usize,
}

impl Default for GeometryWorkPolicy {
    /// Return explicit geometry caps without reducing the default candidate search.
    fn default() -> Self {
        Self {
            precision_digits: 12,
            maximum_combinations: Some(1_000_000),
            maximum_facets: Some(100_000),
            maximum_cells: Some(100_000),
            maximum_candidates: None,
            maximum_linear_programs: None,
            maximum_linear_program_iterations: 1000,
        }
    }
}

impl GeometryWorkPolicy {
    /// Validate decimal precision and required positive planar work limits before geometry work.
    pub fn validate(&self) -> RegionResult<()> {
        if self.precision_digits > 15 || self.maximum_combinations == Some(0) {
            return Err(RegionError::InvalidInput("precision_digits must be in 0..=15 and maximum_combinations must be positive or None".into()));
        }
        Ok(())
    }
}

/// Ranking policy for facet or cut deficits. Labels always come from the unweighted deficit signs.
#[derive(Debug, Clone, Default, Serialize)]
pub struct RegionScoringOptions {
    /// Enable aggregate scoring instead of maximum deficit.
    pub enabled: bool,
    /// Positive finite scalar or per-facet ranking weights. None uses unit weights.
    pub weights: Option<Array1<f64>>,
    /// Independent built-in good and bad score rules.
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
    /// Score a finite deficit matrix while retaining its authoritative membership labels.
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
    /// Copy finite sample rows and equally sized labels. Mark all coordinate extrema as shape rows.
    /// Require at least one coordinate. Zero evidence rows are valid.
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

    /// Return extrema of all and inside evidence without copying or relabeling sample rows.
    pub(crate) fn coordinate_extreme_mask(&self) -> Array1<bool> {
        let mut is_shape = Array1::from_elem(self.samples.nrows(), false);
        for select_inside in [false, true] {
            for j in 0..self.samples.ncols() {
                let indices: Vec<usize> = (0..self.samples.nrows())
                    .filter(|&i| !select_inside || self.is_inside[i])
                    .collect();
                if let Some(&first) = indices.first() {
                    let mut low = first;
                    let mut high = first;
                    for i in indices {
                        if self.samples[[i, j]] < self.samples[[low, j]] {
                            low = i;
                        }
                        if self.samples[[i, j]] > self.samples[[high, j]] {
                            high = i;
                        }
                    }
                    is_shape[low] = true;
                    is_shape[high] = true;
                }
            }
        }
        is_shape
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

    /// Replace the shape mask with explicit aligned geometric boundary evidence.
    /// This changes retained diagnostics only. It does not change labels or region membership.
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

/// Inclusive membership and aligned signed ranking scores.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RegionClassification {
    /// One authoritative inside label per query row.
    pub is_inside: Array1<bool>,
    /// Nonpositive inside scores and positive outside scores. Scores need not be distances.
    pub score: Array1<f64>,
}

/// Query, measure, and growth contract shared by native candidate regions.
pub trait CandidateRegion {
    /// Return this immutable geometry's optional native inside-count cache.
    fn measure_count_cache(&self) -> Option<&MeasureCountCache> {
        None
    }
    /// Return the evidence-derived proposal count used by an omitted measure sample request.
    fn default_measure_samples(&self) -> usize {
        10_000
    }
    /// Return the display envelope. It does not replace certified membership bounds.
    fn plot_envelope(&self) -> &DesignBox {
        self.sampling_box()
    }
    /// Return whether initialization or evidence defines a measure. Undefined geometry must not report a false zero.
    fn measure_is_defined(&self) -> bool {
        true
    }
    /// Return the positive-width outer design domain in local coordinate order.
    fn bounds(&self) -> &DesignBox;
    /// Return a containing proposal box. Sampling still requires the geometric membership test.
    fn sampling_box(&self) -> &DesignBox;
    /// Return certified outer membership bounds. Every inside point lies in this box.
    /// This box can contain outside points; disjoint boxes prove an empty intersection.
    fn membership_box(&self) -> Option<&DesignBox> {
        None
    }
    /// Return true for callback-backed or unknown custom geometry. Native mathematical variants return false.
    fn is_dynamic(&self) -> bool {
        true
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
    /// Return exact ambient measure when implemented, or `None` when estimation is required.
    /// Reject unrepresentable computed measures instead of returning a false zero.
    fn exact_measure(&self, policy: &GeometryWorkPolicy) -> RegionResult<Option<f64>>;
    /// Grow by a finite nonnegative fraction of domain widths, keeping the original domain.
    /// Return unavailable geometry when a required complete refit exceeds the policy.
    fn expanded(&self, rate: f64, policy: &GeometryWorkPolicy) -> RegionResult<Self>
    where
        Self: Sized;
}

/// Owned native candidate geometry. Each variant retains its concrete mathematical rule.
#[derive(Debug, Clone, Serialize)]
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
            Self::BoundingBox(region) => Self::BoundingBox(BoundingBoxRegion::from_box(
                region.bounds().clone(),
                initial.clone(),
            )?),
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

/// Return inclusive box labels and normalized signed face deficits for finite query rows.
/// Domain normalization keeps scores dimensionless; zero-width faces use the outer span.
pub(crate) fn classify_box(
    bounds: &DesignBox,
    domain: &DesignBox,
    points: ArrayView2<'_, f64>,
) -> RegionResult<RegionClassification> {
    validate_points(points, bounds.dimension())?;
    let widths = domain.lengths();
    let mut score = Array1::from_elem(points.nrows(), f64::NEG_INFINITY);
    for (i, row) in points.rows().into_iter().enumerate() {
        for j in 0..row.len() {
            let value = ((bounds.lower()[j] - row[j]) / widths[j])
                .max((row[j] - bounds.upper()[j]) / widths[j]);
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

/// Enumerate all `2^dimension` box corners, checking address and caller work limits first.
pub fn box_corners(bounds: &DesignBox, policy: &GeometryWorkPolicy) -> RegionResult<Array2<f64>> {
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
    check_work(count, policy.maximum_candidates, "box corners")?;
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
