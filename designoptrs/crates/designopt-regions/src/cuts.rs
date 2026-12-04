//! Half-space intersections and strict corner removals inside explicit membership envelopes.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::RegionScoringOptions;
use crate::base::{
    box_labels, check_work, checked_volume, classify_box, projection_rounding_factor, unavailable,
    validate_contained, validate_rate,
};
use crate::{
    CandidateRegion, ConvexHullRegion, GeometryStatus, GeometryWorkPolicy, RegionClassification,
    RegionDefinition, RegionError, RegionResult,
};
use designopt_core::DesignBox;
use std::cell::{OnceCell, RefCell};
#[path = "cut_lifecycle.rs"]
mod lifecycle;
pub use lifecycle::{
    CornerGrowthDirection, CornerRegionOptions, PlanarGrowthDirection, PlanarRedundancyRule,
    PlanarRegionOptions, PlanarWitnessSource, ShapeDefinition, prune_corner_cuts_detailed,
    prune_planar_cuts, prune_planar_cuts_by_witness,
};
use lifecycle::{
    detach_corners, evidence_envelope, evidence_rows, extreme_evidence, inside_center,
    moved_evidence, moved_witness, unit_direction,
};
// Fixed-coordinate slice hulls of planar regions. The submodule reads the private planar fields.
#[path = "planar_slice.rs"]
mod slice;
use nalgebra::{DMatrix, DVector};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use serde::Serialize;
pub use slice::{PlanarHullEvidence, PlanarHullOptions, PlanarHullStatus};

/// An inclusive retained half-space through a finite anchor.
/// A point is retained when `(point - anchor) · (inward_normal / normalization) >= 0`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PlanarCut {
    anchor: Array1<f64>,
    inward_normal: Array1<f64>,
    normalization: Array1<f64>,
    /// The validated scaled direction `inward_normal / normalization`, formed once in `new`.
    /// The other two fields determine it, so it is not serialized and it cannot change equality.
    #[serde(skip)]
    direction: Array1<f64>,
}

impl PlanarCut {
    /// Construct a cut from a finite anchor, an inward normal, and positive coordinate scales.
    ///
    /// Every normalization entry must be strictly positive, so a scale cannot reverse the retained side.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for empty or unequal vectors, a nonfinite entry, a nonpositive normalization entry,
    /// or a scaled direction that is zero, nonfinite, or loses a nonzero entry to underflow.
    pub fn new(
        anchor: Array1<f64>,
        inward_normal: Array1<f64>,
        normalization: Array1<f64>,
    ) -> RegionResult<Self> {
        if anchor.is_empty()
            || anchor.len() != inward_normal.len()
            || anchor.len() != normalization.len()
            || anchor
                .iter()
                .chain(inward_normal.iter())
                .chain(normalization.iter())
                .any(|x| !x.is_finite())
            || normalization.iter().any(|x| *x <= 0.0)
        {
            return Err(RegionError::InvalidInput(
                "planar cut vectors must be finite, nonempty, and equally sized, with positive normalization".into(),
            ));
        }
        let direction = &inward_normal / &normalization;
        if direction.iter().any(|x| !x.is_finite())
            || direction.iter().all(|x| *x == 0.0)
            || direction
                .iter()
                .zip(&inward_normal)
                .any(|(&scaled, &normal)| scaled == 0.0 && normal != 0.0)
        {
            return Err(RegionError::InvalidInput(
                "scaled planar cut direction must be finite and nonzero".into(),
            ));
        }
        Ok(Self {
            anchor,
            inward_normal,
            normalization,
            direction,
        })
    }

    /// Return the finite plane anchor in physical coordinates.
    pub fn anchor(&self) -> &Array1<f64> {
        &self.anchor
    }
    /// Return the unscaled inward normal supplied at construction.
    pub fn inward_normal(&self) -> &Array1<f64> {
        &self.inward_normal
    }
    /// Return the finite positive coordinate scales.
    pub fn normalization(&self) -> &Array1<f64> {
        &self.normalization
    }
    /// Return a copy of the scaled physical inward direction `inward_normal / normalization` used by the
    /// membership inequality. The direction is finite and nonzero; `new` forms and validates it once.
    pub fn direction(&self) -> Array1<f64> {
        self.direction.clone()
    }
    /// Return the stored scaled direction without a copy. Its values equal those of `direction`.
    pub(crate) fn scaled_direction(&self) -> &Array1<f64> {
        &self.direction
    }

    /// Return the signed deficit of a finite point of matching dimension. A nonpositive deficit retains the point.
    ///
    /// `tolerance` is a nonnegative offset in projection units. `None` uses the automatic rounding
    /// allowance of [`MembershipHalfSpace`](crate::MembershipHalfSpace), which depends only on this
    /// point and cut, so a point exactly on the plane is retained in every dimension.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a point of another dimension, a nonfinite point, or an invalid tolerance.
    /// `ArithmeticUnavailable` when a nonzero product underflows or the deficit is not finite; a lost
    /// product never becomes a false boundary.
    pub fn deficit(&self, point: ArrayView1<'_, f64>, tolerance: Option<f64>) -> RegionResult<f64> {
        if point.len() != self.anchor.len()
            || point.iter().any(|x| !x.is_finite())
            || tolerance.is_some_and(|v| !v.is_finite() || v < 0.0)
        {
            return Err(RegionError::InvalidInput(
                "planar query needs finite matching coordinates and nonnegative tolerance".into(),
            ));
        }
        self.deficit_prevalidated(point, tolerance)
    }

    /// Return the same signed deficit from already validated finite coordinates.
    /// The caller must supply a point of matching length and a finite nonnegative tolerance or None.
    /// The stored scaled direction keeps the coordinate order and the projection arithmetic of `deficit`.
    /// Keep per-term underflow checks and the final finite-result check for every point.
    pub(crate) fn deficit_prevalidated(
        &self,
        point: ArrayView1<'_, f64>,
        tolerance: Option<f64>,
    ) -> RegionResult<f64> {
        let direction = &self.direction;
        let mut projection = 0.0;
        let mut magnitude = 0.0;
        for j in 0..point.len() {
            if direction[j] == 0.0 {
                continue;
            }
            let displacement = self.anchor[j] - point[j];
            let term = displacement * direction[j];
            if term == 0.0 && displacement != 0.0 && direction[j] != 0.0 {
                return Err(unavailable(
                    GeometryStatus::ArithmeticUnavailable,
                    "a nonzero planar projection term underflowed",
                ));
            }
            projection += term;
            magnitude += term.abs();
        }
        let offset =
            tolerance.unwrap_or(projection_rounding_factor(point.len()) * f64::EPSILON * magnitude);
        let deficit = projection - offset;
        if !deficit.is_finite() || (tolerance.is_none() && !magnitude.is_finite()) {
            return Err(unavailable(
                GeometryStatus::ArithmeticUnavailable,
                "planar projection is outside the floating-point range",
            ));
        }
        Ok(deficit)
    }
}

/// An open axis-aligned orthant removed from a candidate region.
///
/// A point is removed only when every directed inequality is strict, so the orthant boundary stays
/// in the region. A `true` direction removes coordinates above the anchor; `false` removes below it.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CornerCut {
    anchor: Array1<f64>,
    direction: Array1<bool>,
}

impl CornerCut {
    /// Construct a strict corner removal from a finite nonempty anchor and one direction per coordinate.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for an empty or nonfinite anchor, or a direction count that differs from the anchor length.
    pub fn new(anchor: Array1<f64>, direction: Array1<bool>) -> RegionResult<Self> {
        if anchor.is_empty()
            || anchor.len() != direction.len()
            || anchor.iter().any(|x| !x.is_finite())
        {
            return Err(RegionError::InvalidInput(
                "corner cut needs finite nonempty anchor and aligned directions".into(),
            ));
        }
        Ok(Self { anchor, direction })
    }
    /// Return the finite anchor in physical coordinates.
    pub fn anchor(&self) -> &Array1<f64> {
        &self.anchor
    }
    /// Return per-axis removal directions. True removes larger coordinates.
    pub fn direction(&self) -> &Array1<bool> {
        &self.direction
    }

    /// Return the smallest directed coordinate difference. A positive value removes the point.
    /// The score is not a Euclidean distance.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a nonfinite point or a point of another width. `ArithmeticUnavailable` when a
    /// difference overflows.
    pub fn deficit(&self, point: ArrayView1<'_, f64>) -> RegionResult<f64> {
        if point.len() != self.anchor.len() || point.iter().any(|x| !x.is_finite()) {
            return Err(RegionError::InvalidInput(
                "corner query needs finite matching coordinates".into(),
            ));
        }
        self.deficit_prevalidated(point)
    }

    /// Return the same smallest directed difference as `deficit` for an already validated point.
    /// The caller must supply finite coordinates of matching width, for example rows that `classify_box`
    /// has checked. An overflowed difference still returns `ArithmeticUnavailable`.
    pub(crate) fn deficit_prevalidated(&self, point: ArrayView1<'_, f64>) -> RegionResult<f64> {
        let mut minimum = f64::INFINITY;
        for j in 0..point.len() {
            let delta = if self.direction[j] {
                point[j] - self.anchor[j]
            } else {
                self.anchor[j] - point[j]
            };
            if !delta.is_finite() {
                return Err(unavailable(
                    GeometryStatus::ArithmeticUnavailable,
                    "corner difference overflowed",
                ));
            }
            minimum = minimum.min(delta);
        }
        Ok(minimum)
    }

    /// Return whether this cut removes a finite point of matching width: every directed comparison is strict.
    ///
    /// For finite values, the rounded difference `x - a` is positive exactly when `x > a`, so this
    /// label equals the sign of `deficit` whenever `deficit` is available. The caller checks the
    /// width and the overflow-free range, because this comparison does not detect an overflow.
    pub(crate) fn removes(&self, point: ArrayView1<'_, f64>) -> bool {
        (0..point.len()).all(|j| {
            if self.direction[j] {
                point[j] > self.anchor[j]
            } else {
                point[j] < self.anchor[j]
            }
        })
    }
}

/// Remove duplicate and dominated orthants with identical directions, preserving stable order.
/// A smaller signed anchor removes a superset. Exact coordinate comparisons preserve boundary semantics.
pub fn prune_corner_cuts(cuts: &[CornerCut]) -> Vec<CornerCut> {
    let dominates = |a: &CornerCut, b: &CornerCut| -> bool {
        a.direction == b.direction
            && (0..a.anchor.len()).all(|j| {
                if a.direction[j] {
                    a.anchor[j] <= b.anchor[j]
                } else {
                    a.anchor[j] >= b.anchor[j]
                }
            })
    };
    let mut retained: Vec<CornerCut> = Vec::new();
    for cut in cuts {
        if retained.iter().any(|other| dominates(other, cut)) {
            continue;
        }
        retained.retain(|other| !dominates(cut, other));
        retained.push(cut.clone());
    }
    retained
}

/// Successful coordinate optima and their outward-rounded proposal bounds.
#[derive(Debug, Clone)]
struct PlanarSamplingOptima {
    bounds: DesignBox,
    points: Array2<f64>,
    /// Cuts added since these optima were calculated. Only these cuts can cut off a stored optimum.
    new_cuts: Vec<PlanarCut>,
}

/// Exact boundary vertices of one planar description, kept for later geometry comparisons.
///
/// The description depends only on the domain, the envelope, and the cuts. The envelope and the cuts are
/// stored as the key, so a region whose envelope or cuts differ from the key never reuses the rows.
/// The key also holds the vertex method, because the methods count work differently.
/// `count` is the work count of the work-limit check (the planned intersection count of the enumeration,
/// or the used work units of the incremental method), and `cells` the examined work, which a reuse adds
/// to the comparison work again.
#[derive(Debug, Clone)]
pub(crate) struct PlanarVertexCache {
    pub(crate) bounds: DesignBox,
    pub(crate) envelope: DesignBox,
    pub(crate) cuts: Vec<PlanarCut>,
    pub(crate) method: crate::PlanarVertexMethod,
    pub(crate) rows: Vec<Vec<num_rational::BigRational>>,
    pub(crate) count: usize,
    pub(crate) cells: usize,
}

/// A containing box (the envelope) intersected with inclusive half-spaces ([`PlanarCut`]).
///
/// The lifecycle, the proposal box, and redundancy pruning below also apply to [`CornerRemovalRegion`].
///
/// `PlanarRegion::new` and `CornerRemovalRegion::new` start uninitialized: membership is the domain,
/// the observed measure is unavailable, and `Region::needs_initial_evidence` reports this state. The
/// first evidence refresh infers the envelope from the retained in-domain rows; a `from_box` seed
/// supplies it instead. Later refreshes keep that envelope. An update adds cuts, keeps coordinate
/// extrema and surviving anchors, and labels the prepared rows once. Growth moves every cut outward and
/// moves only in-domain evidence copies.
///
/// The proposal box ([`CandidateRegion::sampling_box`]) can be tighter than the envelope. A planar region
/// moves one face per axis-aligned cut and tightens other cuts with bounded coordinate linear programs.
/// A corner region tightens through bounded strict-orthant slice proofs. A failed or capped tightening
/// keeps the wider box, so a proposal box never excludes a member. A narrowing update reuses a stored
/// coordinate optimum when it satisfies every cut added since its solve.
///
/// A moved cut whose half-space keeps the whole domain is deleted. Redundancy pruning has two levels.
/// Cheap pruning merges planar cuts with exactly equal unit normals, and removes duplicate or dominated
/// corner orthants. Detailed pruning proves redundancy: bounded linear programs for planar cuts, and a
/// coverage proof over a coordinate partition (anchor knots and interval interiors, strict boundaries
/// included) for corner cuts. A failed solve, an exhausted partition cap, or an interval without a
/// representable midpoint keeps the cut, so pruning never removes a bounding cut without proof
/// (except under the opt-in planar `Witness` rule). Detailed proofs run only at cadence slots of
/// cut-adding, non-trial updates. Delayed pruning saves work but can change later evidence, growth, and
/// region quality. Near-parallel planar normals stay distinct.
///
/// ```
/// use designopt_core::DesignBox;
/// use designopt_regions::{CandidateRegion, PlanarCut, PlanarRegion, RegionResult};
/// use ndarray::array;
///
/// # fn main() -> RegionResult<()> {
/// let domain = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0])?;
/// // Keep x + y <= 1: the inward normal points toward smaller sums.
/// let cut = PlanarCut::new(array![0.5, 0.5], array![-1.0, -1.0], array![1.0, 1.0])?;
/// let region = PlanarRegion::from_box(domain.clone(), domain, vec![cut])?;
/// let labels = region.classify(array![[0.2, 0.2], [0.8, 0.8]].view())?.is_inside;
/// assert_eq!(labels, array![true, false]);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Serialize)]
pub struct PlanarRegion {
    bounds: DesignBox,
    envelope: DesignBox,
    cuts: Vec<PlanarCut>,
    definition: Option<RegionDefinition>,
    scoring: RegionScoringOptions,
    options: PlanarRegionOptions,
    redundancy_witnesses: Vec<Option<Array1<f64>>>,
    #[serde(skip)]
    sampling_cache: OnceCell<DesignBox>,
    #[serde(skip)]
    sampling_optima: RefCell<Option<PlanarSamplingOptima>>,
    initialized: bool,
    redundancy_check_count: usize,
    #[serde(skip)]
    measure_cache: crate::base::MeasureCountCache,
    /// Exact vertices of the last geometry comparison. A clone keeps them, so the prior region of the next
    /// comparison needs no second enumeration. The stored key decides reuse.
    #[serde(skip)]
    vertex_cache: RefCell<Option<Box<PlanarVertexCache>>>,
}

impl PlanarRegion {
    /// Return the exact vertex cache of geometry comparisons. Its key decides whether its rows apply.
    pub(crate) fn vertex_cache(&self) -> &RefCell<Option<Box<PlanarVertexCache>>> {
        &self.vertex_cache
    }
    /// Return a separate region initialized from a contained local box, retaining scoring configuration.
    /// Initialization clears old cuts and evidence. Fixed coordinates are valid in the initial box.
    pub fn initialize_from_box(&self, initial: &DesignBox) -> RegionResult<Self> {
        validate_contained(&self.bounds, initial)?;
        let mut initialized = self.clone();
        initialized.envelope = initial.clone();
        initialized.cuts.clear();
        initialized.definition = None;
        initialized.initialized = true;
        initialized.redundancy_check_count = 0;
        initialized.redundancy_witnesses.clear();
        initialized.sampling_cache.take();
        initialized.sampling_optima.replace(None);
        initialized.measure_cache.clear();
        Ok(initialized)
    }
    /// Intersect the complete positive-width domain with half-space cuts of the same dimension.
    ///
    /// The region starts uninitialized; the first evidence refresh infers its envelope.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for an invalid domain or a cut of another dimension.
    pub fn new(bounds: DesignBox, cuts: Vec<PlanarCut>) -> RegionResult<Self> {
        let envelope = bounds.clone();
        let mut region = Self::from_box(bounds, envelope, cuts)?;
        region.initialized = false;
        Ok(region)
    }
    /// Restrict the region to a contained envelope and half-space cuts of the same dimension.
    /// Fixed envelope coordinates are valid seeds and have zero measure.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for an invalid domain, an envelope outside the domain, or a cut of another dimension.
    pub fn from_box(
        bounds: DesignBox,
        envelope: DesignBox,
        cuts: Vec<PlanarCut>,
    ) -> RegionResult<Self> {
        validate_contained(&bounds, &envelope)?;
        if cuts
            .iter()
            .any(|cut| cut.anchor.len() != bounds.dimension())
        {
            return Err(RegionError::InvalidInput(
                "planar cuts and region dimension differ".into(),
            ));
        }
        Ok(Self {
            bounds,
            envelope,
            cuts,
            definition: None,
            scoring: RegionScoringOptions::default(),
            options: PlanarRegionOptions::default(),
            redundancy_witnesses: Vec::new(),
            sampling_cache: OnceCell::new(),
            sampling_optima: RefCell::new(None),
            initialized: true,
            redundancy_check_count: 0,
            measure_cache: crate::base::MeasureCountCache::default(),
            vertex_cache: RefCell::new(None),
        })
    }
    /// Return the stored half-space cuts in their defining order.
    pub fn cuts(&self) -> &[PlanarCut] {
        &self.cuts
    }
    /// Select geometric-mean scores for inside rows and violation-norm scores for outside rows when true.
    /// This changes ranking only. Every half-space remains required for membership.
    pub fn with_variant_score(mut self, enabled: bool) -> Self {
        self.scoring.enabled = enabled;
        self
    }
    /// Attach finite evidence using this region's geometric labels, ignoring external model labels.
    pub fn with_evidence(mut self, samples: ArrayView2<'_, f64>) -> RegionResult<Self> {
        let infer = !self.initialized && self.definition.is_none();
        if infer {
            self.envelope = evidence_envelope(samples, &self.bounds)?;
            self.sampling_optima.replace(None);
        }
        self.measure_cache.clear();
        self.sampling_cache.take();
        let labels = self.classify(samples)?.is_inside;
        self.definition = Some(RegionDefinition::new(samples.to_owned(), labels)?);
        if infer {
            let active = self.definition.as_ref().unwrap().active_design();
            self.envelope = evidence_envelope(active.view(), &self.bounds)?;
            self.initialized = true;
        }
        self.mark_anchors()?;
        Ok(self)
    }
    /// Add a matching-dimensional half-space and recompute any retained geometric evidence labels.
    pub fn with_cut(self, cut: PlanarCut) -> RegionResult<Self> {
        if cut.anchor.len() != self.bounds.dimension() {
            return Err(RegionError::InvalidInput("cut dimension differs".into()));
        }
        self.updated(
            Array2::zeros((0, self.bounds.dimension())).view(),
            &[cut],
            false,
        )
    }

    /// Enumerate the vertices of the bounded half-space intersection, one row per vertex.
    ///
    /// The method solves each combination of `dimension` boundary planes and keeps the points that satisfy
    /// every inequality. It returns an empty matrix for an exactly empty or zero-vertex intersection.
    ///
    /// # Errors
    ///
    /// `Degenerate` for an envelope with a zero-width coordinate. `InvalidInput` for an invalid policy.
    /// `WorkLimit` when the combination count exceeds [`GeometryWorkPolicy::maximum_combinations`],
    /// checked before enumeration. Unavailable geometry for near-singular systems that could define
    /// vertices. The envelope never replaces the polytope.
    pub fn vertices(&self, policy: &GeometryWorkPolicy) -> RegionResult<Array2<f64>> {
        let dimension = self.bounds.dimension();
        if self.envelope.lengths().iter().any(|v| *v <= 0.0) {
            return Err(unavailable(
                GeometryStatus::Degenerate,
                "planar vertex enumeration needs positive envelope spans",
            ));
        }
        let widths = self.envelope.lengths();
        let mut normals: Vec<Array1<f64>> = Vec::new();
        let mut offsets: Vec<f64> = Vec::new();
        for j in 0..dimension {
            let mut lower = Array1::zeros(dimension);
            lower[j] = -1.0;
            let mut upper = Array1::zeros(dimension);
            upper[j] = 1.0;
            normals.push(lower);
            offsets.push(0.0);
            normals.push(upper);
            offsets.push(1.0);
        }
        for cut in &self.cuts {
            let inward = cut.direction();
            let outward = -(&inward * &widths);
            let norm = outward.iter().fold(0.0_f64, |norm, &v| norm.hypot(v));
            let offset = inward.dot(&(&self.envelope.lower().to_owned() - &cut.anchor));
            if !norm.is_finite() || norm == 0.0 || !offset.is_finite() {
                return Err(unavailable(
                    GeometryStatus::ArithmeticUnavailable,
                    "normalized planar equation is unavailable",
                ));
            }
            normals.push(outward / norm);
            offsets.push(offset / norm);
        }
        let count = combination_count(normals.len(), dimension)?;
        policy.validate()?;
        check_work(
            count,
            policy.maximum_combinations,
            "planar boundary intersections",
        )?;
        let tolerance = 256.0 * f64::EPSILON * (dimension as f64).powf(1.5);
        // Exact duplicate or opposite unit normals prove a dependent plane set. The pair table is built once.
        // A combination with such a pair has no vertex: its matrix is exactly singular, so its computed smallest
        // singular value lies at rounding level, below `tolerance`, and the SVD test would skip the set.
        // The pair test skips it first, so these sets need neither the matrix nor the SVD.
        // One coordinate has no plane pair in a combination, so it needs no test. A table of every pair costs
        // planes^2 bytes; above `MAXIMUM_PAIR_TABLE` entries each pair is compared directly, with the same result.
        const MAXIMUM_PAIR_TABLE: usize = 1 << 22;
        let planes = normals.len();
        let pair_is_dependent = |first: usize, second: usize| {
            (0..dimension).all(|j| normals[first][j] == normals[second][j])
                || (0..dimension).all(|j| normals[first][j] == -normals[second][j])
        };
        let table =
            (dimension > 1 && planes.saturating_mul(planes) <= MAXIMUM_PAIR_TABLE).then(|| {
                let mut dependent = vec![false; planes * planes];
                for first in 0..planes {
                    for second in 0..first {
                        let is_dependent = pair_is_dependent(first, second);
                        dependent[first * planes + second] = is_dependent;
                        dependent[second * planes + first] = is_dependent;
                    }
                }
                dependent
            });
        let dependent = |first: usize, second: usize| match &table {
            Some(table) => table[first * planes + second],
            None => pair_is_dependent(first, second),
        };
        let mut indices: Vec<usize> = (0..dimension).collect();
        let mut vertices: Vec<Array1<f64>> = Vec::new();
        loop {
            let exactly_dependent =
                (0..dimension).any(|i| (0..i).any(|j| dependent(indices[i], indices[j])));
            if exactly_dependent {
                if !next_combination(&mut indices, planes) {
                    break;
                }
                continue;
            }
            // Other near-singular sets lack a reliable vertex and must not disappear silently.
            let matrix = DMatrix::from_fn(dimension, dimension, |i, j| normals[indices[i]][j]);
            let rhs = DVector::from_iterator(dimension, indices.iter().map(|&i| offsets[i]));
            let svd = matrix.clone().svd(false, false);
            let smallest = svd.singular_values[dimension - 1];
            if smallest > tolerance {
                if let Some(solution) = matrix.lu().solve(&rhs) {
                    let unit = Array1::from_iter(solution.iter().copied());
                    if unit.iter().any(|x| !x.is_finite()) {
                        return Err(unavailable(
                            GeometryStatus::ArithmeticUnavailable,
                            "planar intersection overflowed",
                        ));
                    }
                    if normals
                        .iter()
                        .zip(&offsets)
                        .all(|(normal, &offset)| normal.dot(&unit) <= offset + tolerance)
                        && !vertices
                            .iter()
                            .any(|old| (&unit - old).iter().all(|v| v.abs() <= tolerance))
                    {
                        vertices.push(unit);
                    }
                }
            } else {
                return Err(unavailable(
                    GeometryStatus::ArithmeticUnavailable,
                    "a planar boundary intersection is poorly conditioned",
                ));
            }
            if !next_combination(&mut indices, planes) {
                break;
            }
        }
        let mut result = Array2::zeros((vertices.len(), dimension));
        for (i, unit) in vertices.iter().enumerate() {
            for j in 0..dimension {
                result[[i, j]] = (self.envelope.lower()[j] + unit[j].clamp(0.0, 1.0) * widths[j])
                    .clamp(self.envelope.lower()[j], self.envelope.upper()[j]);
            }
        }
        if self
            .classify(result.view())?
            .is_inside
            .iter()
            .any(|inside| !*inside)
        {
            return Err(unavailable(
                GeometryStatus::HullConsistency,
                "enumerated planar vertices disagree with geometric membership",
            ));
        }
        Ok(result)
    }

    /// Build a real convex hull from the enumerated vertices under the same work policy.
    ///
    /// # Errors
    ///
    /// The errors of [`vertices`](Self::vertices) and [`ConvexHullRegion::fit`]. Empty and lower-dimensional
    /// intersections return unavailable geometry.
    pub fn convex_hull(&self, policy: &GeometryWorkPolicy) -> RegionResult<ConvexHullRegion> {
        let vertices = self.vertices(policy)?;
        ConvexHullRegion::fit(
            self.bounds.clone(),
            vertices.view(),
            Array1::from_elem(vertices.nrows(), true).view(),
            policy,
        )
    }
}

impl PlanarRegion {
    /// Classify finite rows against the cuts and, when `include_envelope` is true, the envelope.
    ///
    /// `tolerance` overrides the stored projection tolerance for this query (finite, nonnegative).
    /// The result has one label per row (inside the box and every cut) and one score per row. Without
    /// variant scoring, the score of a row is the larger of its box score and its largest cut deficit.
    /// Deficits are formed row by row and cut by cut, so the first arithmetic error does not depend on
    /// the batch size.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for invalid rows or tolerance. `ArithmeticUnavailable` for a deficit or box score
    /// that cannot be represented.
    pub fn classify_with_options(
        &self,
        samples: ArrayView2<'_, f64>,
        include_envelope: bool,
        tolerance: Option<f64>,
    ) -> RegionResult<RegionClassification> {
        if tolerance.is_some_and(|value| !value.is_finite() || value < 0.0) {
            return Err(RegionError::InvalidInput(
                "projection tolerance must be finite and nonnegative".into(),
            ));
        }
        let tolerance = tolerance.or(self.options.tolerance);
        let mut result = classify_box(
            if include_envelope {
                &self.envelope
            } else {
                &self.bounds
            },
            samples,
        )?;
        // The box checks every query coordinate first. Cut construction checks matching dimensions.
        if self.scoring.enabled {
            let mut deficits = Array2::zeros((samples.nrows(), self.cuts.len()));
            for (i, row) in samples.rows().into_iter().enumerate() {
                for (j, cut) in self.cuts.iter().enumerate() {
                    deficits[[i, j]] = cut.deficit_prevalidated(row, tolerance)?;
                }
            }
            combine_cut_scores(&mut result, deficits.view(), &self.scoring)?;
            return Ok(result);
        }
        let mut deficits = Vec::with_capacity(self.cuts.len());
        for (i, row) in samples.rows().into_iter().enumerate() {
            deficits.clear();
            for cut in &self.cuts {
                deficits.push(cut.deficit_prevalidated(row, tolerance)?);
            }
            fold_cut_score(&mut result, i, &deficits);
        }
        Ok(result)
    }

    /// Return the inside labels of [`classify_with_options`](Self::classify_with_options) without any score.
    ///
    /// This is the score-free path of [`CandidateRegion::inside_labels`]: coordinate comparisons for the
    /// envelope (or the domain), then the cuts in order up to the first positive deficit. With variant
    /// scoring the method returns the labels of the scored path.
    ///
    /// # Errors
    ///
    /// An invalid tolerance or invalid rows, and the arithmetic errors of the cuts that are tested (a
    /// nonzero term that underflows, a deficit outside the floating-point range).
    pub fn inside_labels_with_options(
        &self,
        samples: ArrayView2<'_, f64>,
        include_envelope: bool,
        tolerance: Option<f64>,
    ) -> RegionResult<Array1<bool>> {
        if self.scoring.enabled {
            return Ok(self
                .classify_with_options(samples, include_envelope, tolerance)?
                .is_inside);
        }
        if tolerance.is_some_and(|value| !value.is_finite() || value < 0.0) {
            return Err(RegionError::InvalidInput(
                "projection tolerance must be finite and nonnegative".into(),
            ));
        }
        let tolerance = tolerance.or(self.options.tolerance);
        let mut inside = box_labels(
            if include_envelope {
                &self.envelope
            } else {
                &self.bounds
            },
            samples,
        )?;
        for (label, row) in inside.iter_mut().zip(samples.rows()) {
            if !*label {
                continue;
            }
            for cut in &self.cuts {
                if cut.deficit_prevalidated(row, tolerance)? > 0.0 {
                    *label = false;
                    break;
                }
            }
        }
        Ok(inside)
    }
}

impl CandidateRegion for PlanarRegion {
    fn membership_box(&self) -> Option<&DesignBox> {
        Some(&self.envelope)
    }
    fn is_dynamic(&self) -> bool {
        false
    }
    /// Membership is the envelope intersected with every retained cut, with the stored tolerance.
    fn membership_half_spaces(&self) -> Option<Vec<crate::MembershipHalfSpace>> {
        Some(
            self.cuts
                .iter()
                .map(|cut| crate::MembershipHalfSpace {
                    anchor: cut.anchor.clone(),
                    direction: cut.direction(),
                    tolerance: self.options.tolerance,
                })
                .collect(),
        )
    }
    fn bounds(&self) -> &DesignBox {
        &self.bounds
    }
    fn sampling_box(&self) -> &DesignBox {
        self.sampling_cache.get_or_init(|| {
            self.tightened_box()
                .unwrap_or_else(|_| self.envelope.clone())
        })
    }
    fn measure_is_defined(&self) -> bool {
        self.initialized || self.definition.is_some()
    }
    fn measure_count_cache(&self) -> Option<&crate::base::MeasureCountCache> {
        Some(&self.measure_cache)
    }
    fn default_measure_samples(&self) -> usize {
        self.options.measure_samples.unwrap_or_else(|| {
            self.options.measure_estimation_factor.saturating_mul(
                self.definition
                    .as_ref()
                    .map_or(1, |value| value.samples().nrows().max(1)),
            )
        })
    }
    fn definition(&self) -> Option<&RegionDefinition> {
        self.definition.as_ref()
    }
    fn classify(&self, samples: ArrayView2<'_, f64>) -> RegionResult<RegionClassification> {
        self.classify_with_options(samples, true, None)
    }
    fn inside_labels(&self, samples: ArrayView2<'_, f64>) -> RegionResult<Array1<bool>> {
        self.inside_labels_with_options(samples, true, None)
    }
    fn exact_measure(&self, _policy: &GeometryWorkPolicy) -> RegionResult<Option<f64>> {
        if !self.measure_is_defined() {
            return Ok(None);
        }
        if self.cuts.is_empty() {
            Ok(Some(checked_volume(&self.envelope)?))
        } else {
            Ok(None)
        }
    }
    fn expanded(&self, rate: f64, _policy: &GeometryWorkPolicy) -> RegionResult<Self> {
        validate_rate(rate)?;
        if rate == 0.0 || (!self.initialized && self.definition.is_none()) {
            return Ok(self.clone());
        }
        let grown_envelope = self.sampling_box().grow(&self.bounds, rate)?;
        let mut grown = self.clone();
        grown.envelope = grown_envelope;
        grown.sampling_cache.take();
        grown.sampling_optima.replace(None);
        grown.measure_cache.clear();
        if self.definition.is_none() && self.cuts.is_empty() {
            return Ok(grown);
        }
        let center = inside_center(self.definition.as_ref(), &self.bounds)?;
        let center_unit = self
            .bounds
            .unit_coordinates(center.clone().insert_axis(ndarray::Axis(0)).view())?
            .row(0)
            .to_owned();
        let widths = self.bounds.lengths();
        let mut cuts = Vec::new();
        // The grown envelope is the grown sampling box when every kept plane moved by the full rate.
        let mut every_plane_moved_by_rate =
            self.options.growth_direction == PlanarGrowthDirection::PlaneDirection;
        // Stored witnesses move with their planes. A witness lies on its plane, and the plane moves by
        // the displacement of its anchor, so the moved witness lies on the moved plane. The next detailed pass
        // checks every stored witness against the other cuts before it trusts it, so a moved witness that
        // no longer holds only costs that check. A deleted cut drops its witness, so the list stays aligned.
        let has_witnesses = self.redundancy_witnesses.len() == self.cuts.len();
        let mut witnesses = Vec::new();
        for (index, cut) in self.cuts.iter().enumerate() {
            let anchor_unit = self
                .bounds
                .unit_coordinates(cut.anchor.clone().insert_axis(ndarray::Axis(0)).view())?
                .row(0)
                .to_owned();
            let vector = match self.options.growth_direction {
                PlanarGrowthDirection::PlaneDirection => -(cut.scaled_direction() * &widths),
                PlanarGrowthDirection::AwayFromCenter => {
                    if self.options.normalize_growth_direction {
                        &anchor_unit - &center_unit
                    } else {
                        &cut.anchor - &center
                    }
                }
            };
            let direction = unit_direction(vector.view())?;
            let target = &anchor_unit + &(direction * rate);
            let next = target.mapv(|value| value.clamp(0.0, 1.0));
            let is_clipped = next != target;
            let anchor = self
                .bounds
                .interpolate(next.view().insert_axis(ndarray::Axis(0)))?
                .row(0)
                .to_owned();
            let moved =
                PlanarCut::new(anchor, cut.inward_normal.clone(), cut.normalization.clone())?;
            // A cut is deleted only after its move, when its half-space retains the domain.
            if cut_restricts_domain(&moved, &self.bounds)? {
                if has_witnesses {
                    witnesses.push(match &self.redundancy_witnesses[index] {
                        Some(point) => Some(moved_witness(
                            &self.bounds,
                            point,
                            (&next - &anchor_unit).view(),
                        )?),
                        None => None,
                    });
                }
                cuts.push(moved);
                every_plane_moved_by_rate &= !is_clipped;
            }
        }
        if self.options.check_redundant_trimming_growth && cuts.len() > 1 {
            (cuts, witnesses) = prune_planar_cuts(
                &cuts,
                &self.bounds,
                self.options.redundancy_margin,
                false,
                &witnesses,
            )?;
        }
        grown.redundancy_witnesses = witnesses;
        grown.cuts = cuts;
        let empty = Array2::zeros((0, self.bounds.dimension()));
        let prior = self
            .definition
            .as_ref()
            .map_or(empty.view(), |definition| definition.samples().view());
        let moved = moved_evidence(
            prior,
            &self.bounds,
            &center,
            rate,
            self.options.normalize_growth_direction,
            1.0,
        )?;
        let anchors: Vec<_> = grown.cuts.iter().map(|cut| cut.anchor.clone()).collect();
        let evidence = evidence_rows(
            &[prior, moved.view()],
            &anchors,
            self.bounds.dimension(),
            self.options.check_duplicate_points_growth,
        )?;
        grown = grown.with_evidence(evidence.view())?;
        // Moving a plane outward by the rate moves each stored optimum along its own axis by at most the rate.
        // The moved point stays in the grown region and reaches a face of the grown envelope.
        // That envelope is therefore the smallest box of the region, and no linear program is needed.
        if every_plane_moved_by_rate && let Some(optima) = self.sampling_optima.borrow().as_ref() {
            let dimension = widths.len();
            let mut points = optima.points.clone();
            for j in 0..dimension {
                let shift = rate * widths[j];
                points[[j, j]] = (points[[j, j]] - shift).max(self.bounds.lower()[j]);
                points[[dimension + j, j]] =
                    (points[[dimension + j, j]] + shift).min(self.bounds.upper()[j]);
            }
            let _ = grown.sampling_cache.set(grown.envelope.clone());
            grown.sampling_optima.replace(Some(PlanarSamplingOptima {
                bounds: grown.envelope.clone(),
                points,
                new_cuts: Vec::new(),
            }));
        }
        Ok(grown)
    }
}

/// An explicit membership envelope with open orthants ([`CornerCut`]) removed.
///
/// Orthant boundaries remain inside. The region can be nonconvex or disconnected.
/// [`PlanarRegion`] describes the shared lifecycle, the proposal box, and redundancy pruning.
#[derive(Debug, Clone, Serialize)]
pub struct CornerRemovalRegion {
    bounds: DesignBox,
    envelope: DesignBox,
    cuts: Vec<CornerCut>,
    definition: Option<RegionDefinition>,
    scoring: RegionScoringOptions,
    options: CornerRegionOptions,
    initialized: bool,
    redundancy_check_count: usize,
    /// Sampling box and whether its face search was complete: no face stopped at `sampling_box_maximum_points`.
    /// A complete box is the smallest box of the region, or the start box of a proven empty region.
    #[serde(skip)]
    sampling_cache: OnceCell<(DesignBox, bool)>,
    /// Box that contains the region and starts the face search. None starts from the envelope.
    /// The result differs from an envelope start only when `sampling_box_maximum_points` stops a face.
    #[serde(skip)]
    sampling_start: Option<DesignBox>,
    #[serde(skip)]
    measure_cache: crate::base::MeasureCountCache,
    /// Cell sum of the last exact measure, with the envelope and cuts it describes. A clone keeps it, so a
    /// repeated measure of the same geometry needs no second cell loop. The stored key decides reuse.
    #[serde(skip)]
    exact_measure_cache: RefCell<Option<Box<CornerMeasureCache>>>,
    /// Exact boundary faces of the last geometry comparison. A clone keeps them, so the prior region of the next
    /// comparison needs no second partition. The stored key decides reuse.
    #[serde(skip)]
    face_cache: RefCell<Option<Box<CornerFaceCache>>>,
}

/// Return whether two coordinate vectors hold the same values bit for bit.
fn same_bits(first: &Array1<f64>, second: &Array1<f64>) -> bool {
    first.len() == second.len()
        && first
            .iter()
            .zip(second)
            .all(|(left, right)| left.to_bits() == right.to_bits())
}

/// Return whether two boxes hold the same bounds bit for bit.
fn same_box(first: &DesignBox, second: &DesignBox) -> bool {
    same_bits(first.lower(), second.lower()) && same_bits(first.upper(), second.upper())
}

/// Return whether two corner cut lists hold the same cuts in the same order, with anchors equal bit for bit.
fn same_corner_cuts(first: &[CornerCut], second: &[CornerCut]) -> bool {
    first.len() == second.len()
        && first.iter().zip(second).all(|(left, right)| {
            left.direction == right.direction && same_bits(&left.anchor, &right.anchor)
        })
}

/// Cell sum of one exact corner measure, kept for later measures of the same geometry.
///
/// The cell sum depends only on the envelope and the cuts, so they are stored as the key and compared bit
/// for bit before a reuse. A region whose envelope or cuts differ from the key never reuses the value.
/// `value` is the result of the cell loop: the compensated sum of the kept cells, or `None` when a cell volume
/// or the sum is not representable. The cell count and its cap are checked again at each call.
#[derive(Debug, Clone)]
pub(crate) struct CornerMeasureCache {
    envelope: DesignBox,
    cuts: Vec<CornerCut>,
    value: Option<f64>,
}

impl CornerMeasureCache {
    /// Return whether this value describes the envelope and the cuts, comparing every coordinate bit for bit.
    fn describes(&self, envelope: &DesignBox, cuts: &[CornerCut]) -> bool {
        same_box(&self.envelope, envelope) && same_corner_cuts(&self.cuts, cuts)
    }
}

/// Canonical boundary faces of one corner description, kept for later geometry comparisons.
///
/// The faces depend only on the domain, the sampling box, the cuts, and the decimal precision of the comparison.
/// These are stored as the key and compared bit for bit before a reuse, so a region whose description differs
/// never reuses the faces. `cells` is the partition work of the reconstruction (cells plus boundary strata),
/// which a reuse adds to the comparison work again. Errors are never stored.
#[derive(Debug, Clone)]
pub(crate) struct CornerFaceCache {
    bounds: DesignBox,
    sampling_box: DesignBox,
    cuts: Vec<CornerCut>,
    precision_digits: u32,
    pub(crate) faces: Array2<f64>,
    pub(crate) cells: usize,
}

impl CornerFaceCache {
    /// Store the faces of `region` at `precision_digits`, with `cells` units of partition work.
    pub(crate) fn new(
        region: &CornerRemovalRegion,
        precision_digits: u32,
        faces: Array2<f64>,
        cells: usize,
    ) -> Self {
        Self {
            bounds: region.bounds.clone(),
            sampling_box: region.sampling_box().clone(),
            cuts: region.cuts.clone(),
            precision_digits,
            faces,
            cells,
        }
    }

    /// Return whether these faces describe `region` at `precision_digits`, comparing every coordinate bit for bit.
    pub(crate) fn describes(&self, region: &CornerRemovalRegion, precision_digits: u32) -> bool {
        self.precision_digits == precision_digits
            && same_box(&self.bounds, &region.bounds)
            && same_box(&self.sampling_box, region.sampling_box())
            && same_corner_cuts(&self.cuts, &region.cuts)
    }
}

impl CornerRemovalRegion {
    /// Return a separate region initialized from a contained local box, retaining scoring configuration.
    /// Initialization clears old cuts and evidence. Fixed coordinates are valid in the initial box.
    pub fn initialize_from_box(&self, initial: &DesignBox) -> RegionResult<Self> {
        validate_contained(&self.bounds, initial)?;
        let mut initialized = self.clone();
        initialized.envelope = initial.clone();
        initialized.cuts.clear();
        initialized.definition = None;
        initialized.initialized = true;
        initialized.redundancy_check_count = 0;
        initialized.sampling_cache.take();
        initialized.sampling_start = None;
        initialized.measure_cache.clear();
        Ok(initialized)
    }
    /// Remove strict corners of the same dimension from the complete positive-width domain.
    ///
    /// The region starts uninitialized; the first evidence refresh infers its envelope.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for an invalid domain or a cut of another dimension.
    pub fn new(bounds: DesignBox, cuts: Vec<CornerCut>) -> RegionResult<Self> {
        let envelope = bounds.clone();
        let mut region = Self::from_box(bounds, envelope, cuts)?;
        region.initialized = false;
        Ok(region)
    }
    /// Restrict membership to a contained envelope and remove the supplied open orthants.
    /// Fixed envelope coordinates are valid zero-measure seeds.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for an invalid domain, an envelope outside the domain, or a cut of another dimension.
    pub fn from_box(
        bounds: DesignBox,
        envelope: DesignBox,
        cuts: Vec<CornerCut>,
    ) -> RegionResult<Self> {
        validate_contained(&bounds, &envelope)?;
        if cuts
            .iter()
            .any(|cut| cut.anchor.len() != bounds.dimension())
        {
            return Err(RegionError::InvalidInput(
                "corner cut dimension differs".into(),
            ));
        }
        Ok(Self {
            bounds,
            envelope,
            cuts,
            definition: None,
            scoring: RegionScoringOptions::default(),
            options: CornerRegionOptions::default(),
            initialized: true,
            redundancy_check_count: 0,
            sampling_cache: OnceCell::new(),
            sampling_start: None,
            measure_cache: crate::base::MeasureCountCache::default(),
            exact_measure_cache: RefCell::new(None),
            face_cache: RefCell::new(None),
        })
    }
    /// Return the boundary-face cache of geometry comparisons. Its key decides whether its faces apply.
    pub(crate) fn face_cache(&self) -> &RefCell<Option<Box<CornerFaceCache>>> {
        &self.face_cache
    }
    /// Return the undominated strict corner removals in stable order.
    pub fn cuts(&self) -> &[CornerCut] {
        &self.cuts
    }
    /// Select geometric-mean/norm aggregate scores when true. This changes ranking, not membership.
    pub fn with_variant_score(mut self, enabled: bool) -> Self {
        self.scoring.enabled = enabled;
        self
    }
    /// Attach finite evidence labeled by this region's own bounded geometric membership.
    pub fn with_evidence(mut self, samples: ArrayView2<'_, f64>) -> RegionResult<Self> {
        let infer = !self.initialized && self.definition.is_none();
        if infer {
            self.envelope = evidence_envelope(samples, &self.bounds)?;
            self.sampling_start = None;
        }
        self.measure_cache.clear();
        self.sampling_cache.take();
        let labels = self.inside_labels(samples)?;
        self.definition = Some(RegionDefinition::new(samples.to_owned(), labels)?);
        if infer {
            let active = self.definition.as_ref().unwrap().active_design();
            self.envelope = evidence_envelope(active.view(), &self.bounds)?;
            self.initialized = true;
        }
        self.mark_anchors()?;
        Ok(self)
    }
    /// Add a matching-dimensional strict orthant, prune dominated cuts, and refresh geometric evidence labels.
    pub fn with_cut(self, cut: CornerCut) -> RegionResult<Self> {
        if cut.anchor.len() != self.bounds.dimension() {
            return Err(RegionError::InvalidInput("cut dimension differs".into()));
        }
        self.updated(
            Array2::zeros((0, self.bounds.dimension())).view(),
            &[cut],
            false,
        )
    }
}

impl CornerRemovalRegion {
    /// Classify finite rows against the corner removals and, when `include_envelope` is true, the envelope.
    ///
    /// The result has one label and one score per row.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for invalid rows. `ArithmeticUnavailable` for an overflowed difference (the first
    /// in row and cut order) or a box score that cannot be represented.
    pub fn classify_with_options(
        &self,
        samples: ArrayView2<'_, f64>,
        include_envelope: bool,
    ) -> RegionResult<RegionClassification> {
        let mut result = classify_box(
            if include_envelope {
                &self.envelope
            } else {
                &self.bounds
            },
            samples,
        )?;
        if self.scoring.enabled {
            let mut deficits = Array2::zeros((samples.nrows(), self.cuts.len()));
            for (i, row) in samples.rows().into_iter().enumerate() {
                for (j, cut) in self.cuts.iter().enumerate() {
                    deficits[[i, j]] = cut.deficit_prevalidated(row)?;
                }
            }
            combine_cut_scores(&mut result, deficits.view(), &self.scoring)?;
            return Ok(result);
        }
        let mut deficits = Vec::with_capacity(self.cuts.len());
        for (i, row) in samples.rows().into_iter().enumerate() {
            deficits.clear();
            for cut in &self.cuts {
                deficits.push(cut.deficit_prevalidated(row)?);
            }
            fold_cut_score(&mut result, i, &deficits);
        }
        Ok(result)
    }

    /// Return the inside labels of [`classify_with_options`](Self::classify_with_options) without any score.
    ///
    /// This is the score-free path of [`CandidateRegion::inside_labels`]: coordinate comparisons for the
    /// envelope (or the domain), then the cuts in order up to the first one that removes the row. For
    /// finite values `x - a > 0` exactly when `x > a`, also when the rounded difference overflows, so
    /// the comparison gives the label in every case. With variant scoring the method returns the
    /// labels of the scored path, with its errors.
    ///
    /// # Errors
    ///
    /// Without variant scoring, `InvalidInput` for invalid rows only.
    pub fn inside_labels_with_options(
        &self,
        samples: ArrayView2<'_, f64>,
        include_envelope: bool,
    ) -> RegionResult<Array1<bool>> {
        if self.scoring.enabled {
            return Ok(self
                .classify_with_options(samples, include_envelope)?
                .is_inside);
        }
        let mut inside = box_labels(
            if include_envelope {
                &self.envelope
            } else {
                &self.bounds
            },
            samples,
        )?;
        for (label, row) in inside.iter_mut().zip(samples.rows()) {
            if *label && self.cuts.iter().any(|cut| cut.removes(row)) {
                *label = false;
            }
        }
        Ok(inside)
    }

    /// Return the cell sum of the exact corner measure over the anchor-coordinate partition `axes`.
    ///
    /// Inputs: the sorted knots of each axis without duplicates, from the envelope faces and the anchor
    /// coordinates inside the envelope, and their cell count `cells`. Output: the compensated sum of the volumes
    /// of the cells that no cut removes, in cell order, or None when a cell volume is zero or not finite, or when
    /// the sum is not finite. Every cell volume is checked before the sum is returned.
    fn cell_measure(&self, axes: &[Vec<f64>], cells: usize) -> Option<f64> {
        // Every cell is open for this measure calculation. Its boundary has zero measure.
        // Interval endpoints identify the strict side without requiring a representable midpoint:
        // a cut removes a cell when, on every axis, the cell lies on its removed side. The knots of each axis
        // are sorted without duplicates, so those intervals form one index range per axis, and the cells that
        // a cut removes form the product of these ranges. The cells are marked once per cut, one bit each.
        let lengths: Vec<usize> = axes.iter().map(|axis| axis.len() - 1).collect();
        let mut removed = vec![0_u64; cells.div_ceil(64)];
        for cut in &self.cuts {
            let ranges: Vec<(usize, usize)> = axes
                .iter()
                .enumerate()
                .map(|(j, axis)| {
                    let intervals = axis.len() - 1;
                    if cut.direction[j] {
                        // Interval `k` lies above the anchor when its lower knot `axis[k]` is at least the anchor.
                        (
                            axis.partition_point(|value| *value < cut.anchor[j]),
                            intervals,
                        )
                    } else {
                        // Interval `k` lies below the anchor when its upper knot `axis[k + 1]` is at most the anchor.
                        let at_most = axis.partition_point(|value| *value <= cut.anchor[j]);
                        (0, at_most.saturating_sub(1).min(intervals))
                    }
                })
                .collect();
            lifecycle::for_each_in_index_box(&lengths, &ranges, |cell| {
                removed[cell / 64] |= 1_u64 << (cell % 64);
                true
            });
        }
        let mut total = 0.0;
        let mut compensation = 0.0;
        for cell in 0..cells {
            let mut index = cell;
            let mut cell_volume = 1.0;
            for axis in axes {
                let interval = index % (axis.len() - 1);
                index /= axis.len() - 1;
                cell_volume *= axis[interval + 1] - axis[interval];
            }
            if !cell_volume.is_finite() || cell_volume == 0.0 {
                return None;
            }
            if (removed[cell / 64] >> (cell % 64)) & 1 == 0 {
                let adjusted = cell_volume - compensation;
                let next = total + adjusted;
                compensation = (next - total) - adjusted;
                total = next;
            }
        }
        total.is_finite().then_some(total)
    }
}

impl CandidateRegion for CornerRemovalRegion {
    fn membership_box(&self) -> Option<&DesignBox> {
        Some(&self.envelope)
    }
    fn is_dynamic(&self) -> bool {
        false
    }
    fn bounds(&self) -> &DesignBox {
        &self.bounds
    }
    fn sampling_box(&self) -> &DesignBox {
        &self
            .sampling_cache
            .get_or_init(|| {
                lifecycle::corner_sampling_box(
                    self.sampling_start.as_ref().unwrap_or(&self.envelope),
                    &self.cuts,
                    self.options.sampling_box_maximum_points,
                )
            })
            .0
    }
    fn measure_is_defined(&self) -> bool {
        self.initialized || self.definition.is_some()
    }
    fn measure_count_cache(&self) -> Option<&crate::base::MeasureCountCache> {
        Some(&self.measure_cache)
    }
    fn default_measure_samples(&self) -> usize {
        self.options.measure_samples.unwrap_or_else(|| {
            self.options.measure_estimation_factor.saturating_mul(
                self.definition
                    .as_ref()
                    .map_or(1, |value| value.samples().nrows().max(1)),
            )
        })
    }
    fn definition(&self) -> Option<&RegionDefinition> {
        self.definition.as_ref()
    }
    fn classify(&self, samples: ArrayView2<'_, f64>) -> RegionResult<RegionClassification> {
        self.classify_with_options(samples, true)
    }
    fn inside_labels(&self, samples: ArrayView2<'_, f64>) -> RegionResult<Array1<bool>> {
        self.inside_labels_with_options(samples, true)
    }
    /// Return the exact measure from the anchor-coordinate cells.
    ///
    /// `None` selects the Monte Carlo estimate: when the cells exceed `maximum_cells`, or when a width
    /// product or the total underflows or overflows. The exact value has the same expectation as that
    /// estimate and no sampling error. A later call on the same geometry, also on a clone, reuses the
    /// cell sum after it checks the cell count and the cap again.
    fn exact_measure(&self, policy: &GeometryWorkPolicy) -> RegionResult<Option<f64>> {
        if !self.measure_is_defined() {
            return Ok(None);
        }
        let volume = match checked_volume(&self.envelope) {
            Ok(value) => value,
            Err(RegionError::GeometryUnavailable { .. }) => return Ok(None),
            Err(error) => return Err(error),
        };
        if volume == 0.0 || self.cuts.is_empty() {
            return Ok(Some(volume));
        }
        // Every corner inequality is constant inside cells split at every anchor coordinate.
        let mut axes: Vec<Vec<f64>> = Vec::new();
        let mut cells = 1usize;
        for j in 0..self.bounds.dimension() {
            let mut axis = vec![self.envelope.lower()[j], self.envelope.upper()[j]];
            axis.extend(
                self.cuts
                    .iter()
                    .map(|cut| cut.anchor[j])
                    .filter(|&x| x > self.envelope.lower()[j] && x < self.envelope.upper()[j]),
            );
            axis.sort_by(f64::total_cmp);
            axis.dedup();
            let Some(count) = cells.checked_mul(axis.len() - 1) else {
                return Ok(None);
            };
            cells = count;
            if policy.maximum_cells.is_some_and(|cap| cells > cap) {
                return Ok(None);
            }
            axes.push(axis);
        }
        if let Some(cached) = self.exact_measure_cache.borrow().as_ref()
            && cached.describes(&self.envelope, &self.cuts)
        {
            return Ok(cached.value);
        }
        let value = self.cell_measure(&axes, cells);
        self.exact_measure_cache
            .replace(Some(Box::new(CornerMeasureCache {
                envelope: self.envelope.clone(),
                cuts: self.cuts.clone(),
                value,
            })));
        Ok(value)
    }
    fn expanded(&self, rate: f64, _policy: &GeometryWorkPolicy) -> RegionResult<Self> {
        validate_rate(rate)?;
        if rate == 0.0 || (!self.initialized && self.definition.is_none()) {
            return Ok(self.clone());
        }
        let mut grown = self.clone();
        grown.envelope = self.envelope.grow(&self.bounds, rate)?;
        grown.sampling_cache.take();
        // Growth can add points anywhere in the grown envelope, so the face search starts there.
        grown.sampling_start = None;
        grown.measure_cache.clear();
        if self.definition.is_none() && self.cuts.is_empty() {
            return Ok(grown);
        }
        // Diagonal and corner-direction growth need no evidence, so cuts of a region without evidence still move.
        let prior = self.definition.as_ref().map_or_else(
            || Array2::zeros((0, self.bounds.dimension())),
            |definition| definition.samples().clone(),
        );
        let active = self.definition.as_ref().map_or_else(
            || Array2::zeros((0, self.bounds.dimension())),
            |definition| definition.active_design(),
        );
        let widths = self.bounds.lengths();
        let scale = if self.options.normalize_growth_direction {
            widths.clone()
        } else {
            Array1::ones(widths.len())
        };
        let mut cuts = Vec::new();
        for cut in &self.cuts {
            let mut weights = Array1::zeros(widths.len());
            match self.options.growth_direction {
                CornerGrowthDirection::Diagonal => weights.fill(1.0),
                CornerGrowthDirection::CornerDirection => {
                    for j in 0..widths.len() {
                        weights[j] = if cut.direction[j] {
                            self.bounds.upper()[j] - cut.anchor[j]
                        } else {
                            cut.anchor[j] - self.bounds.lower()[j]
                        };
                    }
                }
                CornerGrowthDirection::Proportional | CornerGrowthDirection::Isotropic => {
                    for row in active.rows() {
                        let distance = Array1::from_shape_fn(widths.len(), |j| {
                            (row[j] / scale[j] - cut.anchor[j] / scale[j])
                                * if cut.direction[j] { -1.0 } else { 1.0 }
                        });
                        if self.options.growth_direction == CornerGrowthDirection::Proportional {
                            let axis = (0..widths.len())
                                .max_by(|&a, &b| {
                                    distance[a].total_cmp(&distance[b]).then(b.cmp(&a))
                                })
                                .unwrap();
                            weights[axis] += 1.0;
                        } else {
                            for j in 0..widths.len() {
                                if distance[j] < 0.0 {
                                    weights[j] = 1.0;
                                }
                            }
                        }
                    }
                }
            }
            for j in 0..weights.len() {
                if !cut.direction[j] {
                    weights[j] *= -1.0;
                }
            }
            let unit = unit_direction(weights.view())?;
            let anchor = Array1::from_shape_fn(widths.len(), |j| {
                (cut.anchor[j] + rate * widths[j] * unit[j])
                    .clamp(self.bounds.lower()[j], self.bounds.upper()[j])
            });
            if (0..widths.len()).all(|j| {
                if cut.direction[j] {
                    anchor[j] < self.bounds.upper()[j]
                } else {
                    anchor[j] > self.bounds.lower()[j]
                }
            }) {
                cuts.push(CornerCut::new(anchor, cut.direction.clone())?);
            }
        }
        if self.options.check_redundant_trimming_growth && cuts.len() > 1 {
            cuts = prune_corner_cuts(&cuts);
        }
        detach_corners(&mut cuts, active.view(), self.options.detach_tolerance)?;
        grown.cuts = cuts;
        let center = inside_center(self.definition.as_ref(), &self.bounds)?;
        let positive = moved_evidence(
            prior.view(),
            &self.bounds,
            &center,
            rate,
            self.options.normalize_growth_direction,
            1.0,
        )?;
        let negative = moved_evidence(
            prior.view(),
            &self.bounds,
            &center,
            rate,
            self.options.normalize_growth_direction,
            -1.0,
        )?;
        let contained = self.bounds.contains(prior.view())?;
        let outside = prior.select(
            ndarray::Axis(0),
            &contained
                .iter()
                .enumerate()
                .filter_map(|(i, inside)| (!inside).then_some(i))
                .collect::<Vec<_>>(),
        );
        let extremes = extreme_evidence(self.definition.as_ref(), self.bounds.dimension(), true);
        let contained_extremes = self.bounds.contains(extremes.view())?;
        let extremes = extremes.select(
            ndarray::Axis(0),
            &contained_extremes
                .iter()
                .enumerate()
                .filter_map(|(i, inside)| inside.then_some(i))
                .collect::<Vec<_>>(),
        );
        let anchors: Vec<_> = grown.cuts.iter().map(|cut| cut.anchor.clone()).collect();
        let evidence = evidence_rows(
            &[
                outside.view(),
                extremes.view(),
                positive.view(),
                negative.view(),
            ],
            &anchors,
            self.bounds.dimension(),
            self.options.check_duplicate_points_growth,
        )?;
        grown = grown.with_evidence(evidence.view())?;
        Ok(grown)
    }
}

/// Combine cut deficits and the envelope score. Empty cut groups leave the envelope unchanged.
fn combine_cut_scores(
    result: &mut RegionClassification,
    deficits: ArrayView2<'_, f64>,
    scoring: &RegionScoringOptions,
) -> RegionResult<()> {
    if deficits.ncols() == 0 {
        return Ok(());
    }
    let (inside, scores) = scoring.score(deficits)?;
    for i in 0..result.score.len() {
        result.is_inside[i] &= inside[i];
        result.score[i] = result.score[i].max(scores[i]);
    }
    Ok(())
}

/// Combine the cut deficits of row `index`, in cut order, with its envelope result.
///
/// This is `combine_cut_scores` without variant scoring for one row: the row is inside every cut when all
/// its deficits are at most zero, and its cut score is the largest deficit. The label and the fold repeat
/// the expressions of `RegionScoringOptions::score`, so labels and scores are bit-identical, also for a tie
/// of the two zeros, whose maximum `f64::max` does not specify. Without cuts the envelope result stays unchanged.
pub(crate) fn fold_cut_score(result: &mut RegionClassification, index: usize, deficits: &[f64]) {
    if deficits.is_empty() {
        return;
    }
    result.is_inside[index] &= deficits.iter().all(|value| *value <= 0.0);
    result.score[index] =
        result.score[index].max(deficits.iter().copied().fold(f64::NEG_INFINITY, f64::max));
}

/// Calculate a binomial combination count without overflowing intermediate products.
pub(crate) fn combination_count(n: usize, k: usize) -> RegionResult<usize> {
    if k > n {
        return Ok(0);
    }
    let k = k.min(n - k);
    let mut value = 1u128;
    for i in 1..=k {
        value = value.checked_mul((n - k + i) as u128).ok_or_else(|| {
            unavailable(
                GeometryStatus::WorkLimit,
                "geometry combination count overflowed",
            )
        })? / i as u128;
    }
    usize::try_from(value).map_err(|_| {
        unavailable(
            GeometryStatus::WorkLimit,
            "geometry combination count exceeds addressable memory",
        )
    })
}

/// Advance a sorted zero-based combination in lexicographic order. Return false after the last combination.
fn next_combination(indices: &mut [usize], n: usize) -> bool {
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

/// Return whether some domain point violates a finite cut. This pure geometric check calls no provider.
fn cut_restricts_domain(cut: &PlanarCut, bounds: &DesignBox) -> RegionResult<bool> {
    let direction = cut.direction();
    let mut maximum = 0.0;
    for j in 0..direction.len() {
        let face = if direction[j] > 0.0 {
            bounds.lower()[j]
        } else {
            bounds.upper()[j]
        };
        maximum += (cut.anchor[j] - face) * direction[j];
    }
    if !maximum.is_finite() {
        return Err(unavailable(
            GeometryStatus::ArithmeticUnavailable,
            "planar box projection is not finite",
        ));
    }
    Ok(maximum > 0.0)
}
