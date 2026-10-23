//! Half-space intersections and strict corner removals inside explicit membership envelopes.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::base::{
    check_work, checked_volume, classify_box, unavailable, validate_contained, validate_rate,
};
use crate::{
    CandidateRegion, ConvexHullRegion, GeometryStatus, GeometryWorkPolicy, RegionClassification,
    RegionDefinition, RegionError, RegionResult,
};
use designopt_core::{DesignBox, score_deficits};
use nalgebra::{DMatrix, DVector};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use serde::Serialize;

/// An inclusive retained half-space through a finite anchor.
/// A point is retained when `(point - anchor) · (inward_normal / normalization) >= 0`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PlanarCut {
    anchor: Array1<f64>,
    inward_normal: Array1<f64>,
    normalization: Array1<f64>,
}

impl PlanarCut {
    /// Construct equal-length finite vectors with a nonzero scaled inward direction.
    /// Zero scale entries become one. Signed scales are valid and affect the retained direction.
    pub fn new(
        anchor: Array1<f64>,
        inward_normal: Array1<f64>,
        mut normalization: Array1<f64>,
    ) -> RegionResult<Self> {
        if anchor.is_empty()
            || anchor.len() != inward_normal.len()
            || anchor.len() != normalization.len()
            || anchor
                .iter()
                .chain(inward_normal.iter())
                .chain(normalization.iter())
                .any(|x| !x.is_finite())
        {
            return Err(RegionError::InvalidInput(
                "planar cut vectors must be finite, nonempty, and equally sized".into(),
            ));
        }
        normalization.mapv_inplace(|x| if x == 0.0 { 1.0 } else { x });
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
    /// Return finite nonzero coordinate scales, including signed scales.
    pub fn normalization(&self) -> &Array1<f64> {
        &self.normalization
    }
    /// Return the scaled physical inward direction used by the membership inequality.
    pub fn direction(&self) -> Array1<f64> {
        &self.inward_normal / &self.normalization
    }

    /// Return one signed retained-side deficit for a finite point of matching dimension.
    /// Optional tolerance is a nonnegative offset in projection units. `None` uses local roundoff.
    /// Negative or zero deficits retain the point. The default allowance depends only on this point/cut pair.
    /// Form the scaled direction before multiplying displacement. This avoids recoverable intermediate underflow.
    /// A nonzero product lost to underflow makes the projection unavailable; it never becomes a false boundary.
    pub fn deficit(&self, point: ArrayView1<'_, f64>, tolerance: Option<f64>) -> RegionResult<f64> {
        if point.len() != self.anchor.len()
            || point.iter().any(|x| !x.is_finite())
            || tolerance.is_some_and(|v| !v.is_finite() || v < 0.0)
        {
            return Err(RegionError::InvalidInput(
                "planar query needs finite matching coordinates and nonnegative tolerance".into(),
            ));
        }
        let direction = self.direction();
        self.deficit_prevalidated(point, direction.view(), tolerance)
    }

    /// Return the same signed deficit from already validated finite coordinates and direction.
    /// The caller must supply matching vector lengths and a finite nonnegative tolerance or None.
    /// Reuse the cut's scaled direction without changing coordinate order or projection arithmetic.
    /// Keep per-term underflow checks and the final finite-result check for every point.
    fn deficit_prevalidated(
        &self,
        point: ArrayView1<'_, f64>,
        direction: ArrayView1<'_, f64>,
        tolerance: Option<f64>,
    ) -> RegionResult<f64> {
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
        let offset = tolerance.unwrap_or(32.0 * f64::EPSILON * magnitude);
        let deficit = projection - offset;
        if !deficit.is_finite() || !magnitude.is_finite() {
            return Err(unavailable(
                GeometryStatus::ArithmeticUnavailable,
                "planar projection is outside the floating-point range",
            ));
        }
        Ok(deficit)
    }
}

/// An open axis-aligned orthant removed from a candidate region.
/// Remove a point only when every directed inequality is strict.
/// `true` removes above the anchor; `false` removes below it. Equality remains retained.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CornerCut {
    anchor: Array1<f64>,
    direction: Array1<bool>,
}

impl CornerCut {
    /// Construct a strict corner removal from a finite nonempty anchor and aligned directions.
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
    /// Require a finite point of matching width. The score is not a Euclidean distance.
    pub fn deficit(&self, point: ArrayView1<'_, f64>) -> RegionResult<f64> {
        if point.len() != self.anchor.len() || point.iter().any(|x| !x.is_finite()) {
            return Err(RegionError::InvalidInput(
                "corner query needs finite matching coordinates".into(),
            ));
        }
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

/// A containing box intersected with inclusive half-spaces.
/// The envelope is an explicit membership restriction, separate from optional evidence.
#[derive(Debug, Clone, Serialize)]
pub struct PlanarRegion {
    bounds: DesignBox,
    envelope: DesignBox,
    cuts: Vec<PlanarCut>,
    definition: Option<RegionDefinition>,
    variant_score: bool,
}

impl PlanarRegion {
    /// Return a separate region initialized from a contained local box, retaining scoring configuration.
    /// Initialization clears old cuts and evidence. Fixed coordinates are valid in the initial box.
    pub fn initialize_from_box(&self, initial: &DesignBox) -> RegionResult<Self> {
        validate_contained(&self.bounds, initial)?;
        let mut initialized = self.clone();
        initialized.envelope = initial.clone();
        initialized.cuts.clear();
        initialized.definition = None;
        Ok(initialized)
    }
    /// Intersect the complete positive-width domain with matching-dimensional half-space cuts.
    pub fn new(bounds: DesignBox, cuts: Vec<PlanarCut>) -> RegionResult<Self> {
        let envelope = bounds.clone();
        Self::from_box(bounds, envelope, cuts)
    }
    /// Restrict the region to a contained envelope and matching-dimensional half-spaces.
    /// Fixed envelope coordinates are valid seeds and have zero ambient measure.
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
            variant_score: false,
        })
    }
    /// Return the stored half-space cuts in their defining order.
    pub fn cuts(&self) -> &[PlanarCut] {
        &self.cuts
    }
    /// Select geometric-mean feasible scores and violation-norm infeasible scores when true.
    /// This changes ranking only. Every half-space remains required for membership.
    pub fn with_variant_score(mut self, enabled: bool) -> Self {
        self.variant_score = enabled;
        self
    }
    /// Attach finite evidence using this region's geometric labels, ignoring external model labels.
    pub fn with_evidence(mut self, samples: ArrayView2<'_, f64>) -> RegionResult<Self> {
        let labels = self.classify(samples)?.is_inside;
        self.definition = Some(RegionDefinition::new(samples.to_owned(), labels)?);
        Ok(self)
    }
    /// Add a matching-dimensional half-space and recompute any retained geometric evidence labels.
    pub fn with_cut(mut self, cut: PlanarCut) -> RegionResult<Self> {
        if cut.anchor.len() != self.bounds.dimension() {
            return Err(RegionError::InvalidInput("cut dimension differs".into()));
        }
        self.cuts.push(cut);
        if let Some(definition) = self.definition.take() {
            self = self.with_evidence(definition.samples().view())?;
        }
        Ok(self)
    }

    /// Enumerate vertices of the bounded half-space intersection in any dimension.
    /// Solve each combination of `dimension` boundary planes, then retain points satisfying every inequality.
    /// Check the complete combination count before enumeration. Never replace the polytope by its envelope.
    /// Return an empty matrix for an exactly empty or zero-vertex intersection.
    /// Near-singular systems that could define vertices make the geometry unavailable.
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
        check_work(count, policy.maximum_cells, "planar boundary intersections")?;
        let tolerance = 256.0 * f64::EPSILON * (dimension as f64).powf(1.5);
        let mut indices: Vec<usize> = (0..dimension).collect();
        let mut vertices: Vec<Array1<f64>> = Vec::new();
        loop {
            let matrix = DMatrix::from_fn(dimension, dimension, |i, j| normals[indices[i]][j]);
            // Exact duplicate or opposite unit normals prove a dependent plane set.
            // Other near-singular sets lack a reliable vertex and must not disappear silently.
            let exactly_dependent = (0..dimension).any(|i| {
                (0..i).any(|j| {
                    normals[indices[i]] == normals[indices[j]]
                        || normals[indices[i]] == -&normals[indices[j]]
                })
            });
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
            } else if !exactly_dependent {
                return Err(unavailable(
                    GeometryStatus::ArithmeticUnavailable,
                    "a planar boundary intersection is poorly conditioned",
                ));
            }
            if !next_combination(&mut indices, normals.len()) {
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

    /// Build a real convex hull from enumerated half-space vertices under the same work policy.
    /// Empty and lower-dimensional intersections return unavailable full-dimensional geometry.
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

impl CandidateRegion for PlanarRegion {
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
        &self.envelope
    }
    fn definition(&self) -> Option<&RegionDefinition> {
        self.definition.as_ref()
    }
    fn classify(&self, samples: ArrayView2<'_, f64>) -> RegionResult<RegionClassification> {
        let mut result = classify_box(&self.envelope, &self.bounds, samples)?;
        let mut deficits = Array2::zeros((samples.nrows(), self.cuts.len()));
        // The box checks every query coordinate first. Cut construction checks matching dimensions.
        // Cache each unchanged direction once, then retain the original point/cut projection order.
        let directions: Vec<Array1<f64>> = if samples.nrows() == 0 {
            Vec::new()
        } else {
            self.cuts.iter().map(PlanarCut::direction).collect()
        };
        for (i, row) in samples.rows().into_iter().enumerate() {
            for (j, (cut, direction)) in self.cuts.iter().zip(&directions).enumerate() {
                deficits[[i, j]] = cut.deficit_prevalidated(row, direction.view(), None)?;
            }
        }
        combine_cut_scores(&mut result, deficits.view(), self.variant_score)?;
        Ok(result)
    }
    fn exact_measure(&self, _policy: &GeometryWorkPolicy) -> RegionResult<Option<f64>> {
        if self.cuts.is_empty() {
            Ok(Some(checked_volume(&self.envelope)?))
        } else {
            Ok(None)
        }
    }
    fn expanded(&self, rate: f64, _policy: &GeometryWorkPolicy) -> RegionResult<Self> {
        validate_rate(rate)?;
        if rate == 0.0 {
            return Ok(self.clone());
        }
        let widths = self.bounds.lengths();
        let mut cuts = Vec::new();
        for cut in &self.cuts {
            // Domain-scaled motion opposite the physical inward normal can only relax the half-space.
            let direction = cut.direction();
            let norm = direction.iter().fold(0.0_f64, |norm, &v| norm.hypot(v));
            let mut anchor = cut.anchor.clone();
            for j in 0..anchor.len() {
                // An anchor is a plane parameter, not a retained design. Coordinate clipping could
                // tighten a mixed-direction plane whose anchor lies outside the domain.
                anchor[j] -= rate * widths[j] * direction[j] / norm;
                if !anchor[j].is_finite() {
                    return Err(unavailable(
                        GeometryStatus::ArithmeticUnavailable,
                        "grown planar anchor is unrepresentable",
                    ));
                }
            }
            cuts.push(PlanarCut::new(
                anchor,
                cut.inward_normal.clone(),
                cut.normalization.clone(),
            )?);
        }
        let mut grown = Self::from_box(
            self.bounds.clone(),
            self.envelope.grow(&self.bounds, rate)?,
            cuts,
        )?
        .with_variant_score(self.variant_score);
        if let Some(definition) = &self.definition {
            grown = grown.with_evidence(definition.samples().view())?;
        }
        Ok(grown)
    }
}

/// An explicit membership envelope with open orthants removed.
/// Orthant boundaries remain inside. The resulting region can be nonconvex or disconnected.
#[derive(Debug, Clone, Serialize)]
pub struct CornerRemovalRegion {
    bounds: DesignBox,
    envelope: DesignBox,
    cuts: Vec<CornerCut>,
    definition: Option<RegionDefinition>,
    variant_score: bool,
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
        Ok(initialized)
    }
    /// Remove matching-dimensional strict corners from the complete positive-width outer domain.
    pub fn new(bounds: DesignBox, cuts: Vec<CornerCut>) -> RegionResult<Self> {
        let envelope = bounds.clone();
        Self::from_box(bounds, envelope, cuts)
    }
    /// Restrict membership to a contained envelope and remove the supplied open orthants.
    /// Fixed envelope coordinates are valid zero-measure seeds.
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
            cuts: prune_corner_cuts(&cuts),
            definition: None,
            variant_score: false,
        })
    }
    /// Return the undominated strict corner removals in stable order.
    pub fn cuts(&self) -> &[CornerCut] {
        &self.cuts
    }
    /// Select geometric-mean/norm aggregate scores when true. This changes ranking, not membership.
    pub fn with_variant_score(mut self, enabled: bool) -> Self {
        self.variant_score = enabled;
        self
    }
    /// Attach finite evidence labeled by this region's own bounded geometric membership.
    pub fn with_evidence(mut self, samples: ArrayView2<'_, f64>) -> RegionResult<Self> {
        let labels = self.classify(samples)?.is_inside;
        self.definition = Some(RegionDefinition::new(samples.to_owned(), labels)?);
        Ok(self)
    }
    /// Add a matching-dimensional strict orthant, prune dominated cuts, and refresh geometric evidence labels.
    pub fn with_cut(mut self, cut: CornerCut) -> RegionResult<Self> {
        if cut.anchor.len() != self.bounds.dimension() {
            return Err(RegionError::InvalidInput("cut dimension differs".into()));
        }
        self.cuts.push(cut);
        self.cuts = prune_corner_cuts(&self.cuts);
        if let Some(definition) = self.definition.take() {
            self = self.with_evidence(definition.samples().view())?;
        }
        Ok(self)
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
        &self.envelope
    }
    fn definition(&self) -> Option<&RegionDefinition> {
        self.definition.as_ref()
    }
    fn classify(&self, samples: ArrayView2<'_, f64>) -> RegionResult<RegionClassification> {
        let mut result = classify_box(&self.envelope, &self.bounds, samples)?;
        let mut deficits = Array2::zeros((samples.nrows(), self.cuts.len()));
        for (i, row) in samples.rows().into_iter().enumerate() {
            for (j, cut) in self.cuts.iter().enumerate() {
                deficits[[i, j]] = cut.deficit(row)?;
            }
        }
        combine_cut_scores(&mut result, deficits.view(), self.variant_score)?;
        Ok(result)
    }
    fn exact_measure(&self, policy: &GeometryWorkPolicy) -> RegionResult<Option<f64>> {
        let volume = checked_volume(&self.envelope)?;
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
            cells = cells.checked_mul(axis.len() - 1).ok_or_else(|| {
                unavailable(GeometryStatus::WorkLimit, "corner cell count overflowed")
            })?;
            check_work(cells, policy.maximum_cells, "corner measure cells")?;
            axes.push(axis);
        }
        let mut total = 0.0;
        let mut compensation = 0.0;
        let mut cell_lower = Array1::zeros(self.bounds.dimension());
        let mut cell_upper = Array1::zeros(self.bounds.dimension());
        for cell in 0..cells {
            let mut index = cell;
            let mut cell_volume = 1.0;
            for j in 0..axes.len() {
                let interval = index % (axes[j].len() - 1);
                index /= axes[j].len() - 1;
                let low = axes[j][interval];
                let high = axes[j][interval + 1];
                cell_lower[j] = low;
                cell_upper[j] = high;
                cell_volume *= high - low;
            }
            if !cell_volume.is_finite() || cell_volume == 0.0 {
                return Err(unavailable(
                    GeometryStatus::ArithmeticUnavailable,
                    "corner cell measure is unrepresentable",
                ));
            }
            // Every cell is open for this measure calculation. Its boundary has zero measure.
            // Interval endpoints identify the strict side without requiring a representable midpoint.
            let removed = self.cuts.iter().any(|cut| {
                (0..axes.len()).all(|j| {
                    if cut.direction[j] {
                        cell_lower[j] >= cut.anchor[j]
                    } else {
                        cell_upper[j] <= cut.anchor[j]
                    }
                })
            });
            if !removed {
                let adjusted = cell_volume - compensation;
                let next = total + adjusted;
                compensation = (next - total) - adjusted;
                total = next;
            }
        }
        if !total.is_finite() {
            return Err(unavailable(
                GeometryStatus::ArithmeticUnavailable,
                "corner measure overflowed",
            ));
        }
        Ok(Some(total))
    }
    fn expanded(&self, rate: f64, _policy: &GeometryWorkPolicy) -> RegionResult<Self> {
        validate_rate(rate)?;
        if rate == 0.0 {
            return Ok(self.clone());
        }
        let widths = self.bounds.lengths();
        let mut cuts = Vec::new();
        for cut in &self.cuts {
            // Move each removed orthant away from the retained set. The removed set can only shrink.
            let anchor = Array1::from_shape_fn(cut.anchor.len(), |j| {
                let sign = if cut.direction[j] { 1.0 } else { -1.0 };
                (cut.anchor[j] + sign * rate * widths[j])
                    .clamp(self.bounds.lower()[j], self.bounds.upper()[j])
            });
            cuts.push(CornerCut::new(anchor, cut.direction.clone())?);
        }
        let mut grown = Self::from_box(
            self.bounds.clone(),
            self.envelope.grow(&self.bounds, rate)?,
            cuts,
        )?
        .with_variant_score(self.variant_score);
        if let Some(definition) = &self.definition {
            grown = grown.with_evidence(definition.samples().view())?;
        }
        Ok(grown)
    }
}

/// Combine cut deficits and the envelope score. Empty cut groups leave the envelope unchanged.
fn combine_cut_scores(
    result: &mut RegionClassification,
    deficits: ArrayView2<'_, f64>,
    variant: bool,
) -> RegionResult<()> {
    if deficits.ncols() == 0 {
        return Ok(());
    }
    if variant {
        let (inside, scores) = score_deficits(deficits, None)?;
        for i in 0..result.score.len() {
            result.is_inside[i] &= inside[i];
            result.score[i] = result.score[i].max(scores[i]);
        }
    } else {
        for (i, row) in deficits.rows().into_iter().enumerate() {
            let maximum = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            result.is_inside[i] &= maximum <= 0.0;
            result.score[i] = result.score[i].max(maximum);
        }
    }
    Ok(())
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
