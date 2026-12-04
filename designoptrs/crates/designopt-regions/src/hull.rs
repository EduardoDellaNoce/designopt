//! Full-dimensional convex hulls from an incremental visible-facet algorithm.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::base::{
    box_labels, check_work, classify_box, definition_boxes, evidence_box, interpolated_box,
    sorted_unique_last_rows, unavailable, validate_domain, validate_points, validate_rate,
};
use crate::{
    CandidateRegion, GeometryStatus, GeometryWorkPolicy, RegionClassification, RegionDefinition,
    RegionError, RegionResult,
};
use designopt_core::DesignBox;
use nalgebra::DMatrix;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use serde::Serialize;
#[path = "hull_classification.rs"]
mod classification;
pub use classification::HullRegionOptions;
pub(crate) use classification::PreparedHullTrials;
use std::collections::{BTreeMap, BTreeSet};

/// One simplicial hull facet. Its inequality is `normal · unit_point <= offset`.
/// Unit coordinates use the outer domain. A facet has exactly `dimension` vertex indices.
#[derive(Debug, Clone, Serialize)]
pub struct HullFacet {
    /// Indices into the hull's stored vertex matrix.
    pub vertices: Vec<usize>,
    /// Unit-length outward normal in unit-domain coordinates.
    pub normal: Array1<f64>,
    /// Finite supporting-plane offset in unit-domain coordinates.
    pub offset: f64,
}

/// A real convex hull with simplicial boundary facets in any positive dimension.
///
/// The hull is fitted to the rows labeled inside. Rank-deficient evidence (rows that cannot span a
/// full-dimensional hull) is unavailable; it never becomes a bounding-box substitute.
///
/// # Algorithm
///
/// The incremental visible-facet construction:
///
/// 1. Test the affine rank in the fit coordinates (`normalize_variables`), and select an
///    affine-independent simplex with pivoted orthogonal residuals.
/// 2. Orient its boundary facets away from a fixed interior point.
/// 3. Insert each remaining point. Remove the facets visible from it, and connect it to the horizon ridges.
/// 4. Check closed boundary topology and the containment of all selected evidence.
/// 5. Drop points that are not extreme, such as a point in the middle of a straight edge.
/// 6. Sum the simplex cones from the interior point to calculate the volume.
///
/// A facet is a flat boundary simplex. A ridge is a boundary shared by two facets. A point sees a facet
/// when it lies outside the facet's supporting half-space. The horizon separates visible from retained facets.
/// The rank test counts singular values above `max(rows, columns) * eps * largest singular value`, so
/// coordinates with strongly different units can reject evidence that normalized coordinates accept.
/// The facets are built in the coordinates of the evidence box. A hull is invariant under this scaling, so the
/// construction tolerance (`128 * eps * d^1.5`) is relative to the evidence, and small evidence in a large
/// domain stays available. High dimension can require many facets; [`GeometryWorkPolicy::maximum_facets`] caps them.
///
/// # Membership
///
/// A fitted hull classifies with one supporting plane per facet, summed in a fixed coordinate order so
/// that a row gets the same rounded projection in every call. Each plane is offset outward until it
/// keeps the fitted inside evidence. With no explicit tolerance, the allowance is inferred from
/// floating-point rounding: the reference point of a facet is its first vertex, and the scale is the
/// coordinate range of the hull points. [`facet_deficits`](Self::facet_deficits) returns these adjusted
/// per-facet values. Deficit signs define membership; [`RegionScoringOptions`](crate::RegionScoringOptions)
/// weights and rules change ranking only.
///
/// A degenerate facet (a zero-volume cone in evidence-box coordinates) makes the fit unavailable. A
/// physical volume that underflows or overflows makes only the measure unavailable
/// (`ArithmeticUnavailable`): the facets use evidence-box and unit coordinates, so membership stays available.
///
/// # Seeds and updates
///
/// [`from_box`](Self::from_box) stores a pending box without enumerating its corners. It supports
/// fixed-coordinate seeds and box-only growth. The first real refit adds the positive-width seed corners.
///
/// A trial update is rank-deficient when the inside rows of one of its fits cannot span a
/// full-dimensional hull: at most `dimension` rows, or rows that fail the rank test.
/// `Region::trimming_trial_is_rank_deficient` tests the kept rows of the preliminary fit first, then
/// the merged rows. The trial shortcuts of [`HullRegionOptions::fast_trial_membership`] never give a
/// membership to a rank-deficient trial; the option documents their assumptions.
///
/// # Examples
///
/// ```
/// use designopt_core::DesignBox;
/// use designopt_regions::{
///     CandidateRegion, ConvexHullRegion, GeometryWorkPolicy, MeasureOptions, RegionResult, estimate_measure,
/// };
/// use ndarray::array;
///
/// # fn main() -> RegionResult<()> {
/// let domain = DesignBox::new(array![0.0, 0.0], array![2.0, 2.0])?;
/// // The rows labeled inside span a triangle. The last row is outside.
/// let samples = array![[0.0, 0.0], [2.0, 0.0], [0.0, 2.0], [1.5, 1.5]];
/// let inside = array![true, true, true, false];
/// let policy = GeometryWorkPolicy::default();
/// let hull = ConvexHullRegion::fit(domain, samples.view(), inside.view(), &policy)?;
/// let labels = hull.classify(array![[0.5, 0.5], [1.5, 1.5]].view())?.is_inside;
/// assert_eq!(labels, array![true, false]);
/// let area = estimate_measure(&hull, &MeasureOptions::default(), &policy)?;
/// // The hull volume is exact, so the estimate needs no sampling.
/// assert!((area.value.unwrap() - 2.0).abs() < 1e-12);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Serialize)]
pub struct ConvexHullRegion {
    bounds: DesignBox,
    envelope: DesignBox,
    vertices: Array2<f64>,
    unit_vertices: Array2<f64>,
    facets: Vec<HullFacet>,
    /// Physical volume of a fitted hull. None before a fit, and when the volume lies outside the floating-point range.
    measure: Option<f64>,
    definition: Option<RegionDefinition>,
    fitted: bool,
    initialized: bool,
    options: HullRegionOptions,
    classification_references: Array2<f64>,
    classification_normals: Array2<f64>,
    classification_offsets: Array1<f64>,
    /// Proposal box of a fitted hull widened by a positive `sampling_box_slack`, computed whenever the fit,
    /// the evidence, or the options change. None for zero slack or before a fit: the envelope is then the proposal box.
    #[serde(skip)]
    proposal: Option<DesignBox>,
}

impl ConvexHullRegion {
    /// Fit the full-dimensional hull of the finite rows labeled inside, with default options.
    ///
    /// `samples` has one row per sample and one column per domain coordinate, and `inside` one label
    /// per row. The fit needs at least `dimension + 1` affine-independent inside rows within the domain.
    /// The rank test uses physical coordinates; [`fit_with_options`](Self::fit_with_options) can select
    /// domain-normalized coordinates. The region keeps all rows as evidence.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for an invalid domain, rows, or labels. `Degenerate` for fewer inside rows or a
    /// failed numerical affine-rank test. A failed numerical rank test does not prove zero measure.
    /// `WorkLimit` when the live facets exceed [`GeometryWorkPolicy::maximum_facets`], checked before
    /// each insertion. `HullConsistency` or
    /// `ArithmeticUnavailable` for near-degenerate facets and inconsistent boundaries. A physical volume
    /// that underflows or overflows is not an error here; only the measure is then unavailable.
    pub fn fit(
        bounds: DesignBox,
        samples: ArrayView2<'_, f64>,
        inside: ArrayView1<'_, bool>,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<Self> {
        Self::fit_native(
            bounds,
            samples,
            inside,
            policy,
            HullRegionOptions::default(),
        )
    }

    /// Fit native geometry with validated classifier units, placing supporting planes only once.
    pub(super) fn fit_native(
        bounds: DesignBox,
        samples: ArrayView2<'_, f64>,
        inside: ArrayView1<'_, bool>,
        policy: &GeometryWorkPolicy,
        options: HullRegionOptions,
    ) -> RegionResult<Self> {
        options.validate()?;
        validate_domain(&bounds)?;
        let envelope = evidence_box(&bounds, samples, inside)?;
        let selected: Vec<usize> = inside
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| v.then_some(i))
            .collect();
        let points = samples.select(Axis(0), &selected);
        let dimension = bounds.dimension();
        if points.nrows() <= dimension {
            return Err(unavailable(
                GeometryStatus::Degenerate,
                "a hull needs at least dimension + 1 inside rows",
            ));
        }
        let widths = bounds.lengths();
        let unit = Array2::from_shape_fn(points.dim(), |(i, j)| {
            (points[[i, j]] - bounds.lower()[j]) / widths[j]
        });
        validate_points(unit.view(), dimension)?;
        let fit_points = if options.normalize_variables {
            unit.view()
        } else {
            points.view()
        };
        if !has_full_affine_rank(fit_points)? {
            return Err(unavailable(
                GeometryStatus::Degenerate,
                "inside hull evidence lacks full affine rank in the fit coordinates",
            ));
        }
        // A positive rank proves positive evidence spans. Construction tolerances are relative to these spans.
        let spans = envelope.lengths();
        let NativeHull {
            mut facets,
            scaled_measure,
        } = native_hull(points.view(), envelope.lower().view(), spans.view(), policy)?;
        // The facets and the membership use evidence-box and unit coordinates, so they do not depend on this product.
        // A volume outside the floating-point range therefore makes only the measure unavailable.
        // A zero cone above is different: it is a degenerate facet, and it makes the fit unavailable.
        let measure = Some(physical_measure(scaled_measure, spans.view()))
            .filter(|volume| volume.is_finite() && *volume > 0.0);
        for face in &mut facets {
            // A plane normal transforms with the inverse of the coordinate scale.
            let normal =
                Array1::from_shape_fn(dimension, |j| face.normal[j] * widths[j] / spans[j]);
            let largest = normal
                .iter()
                .fold(0.0_f64, |value, entry| value.max(entry.abs()));
            let normal = normal.mapv(|entry| entry / largest);
            let norm = normal
                .iter()
                .fold(0.0_f64, |value, entry| value.hypot(*entry));
            face.normal = normal.mapv(|entry| entry / norm);
            face.offset = face.normal.dot(&unit.row(face.vertices[0]));
            if !face.offset.is_finite() || face.normal.iter().any(|entry| !entry.is_finite()) {
                return Err(unavailable(
                    GeometryStatus::ArithmeticUnavailable,
                    "unit-domain hull normal is unavailable",
                ));
            }
        }
        let indices = facet_vertices(&facets);
        let mut remap = vec![usize::MAX; unit.nrows()];
        for (new, &old) in indices.iter().enumerate() {
            remap[old] = new;
        }
        for face in &mut facets {
            for i in &mut face.vertices {
                *i = remap[*i];
            }
        }
        let mut shape = Array1::from_elem(samples.nrows(), false);
        for &i in &indices {
            shape[selected[i]] = true;
        }
        let definition =
            RegionDefinition::new(samples.to_owned(), inside.to_owned())?.with_shape_mask(shape)?;
        let mut region = Self {
            bounds,
            envelope,
            vertices: points.select(Axis(0), &indices),
            unit_vertices: unit.select(Axis(0), &indices),
            facets,
            measure,
            definition: Some(definition),
            fitted: true,
            initialized: true,
            options,
            classification_references: Array2::zeros((0, dimension)),
            classification_normals: Array2::zeros((0, dimension)),
            classification_offsets: Array1::zeros(0),
            proposal: None,
        };
        region.rebuild_classification()?;
        region.with_proposal_box()
    }

    /// Return the evidence box of a fitted hull, or the pending box (the domain when uninitialized) before a fit.
    ///
    /// This is the box of `sampling_box` without `sampling_box_slack`. Geometry comparisons use it,
    /// so the slack, which changes proposals only, cannot change a comparison.
    pub(crate) fn envelope(&self) -> &DesignBox {
        &self.envelope
    }

    /// Return this hull with its stored proposal box recomputed for the current fit, evidence, and slack.
    pub(super) fn with_proposal_box(mut self) -> RegionResult<Self> {
        self.proposal = self.slack_proposal_box()?;
        Ok(self)
    }

    /// Compute the proposal box of a fitted hull with a positive `sampling_box_slack`, or None.
    ///
    /// None for zero slack and before a fit: the envelope is then the proposal box. With definition evidence,
    /// the clipped strict inside-row box is interpolated toward the clipped relaxed evidence box. Without definition
    /// evidence, the box of the hull vertices is interpolated toward the domain. Errors come only from evidence that
    /// the relaxed-box rule rejects, which validated evidence cannot hold.
    fn slack_proposal_box(&self) -> RegionResult<Option<DesignBox>> {
        let slack = self.options.sampling_box_slack;
        if slack == 0.0 || !self.fitted {
            return Ok(None);
        }
        let (strict, relaxed) = match &self.definition {
            Some(definition) => definition_boxes(definition, &self.bounds)?,
            None => {
                let lower = self
                    .vertices
                    .fold_axis(Axis(0), f64::INFINITY, |low, &value| low.min(value));
                let upper = self
                    .vertices
                    .fold_axis(Axis(0), f64::NEG_INFINITY, |high, &value| high.max(value));
                (DesignBox::new(lower, upper)?, self.bounds.clone())
            }
        };
        Ok(Some(interpolated_box(
            &strict,
            &relaxed,
            slack,
            &self.bounds,
        )?))
    }

    /// Store a pending box seed without enumerating corners or fitting facets.
    ///
    /// The first real refit adds the positive-width seed corners; more than 100000 corners make that
    /// refit return `WorkLimit`.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for an invalid domain or policy, or a `candidate` that is not inside `bounds`.
    pub fn from_box(
        bounds: DesignBox,
        candidate: DesignBox,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<Self> {
        crate::base::validate_contained(&bounds, &candidate)?;
        policy.validate()?;
        let mut region = Self::new(bounds)?;
        region.envelope = candidate;
        region.initialized = true;
        Ok(region)
    }

    /// Return finite physical boundary vertices, one vertex per row.
    pub fn vertices(&self) -> &Array2<f64> {
        &self.vertices
    }

    /// Return simplicial facets with outward unit-domain equations.
    pub fn facets(&self) -> &[HullFacet] {
        &self.facets
    }

    /// Return the configured absolute facet tolerance. None selects local floating-point allowances.
    pub fn classification_tolerance(&self) -> Option<f64> {
        self.options.classification_tolerance
    }
    /// Return whether simplicial hull geometry has been fitted. Pending boxes expose empty vertex and facet arrays.
    pub fn is_fitted(&self) -> bool {
        self.fitted
    }
    /// Attach finite geometrically labeled evidence while preserving every actual hull vertex as shape evidence.
    /// The hull geometry remains unchanged. Appended vertices ensure the evidence still describes its boundary.
    pub fn with_evidence(mut self, samples: ArrayView2<'_, f64>) -> RegionResult<Self> {
        validate_points(samples, self.bounds.dimension())?;
        if !self.fitted && !self.initialized {
            let labels = self.classify(samples)?.is_inside;
            return Self::fit_with_options(
                self.bounds.clone(),
                samples,
                labels.view(),
                &GeometryWorkPolicy::default(),
                self.options.clone(),
            );
        }
        let mut evidence =
            Array2::zeros((samples.nrows() + self.vertices.nrows(), samples.ncols()));
        for (i, row) in samples.rows().into_iter().enumerate() {
            evidence.row_mut(i).assign(&row);
        }
        for (i, row) in self.vertices.rows().into_iter().enumerate() {
            evidence.row_mut(samples.nrows() + i).assign(&row);
        }
        let labels = self.classify(evidence.view())?.is_inside;
        let shape = Array1::from_shape_fn(evidence.nrows(), |i| i >= samples.nrows());
        self.definition = Some(RegionDefinition::new(evidence, labels)?.with_shape_mask(shape)?);
        self.with_proposal_box()
    }
}

impl CandidateRegion for ConvexHullRegion {
    fn membership_box(&self) -> Option<&DesignBox> {
        Some(if self.fitted {
            &self.bounds
        } else {
            &self.envelope
        })
    }
    fn is_dynamic(&self) -> bool {
        false
    }
    fn bounds(&self) -> &DesignBox {
        &self.bounds
    }
    /// Return the proposal box: the evidence box of a fitted hull, widened by a positive `sampling_box_slack`,
    /// or the pending box before a fit.
    fn sampling_box(&self) -> &DesignBox {
        self.proposal.as_ref().unwrap_or(&self.envelope)
    }
    /// Return the evidence box or the pending box. The display envelope ignores `sampling_box_slack`.
    fn plot_envelope(&self) -> &DesignBox {
        &self.envelope
    }
    fn definition(&self) -> Option<&RegionDefinition> {
        self.definition.as_ref()
    }
    /// Classify rows against the facet planes and the domain. Without variant scoring the labels and the
    /// largest deficit are folded per row, so no rows-by-facets matrix is formed (see `classify_folded`).
    fn classify(&self, samples: ArrayView2<'_, f64>) -> RegionResult<RegionClassification> {
        if !self.fitted {
            return classify_box(&self.envelope, samples);
        }
        if !self.options.scoring.enabled {
            return self.classify_folded(samples);
        }
        let deficits = self.facet_deficits(samples, None)?;
        let (inside, score) = self.options.scoring.score(deficits.view())?;
        let mut result = classify_box(&self.bounds, samples)?;
        for i in 0..samples.nrows() {
            result.is_inside[i] &= inside[i];
            result.score[i] = result.score[i].max(score[i]);
        }
        Ok(result)
    }
    /// Return the labels of `classify` without scores. A pending box compares coordinates only. A fitted hull
    /// tests the domain box first and then the facets up to the first rejecting one (see `labels_folded`).
    /// Variant scoring keeps the scored path, so its configuration errors stay those of `classify`.
    fn inside_labels(&self, samples: ArrayView2<'_, f64>) -> RegionResult<Array1<bool>> {
        if !self.fitted {
            return box_labels(&self.envelope, samples);
        }
        if self.options.scoring.enabled {
            return Ok(self.classify(samples)?.is_inside);
        }
        self.labels_folded(samples)
    }
    fn measure_is_defined(&self) -> bool {
        self.fitted || self.initialized || self.definition.is_some()
    }
    /// Return the fitted volume, the pending box measure, or None for an uninitialized hull.
    /// A fitted volume outside the floating-point range returns `ArithmeticUnavailable`, because an estimate
    /// in the same units cannot represent it either. Membership of that hull stays available.
    fn exact_measure(&self, _policy: &GeometryWorkPolicy) -> RegionResult<Option<f64>> {
        if self.fitted {
            self.measure.map(Some).ok_or_else(|| {
                unavailable(
                    GeometryStatus::ArithmeticUnavailable,
                    "physical hull volume is outside the floating-point range",
                )
            })
        } else if self.initialized {
            Ok(Some(self.envelope.measure()?))
        } else {
            Ok(None)
        }
    }
    fn expanded(&self, rate: f64, policy: &GeometryWorkPolicy) -> RegionResult<Self> {
        validate_rate(rate)?;
        if rate == 0.0 {
            return Ok(self.clone());
        }
        if !self.fitted {
            if !self.initialized {
                return Ok(self.clone());
            }
            let mut grown = self.clone();
            grown.envelope = self.envelope.grow(&self.bounds, rate)?;
            return Ok(grown);
        }
        let center = self
            .unit_vertices
            .mean_axis(Axis(0))
            .ok_or_else(|| RegionError::InvalidInput("hull vertices are empty".into()))?;
        let mut expanded = Array2::zeros((2 * self.vertices.nrows(), self.bounds.dimension()));
        let widths = self.bounds.lengths();
        for (i, row) in self.unit_vertices.rows().into_iter().enumerate() {
            let mut direction = if self.options.normalize_growth_direction {
                &row - &center
            } else {
                let physical_center = self
                    .bounds
                    .interpolate(center.clone().insert_axis(Axis(0)).view())?
                    .row(0)
                    .to_owned();
                &self.vertices.row(i) - &physical_center
            };
            let norm = direction.iter().fold(0.0_f64, |norm, &v| norm.hypot(v));
            if norm == 0.0 {
                return Err(unavailable(
                    GeometryStatus::HullConsistency,
                    "hull vertex equals its centroid",
                ));
            }
            direction /= norm;
            let mut step = rate;
            for j in 0..direction.len() {
                if direction[j] > 0.0 {
                    step = step.min((1.0 - row[j]) / direction[j]);
                }
                if direction[j] < 0.0 {
                    step = step.min(-row[j] / direction[j]);
                }
                expanded[[i, j]] = self.vertices[[i, j]];
            }
            for j in 0..direction.len() {
                expanded[[i + self.vertices.nrows(), j]] = self.bounds.lower()[j]
                    + (row[j] + step * direction[j]).clamp(0.0, 1.0) * widths[j];
            }
        }
        let unique = expanded.select(Axis(0), &sorted_unique_last_rows(expanded.view()));
        Self::fit_with_options(
            self.bounds.clone(),
            unique.view(),
            Array1::from_elem(unique.nrows(), true).view(),
            policy,
            self.options.clone(),
        )
    }
}

/// Return whether the rows labeled inside can span a full-dimensional hull, with the span checks of a hull fit.
///
/// `samples` holds finite rows of the domain dimension, and `inside` holds one label per row.
/// The result is false when at most `dimension` rows are labeled inside, or when those rows fail the rank test
/// (`has_full_affine_rank`) in the fit coordinates. `normalize_variables` selects those coordinates, as in a fit.
/// Rows with these labels then describe a point, a segment, or another set of zero measure. Such rows are
/// rank-deficient evidence: no hull fit accepts them, because a hull region must have a positive volume.
/// The function runs the two span checks of `fit_native` in the same order and on the same rows, without the fit.
/// Like the fit, it returns invalid input for unit coordinates that are not finite, and unavailable arithmetic
/// when a coordinate difference is not finite. It does not repeat the earlier evidence-box check of the fit,
/// so the caller must supply inside rows within the domain.
fn inside_rows_span(
    bounds: &DesignBox,
    samples: ArrayView2<'_, f64>,
    inside: ArrayView1<'_, bool>,
    normalize_variables: bool,
) -> RegionResult<bool> {
    let dimension = bounds.dimension();
    let selected: Vec<usize> = inside
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| v.then_some(i))
        .collect();
    if selected.len() <= dimension {
        return Ok(false);
    }
    let points = samples.select(Axis(0), &selected);
    let widths = bounds.lengths();
    let unit = Array2::from_shape_fn(points.dim(), |(i, j)| {
        (points[[i, j]] - bounds.lower()[j]) / widths[j]
    });
    validate_points(unit.view(), dimension)?;
    if normalize_variables {
        has_full_affine_rank(unit.view())
    } else {
        has_full_affine_rank(points.view())
    }
}

/// Return whether finite rows span every coordinate.
///
/// One coordinate needs distinct extrema. More coordinates use the differences from the first row.
/// A singular value counts when it exceeds `max(rows, columns) * eps * largest singular value`.
/// Another common cutoff uses the floating-point spacing at the largest singular value instead of `eps * largest`.
/// It differs by less than a factor of two, a rounding-level difference.
/// The tolerance follows the supplied coordinate scales, so strongly different units can hide an independent direction.
/// Return unavailable arithmetic when a difference or a singular value is not finite. Finite differences can
/// still give an infinite singular value, for example ten rows at `(8e307, 0)`, so both are checked.
fn has_full_affine_rank(points: ArrayView2<'_, f64>) -> RegionResult<bool> {
    let (rows, dimension) = points.dim();
    if dimension == 1 {
        let column = points.column(0);
        return Ok(column.iter().copied().fold(f64::INFINITY, f64::min)
            < column.iter().copied().fold(f64::NEG_INFINITY, f64::max));
    }
    let offsets = DMatrix::from_fn(rows, dimension, |i, j| points[[i, j]] - points[[0, j]]);
    if offsets.iter().any(|value| !value.is_finite()) {
        return Err(unavailable(
            GeometryStatus::ArithmeticUnavailable,
            "hull point offsets exceed the floating-point range",
        ));
    }
    let singular_values = offsets.svd(false, false).singular_values;
    if singular_values.iter().any(|value| !value.is_finite()) {
        return Err(unavailable(
            GeometryStatus::ArithmeticUnavailable,
            "hull point singular values exceed the floating-point range",
        ));
    }
    let largest = singular_values
        .iter()
        .copied()
        .fold(0.0_f64, |value, entry| value.max(entry));
    let tolerance = rows.max(dimension) as f64 * f64::EPSILON * largest;
    Ok(singular_values
        .iter()
        .filter(|value| **value > tolerance)
        .count()
        == dimension)
}

/// Facets and volume of the native hull construction, in the coordinates of the bounding box of its rows.
pub(crate) struct NativeHull {
    /// Simplicial boundary facets. Vertices index the input rows. Normals and offsets use box coordinates.
    pub(crate) facets: Vec<HullFacet>,
    /// Hull volume in box coordinates: the compensated sum of the cones from the interior point to each facet.
    pub(crate) scaled_measure: f64,
}

/// Build the native convex hull of finite full-rank rows in the coordinates of a box.
///
/// Inputs: `points` with one row per point; the box `lower` corner and its finite positive `spans`, one per column.
/// Use the bounding box of the rows, so construction tolerances are relative to the rows.
/// `ConvexHullRegion` fits and the point-matrix function `compute_convex_hull` share these steps:
/// 1. Map each row to box coordinates `(x - lower) / span` and require finite values.
/// 2. Build the facets by incremental visible-facet insertion (`build_facets`).
/// 3. Check the closed boundary and the containment of every row (`validate_hull`).
/// 4. Drop rows that are not extreme points, such as a point in the middle of a flat face. A failed rebuild or
///    check keeps the complete triangulation, which describes the same set.
/// 5. Sum the volume cones from the fixed interior point to each facet, with compensated summation.
///
/// Output: the facets, whose vertex indices refer to the input rows, and the volume in box coordinates.
/// Multiply by the spans (`physical_measure`) for the physical volume. No facet has zero volume: `make_facet`
/// rejects a facet whose unit edges lack rank `d - 1`, and a zero cone makes the construction unavailable.
/// Errors: `InvalidInput` for box coordinates that are not finite; `Degenerate`, `HullConsistency`, and
/// `ArithmeticUnavailable` for unreliable geometry; `WorkLimit` when the live facets exceed `policy.maximum_facets`.
pub(crate) fn native_hull(
    points: ArrayView2<'_, f64>,
    lower: ArrayView1<'_, f64>,
    spans: ArrayView1<'_, f64>,
    policy: &GeometryWorkPolicy,
) -> RegionResult<NativeHull> {
    let dimension = points.ncols();
    let scaled = Array2::from_shape_fn(points.dim(), |(i, j)| {
        (points[[i, j]] - lower[j]) / spans[j]
    });
    validate_points(scaled.view(), dimension)?;
    let tolerance = 128.0 * f64::EPSILON * (dimension as f64).powf(1.5);
    let (mut facets, mut interior) = build_facets(scaled.view(), tolerance, policy)?;
    validate_hull(scaled.view(), &facets, tolerance)?;
    // A point in the middle of a flat face is not a vertex, so it is dropped.
    // Growth moves every vertex, so such a point would otherwise bulge past its neighbors.
    let extreme = extreme_points(scaled.nrows(), &facets, dimension, tolerance);
    if extreme.len() < facet_vertices(&facets).len()
        && let Ok((simplified, center)) =
            build_facets(scaled.select(Axis(0), &extreme).view(), tolerance, policy)
    {
        let mut simplified = simplified;
        for face in &mut simplified {
            for vertex in &mut face.vertices {
                *vertex = extreme[*vertex];
            }
        }
        // A failed check keeps the complete triangulation, which describes the same set.
        if validate_hull(scaled.view(), &simplified, tolerance).is_ok() {
            facets = simplified;
            interior = center;
        }
    }
    // Each boundary simplex and the fixed interior point form a disjoint volume cone.
    let mut scaled_measure = 0.0;
    let mut compensation = 0.0;
    let factorial = (1..=dimension)
        .try_fold(1.0_f64, |product, i| {
            let next = product * i as f64;
            next.is_finite().then_some(next)
        })
        .ok_or_else(|| {
            unavailable(
                GeometryStatus::ArithmeticUnavailable,
                "hull dimension factorial overflowed",
            )
        })?;
    for face in &facets {
        let entry = |row: usize, col: usize| scaled[[face.vertices[col], row]] - interior[row];
        let cone = cone_determinant(dimension, entry).abs() / factorial;
        if !cone.is_finite() || cone == 0.0 {
            return Err(unavailable(
                GeometryStatus::ArithmeticUnavailable,
                "hull volume cone is unrepresentable",
            ));
        }
        let adjusted = cone - compensation;
        let next = scaled_measure + adjusted;
        compensation = (next - scaled_measure) - adjusted;
        scaled_measure = next;
    }
    Ok(NativeHull {
        facets,
        scaled_measure,
    })
}

/// Build simplicial facets of finite full-rank rows with incremental visible-facet insertion.
/// Return the facets, whose vertices index `points`, and the interior point of the initial simplex.
/// The policy limits live facets before each complete insertion. It does not approximate the hull.
fn build_facets(
    points: ArrayView2<'_, f64>,
    tolerance: f64,
    policy: &GeometryWorkPolicy,
) -> RegionResult<(Vec<HullFacet>, Array1<f64>)> {
    let dimension = points.ncols();
    let initial = initial_simplex(points, tolerance)?;
    let mut interior = Array1::zeros(dimension);
    for &i in &initial {
        interior += &(&points.row(i) / (dimension + 1) as f64);
    }
    let mut facets = Vec::new();
    check_work(dimension + 1, policy.maximum_facets, "initial hull facets")?;
    for omitted in 0..initial.len() {
        let face: Vec<usize> = initial
            .iter()
            .enumerate()
            .filter_map(|(j, &i)| (j != omitted).then_some(i))
            .collect();
        facets.push(make_facet(points, face, interior.view(), tolerance)?);
    }
    for point in 0..points.nrows() {
        if initial.contains(&point) {
            continue;
        }
        let visible: Vec<bool> = facets
            .iter()
            .map(|face| face.normal.dot(&points.row(point)) - face.offset > tolerance)
            .collect();
        if !visible.iter().any(|v| *v) {
            continue;
        }
        // Internal ridges occur twice among visible facets. Horizon ridges occur once.
        let mut ridges: BTreeMap<Vec<usize>, usize> = BTreeMap::new();
        for (face, &is_visible) in facets.iter().zip(&visible) {
            if !is_visible {
                continue;
            }
            for omitted in 0..dimension {
                let mut ridge: Vec<usize> = face
                    .vertices
                    .iter()
                    .enumerate()
                    .filter_map(|(j, &i)| (j != omitted).then_some(i))
                    .collect();
                ridge.sort_unstable();
                *ridges.entry(ridge).or_default() += 1;
            }
        }
        if ridges.values().any(|&count| count > 2) {
            return Err(unavailable(
                GeometryStatus::HullConsistency,
                "visible hull ridges do not form a manifold",
            ));
        }
        let horizon: Vec<Vec<usize>> = ridges
            .into_iter()
            .filter_map(|(ridge, count)| (count == 1).then_some(ridge))
            .collect();
        let retained = facets.len() - visible.iter().filter(|v| **v).count();
        check_work(
            retained.checked_add(horizon.len()).ok_or_else(|| {
                unavailable(GeometryStatus::WorkLimit, "hull facet count overflowed")
            })?,
            policy.maximum_facets,
            "hull insertion facets",
        )?;
        let mut updated: Vec<HullFacet> = facets
            .into_iter()
            .zip(visible)
            .filter_map(|(face, remove)| (!remove).then_some(face))
            .collect();
        for mut ridge in horizon {
            ridge.push(point);
            updated.push(make_facet(points, ridge, interior.view(), tolerance)?);
        }
        facets = updated;
    }
    Ok((facets, interior))
}

/// Return the sorted point indices that occur as facet vertices.
fn facet_vertices(facets: &[HullFacet]) -> Vec<usize> {
    facets
        .iter()
        .flat_map(|face| face.vertices.iter().copied())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

/// Return the sorted facet vertices whose incident facet normals span every coordinate.
/// The normals at a vertex in the middle of a flat face or a straight edge span fewer coordinates.
/// Such a point lies in the hull of the other vertices, so the hull does not need it.
fn extreme_points(
    point_count: usize,
    facets: &[HullFacet],
    dimension: usize,
    tolerance: f64,
) -> Vec<usize> {
    let mut incident: Vec<Vec<usize>> = vec![Vec::new(); point_count];
    for (index, face) in facets.iter().enumerate() {
        for &vertex in &face.vertices {
            incident[vertex].push(index);
        }
    }
    let mut extreme = Vec::new();
    for (vertex, faces) in incident.iter().enumerate() {
        let mut basis: Vec<Array1<f64>> = Vec::new();
        for &face in faces {
            if basis.len() == dimension {
                break;
            }
            let mut residual = facets[face].normal.clone();
            for _ in 0..2 {
                for vector in &basis {
                    let projection = residual.dot(vector);
                    residual -= &(vector * projection);
                }
            }
            let norm = residual.iter().fold(0.0_f64, |norm, &v| norm.hypot(v));
            if norm > tolerance {
                basis.push(residual / norm);
            }
        }
        if basis.len() == dimension {
            extreme.push(vertex);
        }
    }
    extreme
}

/// Return the determinant of the square matrix whose entry `(row, col)` is `entry(row, col)`.
///
/// Up to three coordinates the determinant uses the closed forms of `nalgebra`, with the same products and
/// the same order, so the value has the same bits without a matrix allocation: `m11 * m22 - m21 * m12` for two
/// coordinates, and the expansion along the first row for three. Larger matrices use an LU factorization.
fn cone_determinant(dimension: usize, entry: impl Fn(usize, usize) -> f64) -> f64 {
    match dimension {
        1 => entry(0, 0),
        2 => entry(0, 0) * entry(1, 1) - entry(1, 0) * entry(0, 1),
        3 => {
            let (m11, m12, m13) = (entry(0, 0), entry(0, 1), entry(0, 2));
            let (m21, m22, m23) = (entry(1, 0), entry(1, 1), entry(1, 2));
            let (m31, m32, m33) = (entry(2, 0), entry(2, 1), entry(2, 2));
            let minor_m12_m23 = m22 * m33 - m32 * m23;
            let minor_m11_m23 = m21 * m33 - m31 * m23;
            let minor_m11_m22 = m21 * m32 - m31 * m22;
            m11 * minor_m12_m23 - m12 * minor_m11_m23 + m13 * minor_m11_m22
        }
        _ => DMatrix::from_fn(dimension, dimension, entry).determinant(),
    }
}

/// Convert a measure in evidence-box coordinates to a physical measure by a direct product.
/// A logarithm sum replaces the product only when the product in this order overflows or underflows.
/// For a positive finite measure and finite positive spans, the result lies in `[0, +inf]`: a volume above
/// the floating-point range gives `+inf`, and a positive volume below it rounds to zero.
pub(crate) fn physical_measure(scaled_measure: f64, spans: ArrayView1<'_, f64>) -> f64 {
    let direct = spans
        .iter()
        .fold(scaled_measure, |product, span| product * span);
    if direct.is_finite() && direct > 0.0 {
        return direct;
    }
    (scaled_measure.ln() + spans.iter().map(|span| span.ln()).sum::<f64>()).exp()
}

/// Select a full-dimensional initial simplex with pivoted, twice-orthogonalized residuals.
/// Return `dimension + 1` indices, or unavailable geometry if affine rank is insufficient.
/// Each step takes the row farthest from the span of the chosen rows, measured by its residual
/// after Gram-Schmidt projection. Two reused buffers hold the residuals, so a scan of many rows allocates nothing.
fn initial_simplex(points: ArrayView2<'_, f64>, tolerance: f64) -> RegionResult<Vec<usize>> {
    let dimension = points.ncols();
    let mut chosen = vec![0usize];
    let origin = points.row(0);
    let mut basis: Vec<Array1<f64>> = Vec::new();
    let mut residual = Array1::zeros(dimension);
    let mut best_residual = Array1::zeros(dimension);
    for _ in 0..dimension {
        let mut best = None;
        let mut best_norm = 0.0;
        for (i, row) in points.rows().into_iter().enumerate() {
            if chosen.contains(&i) {
                continue;
            }
            for j in 0..dimension {
                residual[j] = row[j] - origin[j];
            }
            for _ in 0..2 {
                for vector in &basis {
                    let projection = residual.dot(vector);
                    for j in 0..dimension {
                        residual[j] -= vector[j] * projection;
                    }
                }
            }
            let norm = residual.iter().fold(0.0_f64, |norm, &v| norm.hypot(v));
            if norm > best_norm {
                best_norm = norm;
                best = Some(i);
                best_residual.assign(&residual);
            }
        }
        if best_norm <= tolerance {
            return Err(unavailable(
                GeometryStatus::Degenerate,
                "inside hull evidence lacks reliable full affine rank",
            ));
        }
        let index = best.ok_or_else(|| {
            unavailable(
                GeometryStatus::Degenerate,
                "initial hull simplex is unavailable",
            )
        })?;
        chosen.push(index);
        basis.push(&best_residual / best_norm);
    }
    Ok(chosen)
}

/// Return the unit normal of a facet from its unit edge rows in two or three coordinates, or None.
///
/// Inputs: the `dimension x dimension` edge matrix of `make_facet`, whose first `dimension - 1` rows are unit
/// edges and whose last row is zero, and the rank tolerance. Output: a unit null direction, a `Degenerate` error,
/// or None, which selects the singular-value decomposition of `make_facet`.
///
/// Two coordinates: the single edge `e` has the singular value `|e| = 1`, so the rank test always passes, and
/// the null direction is the perpendicular `(-e_1, e_0)`. Three coordinates: the edges `a` and `b` give the
/// null direction `a x b / |a x b|`. With `s = |a x b|`, the smallest nonzero singular value of the two unit
/// edges is `s / sqrt(1 + sqrt(1 - s^2))`, which is about `s / sqrt(2)` for nearly parallel edges.
/// This estimate and a computed singular value both carry rounding errors of a few `eps`. When the estimate is
/// within `64 * eps` of the tolerance, the decision is left to the decomposition, so the rank decision and its
/// `Degenerate` status are those of the decomposition. The normal itself can differ from the decomposition by
/// rounding, which can move labels of points on a facet plane. Larger dimensions return None.
fn closed_form_normal(
    matrix: &DMatrix<f64>,
    dimension: usize,
    tolerance: f64,
) -> RegionResult<Option<Array1<f64>>> {
    match dimension {
        2 => Ok(Some(Array1::from_vec(vec![
            -matrix[(0, 1)],
            matrix[(0, 0)],
        ]))),
        3 => {
            let (a, b) = (matrix.row(0), matrix.row(1));
            let cross = [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ];
            let length = cross.iter().fold(0.0_f64, |norm, value| norm.hypot(*value));
            if !length.is_finite() {
                return Ok(None);
            }
            let smallest = length / (1.0 + (1.0 - length * length).max(0.0).sqrt()).sqrt();
            let band = 64.0 * f64::EPSILON;
            if (smallest - tolerance).abs() <= band {
                return Ok(None);
            }
            if smallest < tolerance {
                return Err(unavailable(
                    GeometryStatus::Degenerate,
                    "a hull horizon facet lacks reliable affine rank",
                ));
            }
            Ok(Some(Array1::from_iter(
                cross.iter().map(|value| value / length),
            )))
        }
        _ => Ok(None),
    }
}

/// Build an outward supporting plane through `dimension` independent points.
/// Obtain its null direction in closed form in two and three coordinates (see `closed_form_normal`),
/// and otherwise from a singular-value decomposition. Orient it away from `interior`.
fn make_facet(
    points: ArrayView2<'_, f64>,
    mut vertices: Vec<usize>,
    interior: ArrayView1<'_, f64>,
    tolerance: f64,
) -> RegionResult<HullFacet> {
    vertices.sort_unstable();
    let dimension = points.ncols();
    let origin = points.row(vertices[0]);
    let mut normal = if dimension == 1 {
        Array1::ones(1)
    } else {
        let mut matrix = DMatrix::from_fn(dimension, dimension, |i, j| {
            if i < dimension - 1 {
                points[[vertices[i + 1], j]] - origin[j]
            } else {
                0.0
            }
        });
        // Unit edge rows make the rank decision depend on angles, not unequal edge lengths.
        for row in 0..dimension - 1 {
            let scale = (0..dimension).fold(0.0_f64, |largest, column| {
                largest.max(matrix[(row, column)].abs())
            });
            if !scale.is_finite() || scale == 0.0 {
                return Err(unavailable(
                    GeometryStatus::Degenerate,
                    "a hull facet edge is zero or not finite",
                ));
            }
            let norm = (0..dimension).fold(0.0_f64, |norm, column| {
                norm.hypot(matrix[(row, column)] / scale)
            });
            for column in 0..dimension {
                matrix[(row, column)] = matrix[(row, column)] / scale / norm;
            }
        }
        match closed_form_normal(&matrix, dimension, tolerance)? {
            Some(normal) => normal,
            None => {
                let decomposition = matrix.svd(false, true);
                if decomposition.singular_values[dimension - 2] <= tolerance {
                    return Err(unavailable(
                        GeometryStatus::Degenerate,
                        "a hull horizon facet lacks reliable affine rank",
                    ));
                }
                let vt = decomposition.v_t.ok_or_else(|| {
                    unavailable(
                        GeometryStatus::ArithmeticUnavailable,
                        "facet singular vectors are unavailable",
                    )
                })?;
                Array1::from_iter((0..dimension).map(|j| vt[(dimension - 1, j)]))
            }
        }
    };
    let mut offset = normal.dot(&origin);
    let projection = normal.dot(&interior) - offset;
    if !projection.is_finite() || projection.abs() <= tolerance {
        return Err(unavailable(
            GeometryStatus::Degenerate,
            "hull interior is not separated reliably from a facet",
        ));
    }
    if projection > 0.0 {
        normal *= -1.0;
        offset = -offset;
    }
    Ok(HullFacet {
        vertices,
        normal,
        offset,
    })
}

/// Check closed simplicial topology and containment of all input points within the fit allowance.
/// Return no replacement geometry when either consistency check fails.
fn validate_hull(
    points: ArrayView2<'_, f64>,
    facets: &[HullFacet],
    tolerance: f64,
) -> RegionResult<()> {
    let dimension = points.ncols();
    let mut ridges: BTreeMap<Vec<usize>, usize> = BTreeMap::new();
    for face in facets {
        for omitted in 0..dimension {
            let ridge = face
                .vertices
                .iter()
                .enumerate()
                .filter_map(|(j, &i)| (j != omitted).then_some(i))
                .collect::<Vec<_>>();
            *ridges.entry(ridge).or_default() += 1;
        }
        if points
            .rows()
            .into_iter()
            .any(|row| face.normal.dot(&row) - face.offset > tolerance)
        {
            return Err(unavailable(
                GeometryStatus::HullConsistency,
                "hull facets disagree with the inside evidence",
            ));
        }
    }
    if ridges.values().any(|&count| count != 2) {
        return Err(unavailable(
            GeometryStatus::HullConsistency,
            "hull facets do not form a closed boundary",
        ));
    }
    Ok(())
}
