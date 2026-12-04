//! Pending hull boxes, local supporting planes, explicit or inferred facet tolerances, and trial shortcuts.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::ConvexHullRegion;
use crate::base::{
    compare_rows, merge_labeled_rows, projection_rounding_factor, sorted_unique_last_rows,
    unavailable, validate_domain, validate_points, validate_sampling_box_slack,
};
use crate::{
    CandidateRegion, GeometryStatus, GeometryWorkPolicy, RegionError, RegionResult,
    RegionScoringOptions, TrialMembership, TrialMembershipRule,
};
use designopt_core::DesignBox;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use serde::Serialize;
use std::sync::OnceLock;

/// Fit, membership, growth, and proposal options of a [`ConvexHullRegion`].
#[derive(Debug, Clone, Default, Serialize)]
pub struct HullRegionOptions {
    /// Use domain-normalized fit coordinates. Default: `false` (physical coordinates).
    /// This selects the coordinates of the rank test, the facet projections, and an explicit tolerance.
    /// The rank test can reject strongly anisotropic physical evidence that normalized coordinates accept.
    pub normalize_variables: bool,
    /// Normalize radial growth directions by domain widths. Default: `false` (physical directions).
    pub normalize_growth_direction: bool,
    /// Nonnegative absolute facet tolerance, in fit-coordinate projection units.
    /// Default: `None`, which infers local floating-point allowances.
    pub classification_tolerance: Option<f64>,
    /// Deficit ranking policy and facet weights. Default: maximum-deficit scores. Ranking only.
    pub scoring: RegionScoringOptions,
    /// Let component trimming take the membership of a hull trial from a shortcut. Default: `false`.
    ///
    /// With `false`, every trial runs the exact full update: one fit of the kept rows restricts the
    /// earlier inside rows, and one fit of the merged rows gives the membership. Its availability is that
    /// of a real update. With `true`, [`Region::trimming_trial_membership`](crate::Region::trimming_trial_membership) tries two shortcuts,
    /// and then the full trial:
    /// 1. The guarded shortcut needs no trial fit. It fits the facets of the rows labeled inside once.
    ///    It returns the labels when every other row lies beyond one facet plane by more than a rounding band.
    ///    It applies in at most three coordinates, with an automatic or zero tolerance and no variant score.
    /// 2. The single-fit shortcut applies when earlier evidence rows exist and every earlier inside row occurs
    ///    among the trial rows, and when the kept rows in trial order pass the rank test of the preliminary fit.
    ///    It fits the sorted unique inside rows once. Its coordinates equal those of the full update.
    ///
    /// No shortcut gives a membership to a rank-deficient trial, whose inside rows cannot span a full-dimensional
    /// hull. Component trimming rejects such a trial in both modes and counts it in `rank_deficient_trials`.
    ///
    /// The guard assumes that a hull fit moves each facet outward by at most `1024 * eps * E`,
    /// where `E` bounds the distance between two domain points. Hull fitting gives no certified bound.
    /// Both shortcuts skip fits of the full update, so other failures of those fits are not recorded:
    /// a construction tolerance or a consistency check on full-rank rows, for example.
    /// A search can therefore report complete where the exact rule reports incomplete.
    /// The trimming results count these trials in `shortcut_trials`. A selected proposal still receives the full update.
    ///
    /// Tradeoff (speed versus truthful signals): the option suits well-scaled hulls in few coordinates and many
    /// trimming passes. On the `component_hull_4d` benchmark (two 2D hulls), it made the five-seed run about
    /// 2.8 times faster with the same regions.
    pub fast_trial_membership: bool,
    /// Keep only the evidence rows that define the hull after a full update ([`refit`](ConvexHullRegion::refit)).
    /// Default: `false` (keep every row).
    ///
    /// With `false`, each refit keeps every merged row, so the evidence grows by the new rows of each update.
    /// Growth already resets the evidence to the grown vertex rows, so this growth matters in consolidation, where
    /// regions do not grow. With `true`, after the hull of a refit is fitted, its evidence keeps only the rows that
    /// define the hull record, in their stored order and with their labels and shape flags:
    /// the hull vertices (the shape rows), the first inside row at the smallest and the largest value of each
    /// coordinate (they give the envelope), and for each facet the first inside row with the largest positive
    /// projection (it places the classification plane). The facets, the planes, the envelope, the measure,
    /// and the membership of that refit stay the same. Fits, trials that a shortcut decides, `with_evidence`,
    /// and growth are not changed.
    ///
    /// The dropped rows rarely matter. A later mixed-label refit restricts the earlier inside rows by a fresh
    /// hull of its new inside rows, and then fits the merged inside rows. An earlier inside row that the fresh
    /// hull accepts lies in that hull (up to the fit allowances), so in exact arithmetic it cannot move the
    /// merged hull. An all-inside refit fits the earlier rows and the new rows, and the earlier vertices span
    /// the same hull as all earlier rows.
    ///
    /// Tradeoff (solution quality): with `true`, the cost of a refit does not grow with the iteration count,
    /// because the restriction, the merge, and the fit see only the defining earlier rows. Later hulls can still
    /// differ: the fit allowances, the removal of flat-face points, and the plane placement see other rows, and a
    /// new outside row that repeats a kept row can remove a row that the full evidence would replace by another.
    /// Later labels, measures, and statuses can therefore change. The stored diagnostics change: `definition`,
    /// `active_design`, and the evidence rows that seed hit-and-run sampling hold fewer rows.
    pub keep_defining_rows_only: bool,
    /// Fraction in `[0, 1]` that widens the proposal box (`sampling_box`) of a fitted hull toward the relaxed
    /// evidence box. Default: `0` (the evidence box of the fit).
    ///
    /// A positive slack `s` gives the endpoints
    /// `strict * (1 - s) + relaxed * s` for each coordinate. With definition evidence, `strict` is the box of the
    /// inside rows and `relaxed` is the relaxed evidence box (each face reaches the nearest outside row whose other
    /// coordinates lie inside `strict`, or the data extremum without such a row), both clipped to the domain.
    /// Without definition evidence, `strict` is the box of the hull vertices and `relaxed` is the domain.
    /// A hull before its first fit proposes in its pending box (or the domain) for every slack.
    /// The result is clipped to the domain, which changes an endpoint only at rounding level.
    ///
    /// The slack changes proposals, not membership: the facets, `classify`, `membership_box`, `plot_envelope`,
    /// the measure, trimming, and geometry comparisons do not change. Tradeoff: a larger box lets samplers propose
    /// designs between the hull and the nearest outside evidence, so the acceptance rate of rejection sampling falls.
    pub sampling_box_slack: f64,
}

impl HullRegionOptions {
    /// Check the options.
    ///
    /// # Errors
    ///
    /// `InvalidInput`, naming the field, for a negative or nonfinite `classification_tolerance` or a
    /// `sampling_box_slack` outside `[0, 1]` (NaN included).
    pub fn validate(&self) -> RegionResult<()> {
        if self
            .classification_tolerance
            .is_some_and(|value| !value.is_finite() || value < 0.0)
        {
            return Err(RegionError::InvalidInput(
                "classification_tolerance must be finite and nonnegative".into(),
            ));
        }
        validate_sampling_box_slack(self.sampling_box_slack)
    }
}

/// Row-independent parts of one facet-deficit query, prepared once per query.
struct DeficitTerms {
    /// Explicit nonnegative tolerance, or None for the automatic allowance.
    tolerance: Option<f64>,
    /// Domain widths, which divide coordinate differences in normalized fit coordinates.
    widths: Array1<f64>,
    /// Per-facet span `sum(extent_j * |normal_j|)` of the automatic allowance. Empty with a tolerance.
    spans: Vec<f64>,
    /// Allowance factor `K = max(10, d + 2)` in units in the last place.
    factor: f64,
}

impl ConvexHullRegion {
    /// Construct an uninitialized hull with whole-domain box membership and undefined measure.
    /// No corners or facets are enumerated until a fit needs them.
    pub fn new(bounds: DesignBox) -> RegionResult<Self> {
        validate_domain(&bounds)?;
        let dimension = bounds.dimension();
        Ok(Self {
            envelope: bounds.clone(),
            bounds,
            vertices: Array2::zeros((0, dimension)),
            unit_vertices: Array2::zeros((0, dimension)),
            facets: Vec::new(),
            measure: None,
            definition: None,
            fitted: false,
            initialized: false,
            options: HullRegionOptions::default(),
            classification_references: Array2::zeros((0, dimension)),
            classification_normals: Array2::zeros((0, dimension)),
            classification_offsets: Array1::zeros(0),
            proposal: None,
        })
    }
    /// Return the configured classification and growth choices.
    pub fn options(&self) -> &HullRegionOptions {
        &self.options
    }
    /// Replace the options and rebuild the classification planes from the existing geometry.
    /// A positive `sampling_box_slack` recomputes the proposal box of a fitted hull.
    ///
    /// # Errors
    ///
    /// The errors of [`HullRegionOptions::validate`], and arithmetic errors of the plane placement.
    pub fn with_options(mut self, options: HullRegionOptions) -> RegionResult<Self> {
        options.validate()?;
        self.options = options;
        if self.fitted {
            self.rebuild_classification()?;
        }
        self.with_proposal_box()
    }
    /// Fit the hull of the rows labeled inside with explicit options.
    ///
    /// # Errors
    ///
    /// The errors of [`ConvexHullRegion::fit`] and of [`HullRegionOptions::validate`].
    pub fn fit_with_options(
        bounds: DesignBox,
        samples: ArrayView2<'_, f64>,
        inside: ArrayView1<'_, bool>,
        policy: &GeometryWorkPolicy,
        options: HullRegionOptions,
    ) -> RegionResult<Self> {
        Self::fit_native(bounds, samples, inside, policy, options)
    }
    /// Return facet-reference points, outward normals, and nonnegative local supporting offsets in classifier units.
    pub fn classification_planes(&self) -> (&Array2<f64>, &Array2<f64>, &Array1<f64>) {
        (
            &self.classification_references,
            &self.classification_normals,
            &self.classification_offsets,
        )
    }
    /// Place every plane at the farther of its first facet vertex and its outermost inside evidence projection.
    /// Projections from a facet vertex round less than projections from the facet center, which is an average of the vertices.
    /// Fixed coordinate accumulation makes later batch sizes irrelevant to these placements.
    pub(super) fn rebuild_classification(&mut self) -> RegionResult<()> {
        let dimension = self.bounds.dimension();
        let widths = self.bounds.lengths();
        self.classification_references = Array2::zeros((self.facets.len(), dimension));
        self.classification_normals = Array2::zeros((self.facets.len(), dimension));
        self.classification_offsets = Array1::zeros(self.facets.len());
        for (index, facet) in self.facets.iter().enumerate() {
            self.classification_references
                .row_mut(index)
                .assign(&self.vertices.row(facet.vertices[0]));
            let mut normal = facet.normal.clone();
            if !self.options.normalize_variables {
                normal /= &widths;
                let scale = normal
                    .iter()
                    .fold(0.0_f64, |norm, value| norm.hypot(*value));
                if !scale.is_finite() || scale == 0.0 {
                    return Err(unavailable(
                        GeometryStatus::ArithmeticUnavailable,
                        "physical hull normal is unavailable",
                    ));
                }
                normal /= scale;
            }
            self.classification_normals.row_mut(index).assign(&normal);
            let mut offset = 0.0_f64;
            if let Some(definition) = &self.definition {
                for (row, inside) in definition
                    .samples()
                    .rows()
                    .into_iter()
                    .zip(definition.is_inside())
                {
                    if *inside {
                        offset = offset.max(self.local_projection(row, index, widths.view())?);
                    }
                }
            }
            if !offset.is_finite() {
                return Err(unavailable(
                    GeometryStatus::ArithmeticUnavailable,
                    "hull supporting offset is not finite",
                ));
            }
            self.classification_offsets[index] = offset;
        }
        Ok(())
    }
    /// Return a fixed-order local facet projection for one finite physical point.
    /// `widths` holds the domain widths, which divide the difference in normalized fit coordinates.
    fn local_projection(
        &self,
        point: ArrayView1<'_, f64>,
        facet: usize,
        widths: ArrayView1<'_, f64>,
    ) -> RegionResult<f64> {
        let mut projection = 0.0;
        for j in 0..point.len() {
            let difference = point[j] - self.classification_references[[facet, j]];
            let difference = if self.options.normalize_variables {
                difference / widths[j]
            } else {
                difference
            };
            projection += difference * self.classification_normals[[facet, j]];
        }
        if !projection.is_finite() {
            return Err(unavailable(
                GeometryStatus::ArithmeticUnavailable,
                "hull facet projection is not finite",
            ));
        }
        Ok(projection)
    }
    /// Return the tolerance-adjusted facet deficits of finite query rows: one row per query row, one column per facet.
    ///
    /// A positive deficit rejects a point. An explicit `tolerance` replaces the automatic allowance;
    /// `None` uses the stored tolerance, then the automatic allowance.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for invalid rows or tolerance. `CapabilityUnavailable` for a pending box, which has
    /// no facets. `ArithmeticUnavailable` for a deficit that is not finite.
    pub fn facet_deficits(
        &self,
        samples: ArrayView2<'_, f64>,
        tolerance: Option<f64>,
    ) -> RegionResult<Array2<f64>> {
        let terms = self.deficit_terms(samples, tolerance)?;
        let mut result = Array2::zeros((samples.nrows(), self.facets.len()));
        for (i, point) in samples.rows().into_iter().enumerate() {
            for facet in 0..self.facets.len() {
                result[[i, facet]] = self.facet_deficit(point, facet, &terms)?;
            }
        }
        Ok(result)
    }

    /// Validate a deficit query and prepare the parts of the allowance that do not depend on the row.
    ///
    /// Inputs: finite query rows of the domain width and an optional finite nonnegative tolerance.
    /// None selects the stored tolerance, and then the automatic allowance. Errors: invalid rows or
    /// tolerance return `InvalidInput`, and a pending hull returns `CapabilityUnavailable`.
    /// For the automatic allowance, the output holds the coordinate extent of the hull vertices and,
    /// per facet, the span `sum(extent_j * |normal_j|)`, summed in coordinate order.
    fn deficit_terms(
        &self,
        samples: ArrayView2<'_, f64>,
        tolerance: Option<f64>,
    ) -> RegionResult<DeficitTerms> {
        validate_points(samples, self.bounds.dimension())?;
        let tolerance = tolerance.or(self.options.classification_tolerance);
        if tolerance.is_some_and(|value| !value.is_finite() || value < 0.0) {
            return Err(RegionError::InvalidInput(
                "facet tolerance must be finite and nonnegative".into(),
            ));
        }
        if !self.fitted {
            return Err(unavailable(
                GeometryStatus::CapabilityUnavailable,
                "pending hull box has no fitted facets",
            ));
        }
        let dimension = self.bounds.dimension();
        let widths = self.bounds.lengths();
        let mut spans = Vec::new();
        if tolerance.is_none() {
            // Extreme points attain each coordinate range, so the vertices give the range of all hull points.
            let mut extent = Array1::zeros(dimension);
            for j in 0..dimension {
                let column = self.vertices.column(j);
                extent[j] = column.iter().copied().fold(f64::NEG_INFINITY, f64::max)
                    - column.iter().copied().fold(f64::INFINITY, f64::min);
                if self.options.normalize_variables {
                    extent[j] /= widths[j];
                }
            }
            spans = (0..self.facets.len())
                .map(|facet| {
                    let mut span = 0.0;
                    for j in 0..dimension {
                        span += extent[j] * self.classification_normals[[facet, j]].abs();
                    }
                    span
                })
                .collect();
        }
        Ok(DeficitTerms {
            tolerance,
            widths,
            spans,
            factor: projection_rounding_factor(dimension),
        })
    }

    /// Return the tolerance-adjusted deficit of one validated query row against one facet.
    ///
    /// The projection is `sum(difference_j * normal_j)` in the fit coordinates, from the facet reference point.
    /// The automatic allowance is `K` units in the last place of `max(magnitude, span, MIN_POSITIVE)`, with
    /// `K = max(10, d + 2)`, the magnitude `sum(|difference_j| * |normal_j|)`, and the span of `deficit_terms`.
    /// The allowance grows with the coordinate count as the forward error bound of the projection sum does.
    /// The projection and the magnitude share one coordinate loop. Each keeps its own sum in coordinate order,
    /// so both values have the bits of separate loops. Errors come in this order: a projection that is not
    /// finite, an allowance that is not finite, and a deficit that is not finite (all `ArithmeticUnavailable`).
    fn facet_deficit(
        &self,
        point: ArrayView1<'_, f64>,
        facet: usize,
        terms: &DeficitTerms,
    ) -> RegionResult<f64> {
        let mut projection = 0.0;
        let mut magnitude = 0.0;
        for j in 0..point.len() {
            let difference = point[j] - self.classification_references[[facet, j]];
            let difference = if self.options.normalize_variables {
                difference / terms.widths[j]
            } else {
                difference
            };
            let normal = self.classification_normals[[facet, j]];
            projection += difference * normal;
            magnitude += difference.abs() * normal.abs();
        }
        if !projection.is_finite() {
            return Err(unavailable(
                GeometryStatus::ArithmeticUnavailable,
                "hull facet projection is not finite",
            ));
        }
        let allowance = if let Some(value) = terms.tolerance {
            value
        } else {
            let span = terms.spans[facet];
            let scale = magnitude.max(span).max(f64::MIN_POSITIVE);
            let allowance = terms.factor * (scale.next_up() - scale);
            if !magnitude.is_finite() || !span.is_finite() || !allowance.is_finite() {
                return Err(unavailable(
                    GeometryStatus::ArithmeticUnavailable,
                    "hull rounding allowance is not finite; use an explicit tolerance",
                ));
            }
            allowance
        };
        let deficit = projection - self.classification_offsets[facet] - allowance;
        if !deficit.is_finite() {
            return Err(unavailable(
                GeometryStatus::ArithmeticUnavailable,
                "hull facet deficit is not finite",
            ));
        }
        Ok(deficit)
    }

    /// Classify finite query rows of a fitted hull without the rows-by-facets deficit matrix.
    ///
    /// Inputs: finite rows of the domain width. Output: one label and one score per row, equal to those of
    /// `classify`. This path applies without variant scoring: a row is inside every facet when all its deficits
    /// are at most zero, and its facet score is its largest deficit. Both are folded per row in facet order,
    /// as `RegionScoringOptions::score` does with the matrix. The deficits of every row come first and the box
    /// test second, as in the matrix path, so the first error is the same.
    pub(super) fn classify_folded(
        &self,
        samples: ArrayView2<'_, f64>,
    ) -> RegionResult<crate::RegionClassification> {
        let terms = self.deficit_terms(samples, None)?;
        let mut inside = Vec::with_capacity(samples.nrows());
        let mut largest = Vec::with_capacity(samples.nrows());
        let mut deficits = Vec::with_capacity(self.facets.len());
        for point in samples.rows() {
            deficits.clear();
            for facet in 0..self.facets.len() {
                deficits.push(self.facet_deficit(point, facet, &terms)?);
            }
            // The expressions of `RegionScoringOptions::score`, so a tie of the two zeros keeps its sign.
            inside.push(deficits.iter().all(|value| *value <= 0.0));
            largest.push(deficits.iter().copied().fold(f64::NEG_INFINITY, f64::max));
        }
        let mut result = crate::base::classify_box(&self.bounds, samples)?;
        for i in 0..samples.nrows() {
            result.is_inside[i] &= inside[i];
            result.score[i] = result.score[i].max(largest[i]);
        }
        Ok(result)
    }
    /// Return the inside labels of `classify` for a fitted hull without variant scoring, without any score.
    ///
    /// Inputs: finite rows of the domain width. Output: one label per row, equal to the label of `classify`.
    /// The domain box test comes first and uses coordinate comparisons only. Each row inside the domain is then
    /// tested facet by facet with `facet_deficit`, in facet order, and the first positive deficit ends its tests:
    /// one facet that rejects a row decides its label (an early stop).
    /// Errors: invalid rows and the pending-hull error of `deficit_terms`, then the arithmetic errors of the
    /// facets that are tested. The facets after the first rejecting one, the rows outside the domain, and the box
    /// scores are not computed, so their arithmetic errors do not occur.
    pub(super) fn labels_folded(&self, samples: ArrayView2<'_, f64>) -> RegionResult<Array1<bool>> {
        let terms = self.deficit_terms(samples, None)?;
        let mut inside = self.bounds.contains(samples)?;
        for (label, point) in inside.iter_mut().zip(samples.rows()) {
            if !*label {
                continue;
            }
            for facet in 0..self.facets.len() {
                if self.facet_deficit(point, facet, &terms)? > 0.0 {
                    *label = false;
                    break;
                }
            }
        }
        Ok(inside)
    }
    /// Return prior labeled rows for a refit. A pending positive-width seed contributes its complete box corners.
    fn refit_prior(&self) -> RegionResult<(Array2<f64>, Array1<bool>)> {
        let dimension = self.bounds.dimension();
        let mut values: Vec<f64> = Vec::new();
        let mut labels = Vec::new();
        if let Some(definition) = &self.definition {
            values.extend(definition.samples().iter().copied());
            labels.extend(definition.is_inside().iter().copied());
        }
        if !self.fitted
            && self.initialized
            && self.envelope.lengths().iter().all(|width| *width > 0.0)
        {
            let count = 1_usize
                .checked_shl(self.bounds.dimension().try_into().unwrap_or(u32::MAX))
                .ok_or_else(|| {
                    unavailable(
                        GeometryStatus::WorkLimit,
                        "pending hull corner count exceeds addressable memory",
                    )
                })?;
            if count > 100_000 {
                return Err(unavailable(
                    GeometryStatus::WorkLimit,
                    "pending hull fit exceeds the fixed 100000 corner limit",
                ));
            }
            let corners = crate::box_corners(&self.envelope)?;
            values.extend(corners.iter().copied());
            labels.extend(std::iter::repeat_n(true, corners.nrows()));
        }
        // Both tables iterate in row-major order, so the flat buffer holds whole rows in order.
        Ok((
            Array2::from_shape_vec((labels.len(), dimension), values)
                .map_err(|error| RegionError::InvalidInput(error.to_string()))?,
            Array1::from_vec(labels),
        ))
    }
    /// Return the membership of one mixed-label trial from a shortcut, or None when the full trial must run.
    ///
    /// `samples` holds finite rows, and `retained` holds one label per row. The result has one label per row,
    /// and it names the shortcut that gave it. None means that `fast_trial_membership` is false, that the labels
    /// are not mixed, that a row lies outside the domain, or that neither shortcut applies. Without earlier evidence
    /// rows (no definition and no pending box corners), the single-fit shortcut does not apply:
    /// the full trial then runs one fit and no preliminary fit, so there is nothing to skip.
    /// Invalid rows or labels, and a fit or classification failure of the single fit, remain errors.
    ///
    /// The full trial fits the new inside rows to restrict the prior inside rows, and then it fits the merged rows.
    /// 1. The guarded shortcut (`removed_rows_leave_kept_hull`) proves that this trial keeps exactly the labels.
    ///    It skips both trial fits. Its conditions are no variant score,
    ///    an automatic or zero tolerance, and at most three coordinates. A score or a positive tolerance changes the fit.
    ///    A zero tolerance accepts fewer points than the automatic one, so the proof holds for it too.
    /// 2. The single-fit shortcut applies when every prior inside row occurs in `samples`. The new labels then replace
    ///    all of them, so the inside rows of the merged fit depend only on `samples`.
    ///    One fit of those sorted unique rows gives the same hull. It skips the preliminary fit.
    ///    That fit's rank test sees the rows in trial order and can fail where the single fit passes.
    ///    The shortcut therefore runs that rank test first. A failure returns None, so the full trial decides the
    ///    rank-deficient trial, and component trimming rejects it as the exact rule does.
    ///
    /// Neither shortcut returns a membership for a rank-deficient trial. The guard requires an inradius that makes
    /// both trial fits pass the rank test (step 6 of `removed_rows_leave_kept_hull`). The single-fit shortcut tests
    /// the preliminary rows itself, and its own fit has the inside rows of the merged fit, in the same sorted order.
    pub(crate) fn trial_membership(
        &self,
        samples: ArrayView2<'_, f64>,
        retained: ArrayView1<'_, bool>,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<Option<TrialMembership>> {
        if !self.options.fast_trial_membership {
            return Ok(None);
        }
        validate_points(samples, self.bounds.dimension())?;
        if samples.nrows() != retained.len() {
            return Err(RegionError::InvalidInput(
                "hull labels must match rows".into(),
            ));
        }
        if !retained.iter().any(|value| *value)
            || !retained.iter().any(|value| !*value)
            || !self.bounds.contains(samples)?.iter().all(|inside| *inside)
        {
            return Ok(None);
        }
        if self.guard_proves_trial_labels(samples, retained, policy)? {
            return Ok(Some(TrialMembership {
                is_inside: retained.to_owned(),
                rule: TrialMembershipRule::HullGuard,
            }));
        }
        let (prior, prior_labels) = self.refit_prior()?;
        // Without earlier rows, the full trial skips the preliminary fit, so it is one fit already.
        if prior.nrows() == 0 {
            return Ok(None);
        }
        let mut order: Vec<usize> = (0..samples.nrows()).collect();
        order.sort_by(|&first, &second| compare_rows(samples.row(first), samples.row(second)));
        if !prior_inside_rows_occur(samples, &order, prior.view(), prior_labels.view()) {
            return Ok(None);
        }
        // The full update first fits the kept rows in trial order. When they fail the rank test of that fit,
        // the trial is rank-deficient, and the full trial must decide it. The single fit sees the rows in sorted
        // order, so its rank test could pass, and it would give a membership to a rank-deficient trial.
        if !super::inside_rows_span(
            &self.bounds,
            samples,
            retained,
            self.options.normalize_variables,
        )? {
            return Ok(None);
        }
        let dimension = self.bounds.dimension();
        let (points, labels) = merge_labeled_rows(
            Array2::zeros((0, dimension)).view(),
            Array1::from_elem(0, false).view(),
            samples,
            retained,
        )?;
        let fitted = Self::fit_with_options(
            self.bounds.clone(),
            points.view(),
            labels.view(),
            policy,
            self.options.clone(),
        )?;
        Ok(Some(TrialMembership {
            is_inside: fitted.classify(samples)?.is_inside,
            rule: TrialMembershipRule::HullSingleFit,
        }))
    }
    /// Return whether the guarded trial membership proves that a trial keeps exactly `retained`.
    ///
    /// `samples` holds validated finite rows in the domain, and `retained` holds mixed labels.
    /// Return false without a test for a variant score, a positive `classification_tolerance`, or more than three coordinates.
    ///
    /// The fit coordinates are the unit coordinates with `normalize_variables`, and the physical coordinates otherwise.
    /// `E` bounds the distance between two domain points in those coordinates: `2 * sqrt(d)` in unit coordinates,
    /// and twice the norm of the largest absolute bound of each coordinate otherwise.
    /// The trial fits hold at most the trial rows, the definition rows, and the `2^d` corners of a pending box.
    fn guard_proves_trial_labels(
        &self,
        samples: ArrayView2<'_, f64>,
        retained: ArrayView1<'_, bool>,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<bool> {
        let Some((points, scale)) = self.guard_coordinates(samples) else {
            return Ok(false);
        };
        Ok(self.guard_proves_labels(points.view(), scale, retained, policy))
    }
    /// Return the fit coordinates of the trial rows and the distance bound `E` of the guard.
    ///
    /// `samples` holds validated finite rows. The result is None when the guard does not apply: for a variant score,
    /// a positive `classification_tolerance`, or more than three coordinates. The coordinates and `E` depend only
    /// on the rows and the hull options, not on the trial labels (see `guard_proves_trial_labels`).
    fn guard_coordinates(&self, samples: ArrayView2<'_, f64>) -> Option<(Array2<f64>, f64)> {
        let dimension = self.bounds.dimension();
        if self.options.scoring.enabled
            || self
                .options
                .classification_tolerance
                .is_some_and(|value| value != 0.0)
            || dimension > 3
        {
            return None;
        }
        let lower = self.bounds.lower();
        let upper = self.bounds.upper();
        Some(if self.options.normalize_variables {
            let widths = self.bounds.lengths();
            let unit = Array2::from_shape_fn(samples.dim(), |(i, j)| {
                (samples[[i, j]] - lower[j]) / widths[j]
            });
            (unit, 2.0 * (dimension as f64).sqrt())
        } else {
            let largest = (0..dimension).fold(0.0_f64, |norm, j| {
                norm.hypot(lower[j].abs().max(upper[j].abs()))
            });
            (samples.to_owned(), 2.0 * largest)
        })
    }
    /// Return whether the guard proves the trial labels, from the coordinates of `guard_coordinates`.
    ///
    /// `points` holds the fit coordinates of the trial rows, `scale` is `E`, and `retained` holds mixed labels.
    /// The kept rows and the removed rows follow from the labels. The rest is `removed_rows_leave_kept_hull`.
    fn guard_proves_labels(
        &self,
        points: ArrayView2<'_, f64>,
        scale: f64,
        retained: ArrayView1<'_, bool>,
        policy: &GeometryWorkPolicy,
    ) -> bool {
        let definition_rows = self
            .definition
            .as_ref()
            .map_or(0, |definition| definition.samples().nrows());
        let trial_rows = points.nrows() + definition_rows + (1_usize << self.bounds.dimension());
        let kept: Vec<usize> = (0..points.nrows()).filter(|&i| retained[i]).collect();
        let removed: Vec<usize> = (0..points.nrows()).filter(|&i| !retained[i]).collect();
        removed_rows_leave_kept_hull(
            points.select(Axis(0), &kept).view(),
            points.select(Axis(0), &removed).view(),
            scale,
            trial_rows,
            policy,
        )
    }
    /// Merge new labeled evidence, restricting prior inside rows by a fresh hull only for mixed new labels.
    /// Latest labels win at duplicate points. Preserve pending seed corners until the first real fit.
    /// With `keep_defining_rows_only`, the refit keeps only the evidence rows that define the hull record.
    pub fn refit(
        &self,
        samples: ArrayView2<'_, f64>,
        retained: ArrayView1<'_, bool>,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<Self> {
        let (points, labels) = self.refit_evidence(samples, retained, policy)?;
        Self::fit_with_options(
            self.bounds.clone(),
            points.view(),
            labels.view(),
            policy,
            self.options.clone(),
        )?
        .finish_refit()
    }
    /// Apply the evidence option of a full update to a refitted hull.
    ///
    /// Input: the hull that a refit has just fitted. Output: the same hull, with its evidence reduced to the
    /// defining rows when `keep_defining_rows_only` is true (see that option), else unchanged.
    fn finish_refit(self) -> RegionResult<Self> {
        if self.options.keep_defining_rows_only {
            self.keep_defining_rows()
        } else {
            Ok(self)
        }
    }
    /// Return this fitted hull with its evidence reduced to the rows that define the hull record.
    ///
    /// The kept rows are the shape rows (the hull vertices of the fit), the first inside row at the smallest and
    /// the largest value of each coordinate, and, for each facet, the first inside row with the largest positive
    /// local projection. The fit took its envelope from the inside extrema and placed each classification plane at
    /// the larger of zero and the largest inside projection, so a plane placement over the kept rows gives the same
    /// offsets. The facets, the planes, the envelope, and the measure are not changed. The projections repeat
    /// those of the plane placement of the fit, so they are finite, and an error cannot occur in practice.
    fn keep_defining_rows(mut self) -> RegionResult<Self> {
        let Some(definition) = self.definition.take() else {
            return Ok(self);
        };
        let samples = definition.samples();
        let inside = definition.is_inside();
        let mut keep = definition.is_shape().clone();
        let inside_rows: Vec<usize> = (0..samples.nrows()).filter(|&i| inside[i]).collect();
        if let Some(&first) = inside_rows.first() {
            for j in 0..samples.ncols() {
                let (mut lowest, mut highest) = (first, first);
                for &i in &inside_rows {
                    if samples[[i, j]] < samples[[lowest, j]] {
                        lowest = i;
                    }
                    if samples[[i, j]] > samples[[highest, j]] {
                        highest = i;
                    }
                }
                keep[lowest] = true;
                keep[highest] = true;
            }
        }
        let widths = self.bounds.lengths();
        for facet in 0..self.facets.len() {
            let mut outermost: Option<(usize, f64)> = None;
            for &i in &inside_rows {
                let projection = self.local_projection(samples.row(i), facet, widths.view())?;
                if projection > outermost.map_or(0.0, |(_, largest)| largest) {
                    outermost = Some((i, projection));
                }
            }
            if let Some((i, _)) = outermost {
                keep[i] = true;
            }
        }
        let rows: Vec<usize> = (0..samples.nrows()).filter(|&i| keep[i]).collect();
        self.definition = Some(
            crate::RegionDefinition::new(
                samples.select(Axis(0), &rows),
                inside.select(Axis(0), &rows),
            )?
            .with_shape_mask(definition.is_shape().select(Axis(0), &rows))?,
        );
        // The relaxed evidence box of a positive `sampling_box_slack` sees only the kept rows.
        self.with_proposal_box()
    }
    /// Return the merged rows and labels that `refit` fits. This is the first part of `refit`.
    ///
    /// `samples` holds finite rows of the domain dimension, and `retained` holds one new label per row.
    /// The prior rows are the definition rows and the corners of a pending box. When prior rows exist and
    /// the new labels are mixed, a fresh hull of the new inside rows restricts the prior inside rows: a prior
    /// row stays inside only when that hull accepts it. The fresh fit is the preliminary fit of a mixed-label update.
    /// Only the prior rows labeled inside are classified, because the restriction cannot change another label.
    /// An arithmetic failure of a prior row labeled outside is therefore not raised.
    /// The merge then sorts the unique rows, and the latest label wins at a duplicate row.
    /// A failure of the preliminary fit returns its error.
    fn refit_evidence(
        &self,
        samples: ArrayView2<'_, f64>,
        retained: ArrayView1<'_, bool>,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<(Array2<f64>, Array1<bool>)> {
        validate_points(samples, self.bounds.dimension())?;
        if samples.nrows() != retained.len() {
            return Err(RegionError::InvalidInput(
                "hull labels must match rows".into(),
            ));
        }
        let (prior, mut prior_labels) = self.refit_prior()?;
        if prior.nrows() > 0 && has_mixed_labels(retained) {
            self.restrict_prior_labels(samples, retained, prior.view(), &mut prior_labels, policy)?;
        }
        merge_labeled_rows(prior.view(), prior_labels.view(), samples, retained)
    }
    /// Restrict the prior inside rows by a fresh hull of the new inside rows: the preliminary fit of an update.
    ///
    /// `samples` and `retained` are the validated rows and mixed labels of the update. `prior` and `prior_labels`
    /// come from `refit_prior`. A prior row stays inside only when the fresh hull accepts it.
    /// The restriction can only clear a label, so only the prior rows still labeled inside are classified.
    /// Each row is classified on its own, so their labels equal those of a classification of all rows.
    /// A failure of the fresh fit or of that classification returns its error.
    fn restrict_prior_labels(
        &self,
        samples: ArrayView2<'_, f64>,
        retained: ArrayView1<'_, bool>,
        prior: ArrayView2<'_, f64>,
        prior_labels: &mut Array1<bool>,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<()> {
        let fresh = Self::fit_with_options(
            self.bounds.clone(),
            samples,
            retained,
            policy,
            self.options.clone(),
        )?;
        let candidates: Vec<usize> = (0..prior_labels.len())
            .filter(|&i| prior_labels[i])
            .collect();
        if !candidates.is_empty() {
            let allowed = fresh.inside_labels(prior.select(Axis(0), &candidates).view())?;
            for (position, &i) in candidates.iter().enumerate() {
                prior_labels[i] = allowed[position];
            }
        }
        Ok(())
    }
    /// Prepare the label-independent work of the update trials of this hull on `samples`.
    ///
    /// `samples` must hold finite rows of the domain dimension, else this returns the error of `validate_points`.
    /// The result prepares its parts at their first use (see `PreparedHullTrials`).
    pub(crate) fn prepare_trials<'a>(
        &'a self,
        samples: ArrayView2<'a, f64>,
    ) -> RegionResult<PreparedHullTrials<'a>> {
        validate_points(samples, self.bounds.dimension())?;
        Ok(PreparedHullTrials {
            region: self,
            samples,
            update: OnceLock::new(),
            guard: OnceLock::new(),
            single_fit: OnceLock::new(),
        })
    }
    /// Return whether the update `refit(samples, retained)` is rank-deficient.
    ///
    /// `samples` holds finite rows of the domain dimension, and `retained` holds one new label per row.
    /// The result is true when the inside rows of one of the update's fits cannot span a full-dimensional hull:
    /// at most `dimension` rows, or rows that fail the rank test of a hull fit in the fit coordinates.
    /// The fits are the preliminary fit of the new inside rows (prior rows and mixed labels only) and the fit of
    /// the merged inside rows. The checks follow the update in order: the new inside rows first, then the merged rows.
    /// False means that both fits pass the test, so a failure of such an update has another cause.
    /// Invalid rows or labels, and an unavailable prior set, return errors. When the new inside rows pass the
    /// rank test, the merged rows need the preliminary fit again, and a failure of that fit returns its error.
    ///
    /// Theory. Rank-deficient rows describe a point, a segment, or another set of zero measure. A hull region
    /// must have a positive volume, so it cannot represent that set. The fit therefore returns `Degenerate`,
    /// although the geometry is well defined. Component trimming uses this query to separate that case from
    /// real arithmetic failures, which keep the unavailable signal.
    pub(crate) fn refit_is_rank_deficient(
        &self,
        samples: ArrayView2<'_, f64>,
        retained: ArrayView1<'_, bool>,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<bool> {
        validate_points(samples, self.bounds.dimension())?;
        if samples.nrows() != retained.len() {
            return Err(RegionError::InvalidInput(
                "hull labels must match rows".into(),
            ));
        }
        let normalize = self.options.normalize_variables;
        let (prior, _) = self.refit_prior()?;
        if prior.nrows() > 0
            && has_mixed_labels(retained)
            && !super::inside_rows_span(&self.bounds, samples, retained, normalize)?
        {
            return Ok(true);
        }
        let (points, labels) = self.refit_evidence(samples, retained, policy)?;
        Ok(!super::inside_rows_span(
            &self.bounds,
            points.view(),
            labels.view(),
            normalize,
        )?)
    }
}

/// Return whether the labels hold at least one inside row and at least one outside row.
fn has_mixed_labels(labels: ArrayView1<'_, bool>) -> bool {
    labels.iter().any(|value| *value) && labels.iter().any(|value| !*value)
}

/// Return whether every prior row labeled inside occurs among the trial rows.
///
/// `sorted` lists trial rows in the order of `compare_rows` and holds at least one row of each group of equal rows.
/// The function finds each prior inside row by binary search over these rows. `compare_rows` returns `Equal` exactly
/// for rows equal under `==`, so the search answers the same question as a scan of every trial row, with
/// `(P + S) log S` row comparisons instead of `P * S`. The answer depends on coordinates only, not on trial labels.
fn prior_inside_rows_occur(
    samples: ArrayView2<'_, f64>,
    sorted: &[usize],
    prior: ArrayView2<'_, f64>,
    prior_labels: ArrayView1<'_, bool>,
) -> bool {
    prior
        .rows()
        .into_iter()
        .zip(prior_labels)
        .all(|(row, inside)| {
            !*inside
                || sorted
                    .binary_search_by(|&index| compare_rows(samples.row(index), row))
                    .is_ok()
        })
}

/// Label-independent work of the update trials of one hull on one sample matrix.
///
/// Component trimming and leanness update one hull with the same rows for many proposals of one target.
/// Only the retained labels change between these trials. This value prepares, at its first use, the parts that
/// depend only on the hull and the rows, and every later trial reuses them:
/// - for the full update (`refit`): the prior rows and labels of `refit_prior`, and the sorted unique rows of the
///   prior rows followed by the trial rows, with the position of each unique row in that joined list;
/// - for the shortcuts of `fast_trial_membership`: the domain test of the rows, the fit coordinates of the guard,
///   the answer whether every prior inside row occurs among the trial rows, and the sorted unique trial rows.
///
/// Each method returns what the matching method of the hull returns for the same rows and labels, bit for bit,
/// also its errors. A part whose preparation fails is not kept. Each call then runs the matching method of the
/// hull, which reports that failure in its own order. The rows passed `validate_points` at preparation.
///
/// Theory. The merge of an update sorts its rows by their coordinates. The order and the groups of equal rows
/// depend only on the coordinates, so one sort serves every label vector. The latest label still wins at equal
/// rows, because each trial selects its own labels at the stored positions. This saves, per trial after the
/// first, the copy of the prior rows and an `O((P + S) log(P + S))` sort with two row views per comparison.
///
/// Each part is set once behind a `OnceLock`, so threads can share the value and run trials of one step at the
/// same time (see `SharedHullTrials`). The first thread that needs a part prepares it, and the others wait for it.
/// The parts depend only on the hull and the rows, so the preparing thread does not change any result.
pub(crate) struct PreparedHullTrials<'a> {
    region: &'a ConvexHullRegion,
    samples: ArrayView2<'a, f64>,
    /// Parts of the full update, or None when `refit_prior` failed.
    update: OnceLock<Option<PreparedUpdate>>,
    /// Parts of the guarded shortcut, or None when the domain test failed.
    guard: OnceLock<Option<PreparedGuard>>,
    /// Parts of the single-fit shortcut, or None when `refit_prior` failed.
    /// They are prepared only when a guard fails, as `trial_membership` reaches these steps only then.
    single_fit: OnceLock<Option<PreparedSingleFit>>,
}

/// Label-independent parts of the full update `refit`.
struct PreparedUpdate {
    /// Prior rows of `refit_prior`.
    prior: Array2<f64>,
    /// Labels of the prior rows before the restriction of a mixed-label update.
    prior_labels: Array1<bool>,
    /// Sorted unique rows of the prior rows followed by the trial rows: the rows of the merged fit.
    merged_rows: Array2<f64>,
    /// Position of each merged row in the joined list: a prior row below `prior.nrows()`, a trial row otherwise.
    merged_sources: Vec<usize>,
}

/// Label-independent parts of the guarded shortcut of `trial_membership`.
struct PreparedGuard {
    /// Whether every trial row lies in the domain.
    in_domain: bool,
    /// Fit coordinates and distance bound of `guard_coordinates`, or None when the guard does not apply.
    coordinates: Option<(Array2<f64>, f64)>,
}

/// Label-independent parts of the single-fit shortcut of `trial_membership`.
struct PreparedSingleFit {
    /// Whether `refit_prior` returned rows.
    has_prior_rows: bool,
    /// Whether every prior inside row occurs among the trial rows (`prior_inside_rows_occur`).
    prior_inside_rows_occur: bool,
    /// Sorted unique trial rows: the rows of the single fit.
    unique_rows: Array2<f64>,
    /// Position of each unique row among the trial rows.
    unique_sources: Vec<usize>,
}

impl PreparedHullTrials<'_> {
    /// Return the parts of the full update, preparing them at the first call. None means that `refit_prior` failed.
    ///
    /// The steps are those of `merge_labeled_rows`: join the prior rows and the trial rows, then keep the latest
    /// row of each group of equal rows in sorted order (`sorted_unique_last_rows`).
    fn update(&self) -> Option<&PreparedUpdate> {
        self.update
            .get_or_init(|| {
                let (prior, prior_labels) = self.region.refit_prior().ok()?;
                let joined = ndarray::concatenate(Axis(0), &[prior.view(), self.samples]).ok()?;
                let merged_sources = sorted_unique_last_rows(joined.view());
                Some(PreparedUpdate {
                    merged_rows: joined.select(Axis(0), &merged_sources),
                    prior,
                    prior_labels,
                    merged_sources,
                })
            })
            .as_ref()
    }

    /// Return the parts of the guarded shortcut, preparing them at the first call.
    /// None means that the domain test failed.
    fn guard(&self) -> Option<&PreparedGuard> {
        self.guard
            .get_or_init(|| {
                let region = self.region;
                let in_domain = region
                    .bounds
                    .contains(self.samples)
                    .ok()?
                    .iter()
                    .all(|inside| *inside);
                Some(PreparedGuard {
                    in_domain,
                    coordinates: region.guard_coordinates(self.samples),
                })
            })
            .as_ref()
    }

    /// Return the parts of the single-fit shortcut, preparing them at the first call.
    /// None means that `refit_prior` failed.
    ///
    /// One sort of the trial rows serves both the search of the prior inside rows and the single fit,
    /// because its unique rows hold one row of each group of equal rows.
    fn single_fit(&self) -> Option<&PreparedSingleFit> {
        self.single_fit
            .get_or_init(|| {
                let (prior, prior_labels) = self.region.refit_prior().ok()?;
                let unique_sources = sorted_unique_last_rows(self.samples);
                Some(PreparedSingleFit {
                    has_prior_rows: prior.nrows() > 0,
                    prior_inside_rows_occur: prior_inside_rows_occur(
                        self.samples,
                        &unique_sources,
                        prior.view(),
                        prior_labels.view(),
                    ),
                    unique_rows: self.samples.select(Axis(0), &unique_sources),
                    unique_sources,
                })
            })
            .as_ref()
    }

    /// Return the hull of these trials.
    pub(crate) fn region(&self) -> &ConvexHullRegion {
        self.region
    }

    /// Return the number of trial rows.
    pub(crate) fn rows(&self) -> usize {
        self.samples.nrows()
    }

    /// Return `ConvexHullRegion::refit(samples, retained, policy)` for the prepared rows.
    ///
    /// The steps are those of `refit`: check the labels, restrict the prior inside rows by the preliminary fit of a
    /// mixed-label update, select the labels of the sorted unique merged rows, fit those rows, and apply
    /// `keep_defining_rows_only`.
    pub(crate) fn refit(
        &self,
        retained: ArrayView1<'_, bool>,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<ConvexHullRegion> {
        let region = self.region;
        let Some(update) = self.update() else {
            return region.refit(self.samples, retained, policy);
        };
        if self.samples.nrows() != retained.len() {
            return Err(RegionError::InvalidInput(
                "hull labels must match rows".into(),
            ));
        }
        let mut prior_labels = update.prior_labels.clone();
        if update.prior.nrows() > 0 && has_mixed_labels(retained) {
            region.restrict_prior_labels(
                self.samples,
                retained,
                update.prior.view(),
                &mut prior_labels,
                policy,
            )?;
        }
        // The labels of the joined list are the prior labels followed by the trial labels.
        let prior_count = update.prior.nrows();
        let labels = Array1::from_iter(update.merged_sources.iter().map(|&source| {
            if source < prior_count {
                prior_labels[source]
            } else {
                retained[source - prior_count]
            }
        }));
        ConvexHullRegion::fit_with_options(
            region.bounds.clone(),
            update.merged_rows.view(),
            labels.view(),
            policy,
            region.options.clone(),
        )?
        .finish_refit()
    }

    /// Return `ConvexHullRegion::trial_membership(samples, retained, policy)` for the prepared rows.
    ///
    /// The steps and their order are those of `trial_membership`: the option test, the label checks, the domain
    /// test, the guarded shortcut, the prior rows and their search among the trial rows, the rank test of the
    /// preliminary fit, and the single fit of the sorted unique trial rows.
    pub(crate) fn trial_membership(
        &self,
        retained: ArrayView1<'_, bool>,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<Option<TrialMembership>> {
        let region = self.region;
        if !region.options.fast_trial_membership {
            return Ok(None);
        }
        let Some(guard) = self.guard() else {
            return region.trial_membership(self.samples, retained, policy);
        };
        if self.samples.nrows() != retained.len() {
            return Err(RegionError::InvalidInput(
                "hull labels must match rows".into(),
            ));
        }
        if !has_mixed_labels(retained) || !guard.in_domain {
            return Ok(None);
        }
        if let Some((points, scale)) = &guard.coordinates
            && region.guard_proves_labels(points.view(), *scale, retained, policy)
        {
            return Ok(Some(TrialMembership {
                is_inside: retained.to_owned(),
                rule: TrialMembershipRule::HullGuard,
            }));
        }
        // The ordinary method reports a failure of `refit_prior` at this step.
        let Some(parts) = self.single_fit() else {
            return region.trial_membership(self.samples, retained, policy);
        };
        if !parts.has_prior_rows || !parts.prior_inside_rows_occur {
            return Ok(None);
        }
        if !super::inside_rows_span(
            &region.bounds,
            self.samples,
            retained,
            region.options.normalize_variables,
        )? {
            return Ok(None);
        }
        let labels = retained.select(Axis(0), &parts.unique_sources);
        let fitted = ConvexHullRegion::fit_with_options(
            region.bounds.clone(),
            parts.unique_rows.view(),
            labels.view(),
            policy,
            region.options.clone(),
        )?;
        Ok(Some(TrialMembership {
            is_inside: fitted.classify(self.samples)?.is_inside,
            rule: TrialMembershipRule::HullSingleFit,
        }))
    }
}

/// Return whether a separation proof shows that a hull trial keeps exactly the rows labeled inside.
///
/// `kept` holds the rows labeled inside and `removed` the other rows, both in the fit coordinates, with 1 to 3 columns.
/// `scale` is the bound `E` on the distance between two domain points in those coordinates.
/// `trial_rows` bounds the row count `N` of the trial fits. The policy limits the facets of the one fit below.
/// The function fits the facets of the kept rows once. It uses each unit facet normal, turned away from the
/// mean of the kept rows, as a separating direction. It returns true when the mean lies far enough inside every
/// support plane, and every removed row lies beyond one support plane by more than a rounding band.
/// It returns false in every other case, also when the fit of the kept rows fails or is inconsistent.
///
/// This guarded trial membership uses the thresholds below.
/// One coordinate uses the extreme rows. Two and three coordinates use the native incremental facets
/// (`build_facets`) in the box of the kept rows. The closed-boundary check
/// (`validate_hull`) then rejects an inconsistent boundary. Each normal comes from the facet vertices
/// in the fit coordinates.
///
/// Notation, all in the fit coordinates: `K` holds the kept rows, `P` is their exact hull, and `c` is their mean.
/// For a unit facet normal `n` of `P`, the support value `h(n)` is the largest `(k - c) · n` over `K`.
/// The inradius `R` is the smallest `h(n)`, so the ball of radius `R` around `c` lies in `P`.
/// The radius `D` is the largest distance from `c` to a kept row. The gap of a removed row `r` is the largest
/// `(r - c) · n - h(n)`, and the distance from `r` to `P` is at least this gap. A support plane holds every
/// kept row whatever the accuracy of its normal, so a positive gap always proves that the row lies outside `P`.
///
/// Assumption: the membership of a hull fit of a row set `Q` lies within the exact facets of the hull of `Q`,
/// each moved outward by at most `T = 1024 * eps * E`. `T` holds the automatic classification allowance
/// (about `10 * eps * E`), the rounding of the coordinate differences, and the rounding of the facet normals
/// over the distance `E`. Hull fitting gives no certified bound, so this is a numerical allowance, not a proof.
///
/// Proof. The guard requires `R >= T`, `R > 2 * N^1.5 * eps * E`, and a gap above `4 * T * D / R` for every removed row.
/// 1. Moving each facet of a hull outward by `T` scales the hull around `c` by at most `1 + T / R`, because each
///    facet lies at distance `h >= R` from `c`. A point of the moved hull therefore lies within `T * D / R` of the hull.
/// 2. The trial first fits `K`. It keeps an earlier inside row only when that fit accepts it,
///    so by step 1 such a row lies within `T * D / R` of `P`.
/// 3. The trial then fits `Q`, the union of `K` and those rows. A member of that fit lies within
///    `2 * T * D / R` of the hull of `Q`, and within `3 * T * D / R` of `P`.
/// 4. A removed row lies farther than `4 * T * D / R` from `P`, so it is not a member.
///    The margin from 3 to 4 holds the rounding of the gap.
/// 5. A removed row differs from every kept row, because its gap is positive. The merge of repeated rows therefore
///    keeps every kept row inside. Each one is a member, because each classification plane lies at or beyond
///    the outermost fitted row.
/// 6. Each direction gives `K` a width of at least `2 * R`, so the smallest singular value of the row differences
///    is at least `R`. The rank test allows at most `N^1.5 * eps * E`, so both trial fits pass it.
///
/// Limits: a removed row within the band, a thin hull, or more than three coordinates gives false,
/// and the next rule runs. Step 6 excludes the rank error. The native fit can still fail its construction
/// tolerance or its consistency check for a sliver facet. With the guard, that failure is not recorded
/// for a proposal that is not selected.
fn removed_rows_leave_kept_hull(
    kept: ArrayView2<'_, f64>,
    removed: ArrayView2<'_, f64>,
    scale: f64,
    trial_rows: usize,
    policy: &GeometryWorkPolicy,
) -> bool {
    let dimension = kept.ncols();
    if kept.nrows() <= dimension {
        return false;
    }
    // Each facet is given by its vertex rows in `kept`. Its normal follows from them.
    let facets: Vec<Vec<usize>> = if dimension == 1 {
        let column = kept.column(0);
        let mut lowest = 0;
        let mut highest = 0;
        for (i, value) in column.iter().enumerate() {
            if *value < column[lowest] {
                lowest = i;
            }
            if *value > column[highest] {
                highest = i;
            }
        }
        vec![vec![lowest], vec![highest]]
    } else {
        // The incremental construction uses tolerances relative to the box of its points, as in a hull fit.
        let mut lower = Array1::from_elem(dimension, f64::INFINITY);
        let mut upper = Array1::from_elem(dimension, f64::NEG_INFINITY);
        for row in kept.rows() {
            for j in 0..dimension {
                lower[j] = lower[j].min(row[j]);
                upper[j] = upper[j].max(row[j]);
            }
        }
        let spans = &upper - &lower;
        if spans.iter().any(|span| !(span.is_finite() && *span > 0.0)) {
            return false;
        }
        let scaled =
            Array2::from_shape_fn(kept.dim(), |(i, j)| (kept[[i, j]] - lower[j]) / spans[j]);
        let tolerance = 128.0 * f64::EPSILON * (dimension as f64).powf(1.5);
        let Ok((facets, _)) = super::build_facets(scaled.view(), tolerance, policy) else {
            // Rows without a hull and other fit failures belong to the next rule.
            return false;
        };
        if super::validate_hull(scaled.view(), &facets, tolerance).is_err() {
            return false;
        }
        facets.into_iter().map(|facet| facet.vertices).collect()
    };
    let mut normals = Array2::zeros((facets.len(), dimension));
    for (f, vertices) in facets.iter().enumerate() {
        let first = kept.row(vertices[0]);
        match dimension {
            1 => normals[[f, 0]] = if f == 0 { -1.0 } else { 1.0 },
            2 => {
                let edge = &kept.row(vertices[1]) - &first;
                normals[[f, 0]] = edge[1];
                normals[[f, 1]] = -edge[0];
            }
            _ => {
                let a = &kept.row(vertices[1]) - &first;
                let b = &kept.row(vertices[2]) - &first;
                normals[[f, 0]] = a[1] * b[2] - a[2] * b[1];
                normals[[f, 1]] = a[2] * b[0] - a[0] * b[2];
                normals[[f, 2]] = a[0] * b[1] - a[1] * b[0];
            }
        }
        let length = normals
            .row(f)
            .iter()
            .fold(0.0_f64, |norm, value| norm.hypot(*value));
        if !(length.is_finite() && length > 0.0) {
            return false;
        }
        normals.row_mut(f).mapv_inplace(|value| value / length);
    }
    let center = kept.sum_axis(Axis(0)) / kept.nrows() as f64;
    // The projection loops over the coordinates in a fixed order, so its rounding does not depend on the caller.
    let projection = |normals: &Array2<f64>, point: ArrayView1<'_, f64>, f: usize| {
        (0..dimension).fold(0.0, |total, j| {
            total + (point[j] - center[j]) * normals[[f, j]]
        })
    };
    // Turn each normal away from the mean of the kept rows.
    for (f, vertices) in facets.iter().enumerate() {
        if projection(&normals, kept.row(vertices[0]), f) < 0.0 {
            normals.row_mut(f).mapv_inplace(|value| -value);
        }
    }
    let support: Vec<f64> = (0..facets.len())
        .map(|f| {
            kept.rows()
                .into_iter()
                .fold(f64::NEG_INFINITY, |largest, row| {
                    largest.max(projection(&normals, row, f))
                })
        })
        .collect();
    let inradius = support.iter().copied().fold(f64::INFINITY, f64::min);
    let radius = kept.rows().into_iter().fold(0.0_f64, |largest, row| {
        let distance = (0..dimension).fold(0.0_f64, |norm, j| norm.hypot(row[j] - center[j]));
        largest.max(distance)
    });
    let plane_allowance = 1024.0 * f64::EPSILON * scale;
    if inradius < plane_allowance
        || inradius <= 2.0 * (trial_rows as f64).powf(1.5) * f64::EPSILON * scale
    {
        return false;
    }
    // The ratio comes first, so a tiny domain cannot underflow the band to zero.
    let band = 4.0 * plane_allowance * (radius / inradius);
    if !(band > 0.0 && band.is_finite()) {
        return false;
    }
    removed.rows().into_iter().all(|row| {
        let gap = (0..facets.len()).fold(f64::NEG_INFINITY, |largest, f| {
            largest.max(projection(&normals, row, f) - support[f])
        });
        gap > band
    })
}
