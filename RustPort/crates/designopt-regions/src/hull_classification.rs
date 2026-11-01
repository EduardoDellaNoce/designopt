//! Pending hull boxes, local supporting planes, and explicit or inferred facet tolerances.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::ConvexHullRegion;
use crate::base::{merge_labeled_rows, unavailable, validate_domain, validate_points};
use crate::{
    CandidateRegion, GeometryStatus, GeometryWorkPolicy, RegionError, RegionResult,
    RegionScoringOptions,
};
use designopt_core::DesignBox;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use serde::Serialize;

/// Hull fit, membership, and growth choices. Fitting retains the native incremental hull algorithm.
#[derive(Debug, Clone, Default, Serialize)]
pub struct HullRegionOptions {
    /// Use domain-normalized fit coordinates when true. Default false uses physical coordinates.
    /// This selects the coordinates of the rank test, the facet projections, and an explicit tolerance.
    /// The rank test can reject strongly anisotropic physical evidence that normalized coordinates accept.
    pub normalize_variables: bool,
    /// Normalize radial growth directions by domain widths. Default false uses physical directions.
    pub normalize_growth_direction: bool,
    /// Nonnegative absolute facet tolerance. None infers local floating-point allowances.
    pub classification_tolerance: Option<f64>,
    /// Optional native deficit ranking policy and positive facet weights.
    pub scoring: RegionScoringOptions,
}

impl HullRegionOptions {
    /// Require a finite nonnegative explicit tolerance when supplied.
    pub fn validate(&self) -> RegionResult<()> {
        if self
            .classification_tolerance
            .is_some_and(|value| !value.is_finite() || value < 0.0)
        {
            return Err(RegionError::InvalidInput(
                "classification_tolerance must be finite and nonnegative".into(),
            ));
        }
        Ok(())
    }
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
            measure: 0.0,
            definition: None,
            fitted: false,
            initialized: false,
            options: HullRegionOptions::default(),
            classification_references: Array2::zeros((0, dimension)),
            classification_normals: Array2::zeros((0, dimension)),
            classification_offsets: Array1::zeros(0),
        })
    }
    /// Return the configured classification and growth choices.
    pub fn options(&self) -> &HullRegionOptions {
        &self.options
    }
    /// Replace validated choices and rebuild local planes from existing geometry, without classifying a query.
    pub fn with_options(mut self, options: HullRegionOptions) -> RegionResult<Self> {
        options.validate()?;
        self.options = options;
        if self.fitted {
            self.rebuild_classification()?;
        }
        Ok(self)
    }
    /// Fit inside evidence and apply explicit classification/growth choices to the resulting hull.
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
    /// Place every plane at the farther of its facet center and its outermost inside evidence projection.
    /// Fixed coordinate accumulation makes later batch sizes irrelevant to these placements.
    pub(super) fn rebuild_classification(&mut self) -> RegionResult<()> {
        let dimension = self.bounds.dimension();
        let widths = self.bounds.lengths();
        self.classification_references = Array2::zeros((self.facets.len(), dimension));
        self.classification_normals = Array2::zeros((self.facets.len(), dimension));
        self.classification_offsets = Array1::zeros(self.facets.len());
        for (index, facet) in self.facets.iter().enumerate() {
            // The reference point of each facet is its center, the mean of its vertices.
            let mut reference = Array1::zeros(dimension);
            for &vertex in &facet.vertices {
                reference += &(&self.vertices.row(vertex) / facet.vertices.len() as f64);
            }
            self.classification_references
                .row_mut(index)
                .assign(&reference);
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
    /// Return tolerance-adjusted facet deficits for finite matching-width query rows.
    /// Explicit tolerance bypasses all automatic allowance construction. None uses the stored tolerance or local allowances.
    /// Positive deficits reject a point. Pending box geometry has no facet matrix and returns an error.
    pub fn facet_deficits(
        &self,
        samples: ArrayView2<'_, f64>,
        tolerance: Option<f64>,
    ) -> RegionResult<Array2<f64>> {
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
        let widths = self.bounds.lengths();
        let mut extent = Array1::zeros(self.bounds.dimension());
        if tolerance.is_none() {
            for j in 0..extent.len() {
                let column = self.classification_references.column(j);
                extent[j] = column.iter().copied().fold(f64::NEG_INFINITY, f64::max)
                    - column.iter().copied().fold(f64::INFINITY, f64::min);
                if self.options.normalize_variables {
                    extent[j] /= widths[j];
                }
            }
        }
        let mut result = Array2::zeros((samples.nrows(), self.facets.len()));
        for (i, point) in samples.rows().into_iter().enumerate() {
            for facet in 0..self.facets.len() {
                let projection = self.local_projection(point, facet, widths.view())?;
                let allowance = if let Some(value) = tolerance {
                    value
                } else {
                    let mut magnitude = 0.0;
                    let mut span = 0.0;
                    for j in 0..point.len() {
                        let difference = point[j] - self.classification_references[[facet, j]];
                        let difference = if self.options.normalize_variables {
                            difference / widths[j]
                        } else {
                            difference
                        };
                        let normal = self.classification_normals[[facet, j]].abs();
                        magnitude += difference.abs() * normal;
                        span += extent[j] * normal;
                    }
                    let scale = magnitude.max(span).max(f64::MIN_POSITIVE);
                    let allowance = 10.0 * (scale.next_up() - scale);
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
                result[[i, facet]] = deficit;
            }
        }
        Ok(result)
    }
    /// Return prior labeled rows for a refit. A pending positive-width seed contributes its complete box corners.
    fn refit_prior(&self) -> RegionResult<(Array2<f64>, Array1<bool>)> {
        let mut rows: Vec<Vec<f64>> = Vec::new();
        let mut labels = Vec::new();
        if let Some(definition) = &self.definition {
            rows.extend(
                definition
                    .samples()
                    .rows()
                    .into_iter()
                    .map(|row| row.to_vec()),
            );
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
            rows.extend(corners.rows().into_iter().map(|row| row.to_vec()));
            labels.extend(std::iter::repeat_n(true, corners.nrows()));
        }
        Ok((
            Array2::from_shape_vec(
                (rows.len(), self.bounds.dimension()),
                rows.into_iter().flatten().collect(),
            )
            .map_err(|error| RegionError::InvalidInput(error.to_string()))?,
            Array1::from_vec(labels),
        ))
    }
    /// Return the membership of one mixed-label trial with one fit, or None when the shortcut does not apply.
    ///
    /// `samples` holds finite rows, and `retained` holds one label per row. The result has one label per row.
    /// None means that the labels are not mixed, a row lies outside the domain, or a prior inside row is missing from `samples`.
    /// A fit or classification failure remains an error.
    ///
    /// A full refit also fits the new inside rows to restrict prior inside rows, and then it fits the merged rows.
    /// When every prior inside row occurs in `samples`, the new labels replace all of them.
    /// The inside rows of the merged fit then depend only on `samples`, so one fit of those sorted unique rows gives the same hull.
    pub(crate) fn trial_membership(
        &self,
        samples: ArrayView2<'_, f64>,
        retained: ArrayView1<'_, bool>,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<Option<Array1<bool>>> {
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
        let (prior, prior_labels) = self.refit_prior()?;
        for (row, inside) in prior.rows().into_iter().zip(&prior_labels) {
            if *inside && !samples.rows().into_iter().any(|point| point == row) {
                return Ok(None);
            }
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
        Ok(Some(fitted.classify(samples)?.is_inside))
    }
    /// Merge new labeled evidence, restricting prior inside rows by a fresh hull only for mixed new labels.
    /// Latest labels win at duplicate points. Preserve pending seed corners until the first real fit.
    pub fn refit(
        &self,
        samples: ArrayView2<'_, f64>,
        retained: ArrayView1<'_, bool>,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<Self> {
        validate_points(samples, self.bounds.dimension())?;
        if samples.nrows() != retained.len() {
            return Err(RegionError::InvalidInput(
                "hull labels must match rows".into(),
            ));
        }
        let (prior, mut prior_labels) = self.refit_prior()?;
        if prior.nrows() > 0
            && retained.iter().any(|value| *value)
            && retained.iter().any(|value| !*value)
        {
            let fresh = Self::fit_with_options(
                self.bounds.clone(),
                samples,
                retained,
                policy,
                self.options.clone(),
            )?;
            let allowed = fresh.classify(prior.view())?.is_inside;
            for (i, value) in prior_labels.iter_mut().enumerate() {
                *value &= allowed[i];
            }
        }
        let (points, labels) =
            merge_labeled_rows(prior.view(), prior_labels.view(), samples, retained)?;
        Self::fit_with_options(
            self.bounds.clone(),
            points.view(),
            labels.view(),
            policy,
            self.options.clone(),
        )
    }
}
