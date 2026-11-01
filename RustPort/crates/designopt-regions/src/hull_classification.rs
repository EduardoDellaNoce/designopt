//! Pending hull boxes, local supporting planes, and explicit or inferred facet tolerances.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{ConvexHullRegion, HullFacet};
use crate::base::{unavailable, validate_domain, validate_points};
use crate::{
    CandidateRegion, GeometryStatus, GeometryWorkPolicy, RegionError, RegionResult,
    RegionScoringOptions,
};
use designopt_core::DesignBox;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use serde::Serialize;

/// Hull membership and growth choices. Fitting retains the native incremental hull algorithm.
#[derive(Debug, Clone, Default, Serialize)]
pub struct HullRegionOptions {
    /// Fit/classification projection units use domain scales when true. Default false uses unit physical normals.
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
    /// Place every plane at the farther of its original position and its outermost inside evidence projection.
    /// Fixed coordinate accumulation makes later batch sizes irrelevant to these placements.
    pub(super) fn rebuild_classification(&mut self) -> RegionResult<()> {
        let dimension = self.bounds.dimension();
        let widths = self.bounds.lengths();
        self.classification_references = Array2::zeros((self.facets.len(), dimension));
        self.classification_normals = Array2::zeros((self.facets.len(), dimension));
        self.classification_offsets = Array1::zeros(self.facets.len());
        for (index, facet) in self.facets.iter().enumerate() {
            let reference = self.vertices.row(facet.vertices[0]);
            self.classification_references
                .row_mut(index)
                .assign(&reference);
            let mut normal = facet.normal.clone();
            let mut scale = 1.0;
            if !self.options.normalize_variables {
                normal /= &widths;
                scale = normal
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
            let stored = (facet.offset
                - facet.normal.dot(&self.unit_vertices.row(facet.vertices[0])))
                / scale;
            let mut offset = stored.max(0.0);
            if let Some(definition) = &self.definition {
                for (row, inside) in definition
                    .samples()
                    .rows()
                    .into_iter()
                    .zip(definition.is_inside())
                {
                    if *inside {
                        offset = offset.max(self.local_projection(row, index)?);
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
    fn local_projection(&self, point: ArrayView1<'_, f64>, facet: usize) -> RegionResult<f64> {
        let widths = self.bounds.lengths();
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
                let column = self.vertices.column(j);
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
                let projection = self.local_projection(point, facet)?;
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
    /// Convert an explicit classifier tolerance to the stored domain-unit plane units for bounded chord sampling.
    /// Inferred tolerances use nominal chord endpoints; returned samples still pass the classifier.
    pub fn facet_unit_tolerance(&self, facet: &HullFacet) -> f64 {
        self.options.classification_tolerance.map_or(0.0, |value| {
            if self.options.normalize_variables {
                value
            } else {
                value
                    * facet
                        .normal
                        .iter()
                        .zip(self.bounds.lengths())
                        .fold(0.0_f64, |norm, (normal, width)| norm.hypot(normal / width))
            }
        })
    }
    /// Return prior labeled rows for a refit. A pending positive-width seed contributes its complete box corners.
    fn refit_prior(
        &self,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<(Array2<f64>, Array1<bool>)> {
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
            let corners = crate::box_corners(&self.envelope, policy)?;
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
    /// Return exact prior-evidence rows classified by a mixed-label refit. Pure preparation never calls a provider.
    pub fn refit_classification_rows(
        &self,
        retained: ArrayView1<'_, bool>,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<usize> {
        let mixed = retained.iter().any(|value| *value) && retained.iter().any(|value| !*value);
        let prior = self.refit_prior(policy)?;
        Ok(if mixed { prior.0.nrows() } else { 0 })
    }

    /// Prove that one fresh native fit also has the final merged fit's exact inside-row order.
    /// Finite aligned rows and mixed labels are required. Every prior row must occur in the query.
    /// This stronger guard preserves failures of the full path's prior-evidence classification.
    /// Pending hulls, signed-zero ambiguities, missing prior rows, and changed inside order use the full path.
    pub(crate) fn has_exact_trial_fit(
        &self,
        samples: ArrayView2<'_, f64>,
        retained: ArrayView1<'_, bool>,
    ) -> RegionResult<bool> {
        validate_points(samples, self.bounds.dimension())?;
        if samples.nrows() != retained.len() {
            return Err(RegionError::InvalidInput(
                "hull labels must match rows".into(),
            ));
        }
        if !self.fitted
            || !retained.iter().any(|value| *value)
            || !retained.iter().any(|value| !*value)
        {
            return Ok(false);
        }
        let Some(prior) = &self.definition else {
            return Ok(false);
        };
        if samples
            .iter()
            .chain(prior.samples().iter())
            .any(|value| *value == 0.0 && value.is_sign_negative())
            || !self.bounds.contains(samples)?.iter().all(|inside| *inside)
            || prior
                .samples()
                .rows()
                .into_iter()
                .any(|row| !samples.rows().into_iter().any(|point| point == row))
        {
            return Ok(false);
        }
        // The full refit sorts with this exact stable order, then lets later duplicates replace earlier labels.
        let mut ordered: Vec<_> = samples
            .rows()
            .into_iter()
            .zip(retained)
            .map(|(row, label)| (row.to_vec(), *label))
            .collect();
        ordered.sort_by(|a, b| {
            a.0.iter()
                .zip(&b.0)
                .map(|(a, b)| a.total_cmp(b))
                .find(|order| !order.is_eq())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut unique: Vec<(Vec<f64>, bool)> = Vec::new();
        for row in ordered {
            if let Some(previous) = unique.last_mut()
                && previous.0 == row.0
            {
                previous.1 = row.1;
            } else {
                unique.push(row);
            }
        }
        let final_inside: Vec<_> = unique
            .iter()
            .filter(|(_, label)| *label)
            .map(|(row, _)| row)
            .collect();
        let fresh_inside: Vec<_> = samples
            .rows()
            .into_iter()
            .zip(retained)
            .filter(|(_, label)| **label)
            .map(|(row, _)| row.to_vec())
            .collect();
        Ok(final_inside.len() > self.bounds.dimension()
            && final_inside.len() == fresh_inside.len()
            && final_inside.iter().zip(&fresh_inside).all(|(a, b)| *a == b))
    }

    /// Fit and classify a proven trial once, using the caller's native geometry work policy.
    /// Return one exact final-trial label per supplied row, or None when the proof is unavailable.
    /// A fit or classification failure remains an error. Selected proposals still require the full refit.
    pub(crate) fn trial_membership(
        &self,
        samples: ArrayView2<'_, f64>,
        retained: ArrayView1<'_, bool>,
        policy: &GeometryWorkPolicy,
    ) -> RegionResult<Option<Array1<bool>>> {
        if !self.has_exact_trial_fit(samples, retained)? {
            return Ok(None);
        }
        let fitted = Self::fit_with_options(
            self.bounds.clone(),
            samples,
            retained,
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
        let (prior, mut prior_labels) = self.refit_prior(policy)?;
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
        let mut rows: Vec<(Vec<f64>, bool)> = prior
            .rows()
            .into_iter()
            .zip(prior_labels)
            .map(|(row, label)| (row.to_vec(), label))
            .chain(
                samples
                    .rows()
                    .into_iter()
                    .zip(retained)
                    .map(|(row, label)| (row.to_vec(), *label)),
            )
            .collect();
        rows.sort_by(|a, b| {
            a.0.iter()
                .zip(&b.0)
                .map(|(a, b)| a.total_cmp(b))
                .find(|order| !order.is_eq())
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut unique: Vec<(Vec<f64>, bool)> = Vec::new();
        for row in rows {
            if let Some(previous) = unique.last_mut()
                && previous.0 == row.0
            {
                previous.1 = row.1;
            } else {
                unique.push(row);
            }
        }
        let labels = Array1::from_iter(unique.iter().map(|row| row.1));
        let points = Array2::from_shape_vec(
            (unique.len(), self.bounds.dimension()),
            unique.into_iter().flat_map(|row| row.0).collect(),
        )
        .map_err(|error| RegionError::InvalidInput(error.to_string()))?;
        Self::fit_with_options(
            self.bounds.clone(),
            points.view(),
            labels.view(),
            policy,
            self.options.clone(),
        )
    }
}
