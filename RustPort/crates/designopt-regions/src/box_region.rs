//! Inclusive axis-aligned candidate geometry with retained evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::base::{
    checked_volume, classify_box, evidence_box, unavailable, validate_contained, validate_domain,
    validate_points,
};
use crate::{
    CandidateRegion, GeometryStatus, GeometryWorkPolicy, RegionClassification, RegionDefinition,
    RegionError, RegionResult,
};
use designopt_core::DesignBox;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use serde::Serialize;
use std::cmp::Ordering;

/// An inclusive candidate box inside a positive-width outer domain.
/// Stored labels describe evidence; coordinate extrema of selected rows define fitted membership.
#[derive(Debug, Clone, Serialize)]
pub struct BoundingBoxRegion {
    bounds: DesignBox,
    candidate: DesignBox,
    definition: Option<RegionDefinition>,
    // An evidence-free trial has fitted geometry. A new domain has no fit to seed an update.
    #[serde(skip)]
    has_fitted_box: bool,
}

impl BoundingBoxRegion {
    /// Use the complete positive-width domain as candidate geometry, without evidence.
    pub fn new(bounds: DesignBox) -> RegionResult<Self> {
        validate_domain(&bounds)?;
        Ok(Self {
            candidate: bounds.clone(),
            bounds,
            definition: None,
            has_fitted_box: false,
        })
    }

    /// Initialize an inclusive candidate box contained in `bounds`. Fixed seed coordinates are valid.
    pub fn from_box(bounds: DesignBox, candidate: DesignBox) -> RegionResult<Self> {
        validate_contained(&bounds, &candidate)?;
        let evidence = candidate.as_array();
        Self {
            bounds,
            candidate,
            definition: None,
            has_fitted_box: true,
        }
        .with_evidence(evidence.view())
    }

    /// Fit the tight box of rows labeled inside and retain all finite sample evidence.
    /// Require finite aligned rows, at least one inside row, and inside rows within `bounds`.
    /// This is a new fit. It neither merges nor deduplicates supplied evidence.
    /// Shape rows are the nearest projected supports on each side of each fitted face.
    pub fn fit(
        bounds: DesignBox,
        samples: ArrayView2<'_, f64>,
        inside: ArrayView1<'_, bool>,
    ) -> RegionResult<Self> {
        validate_domain(&bounds)?;
        let candidate = evidence_box(&bounds, samples, inside)?;
        let definition = box_definition(samples.to_owned(), inside.to_owned(), &candidate)?;
        Ok(Self {
            bounds,
            candidate,
            definition: Some(definition),
            has_fitted_box: true,
        })
    }

    /// Return the actual inclusive membership box without copying it.
    pub fn membership_box(&self) -> Option<&DesignBox> {
        Some(&self.candidate)
    }

    /// Replace retained evidence with finite rows labeled by current inclusive box membership.
    /// Preserve the candidate geometry. This refresh does not merge, deduplicate, or refit rows.
    /// Membership uses coordinate comparisons only. Unused violation scores cannot fail the refresh.
    pub fn with_evidence(mut self, samples: ArrayView2<'_, f64>) -> RegionResult<Self> {
        validate_points(samples, self.bounds.dimension())?;
        let labels = self.candidate.contains(samples)?;
        self.definition = Some(box_definition(samples.to_owned(), labels, &self.candidate)?);
        Ok(self)
    }

    /// Return exact trial membership for a provable mixed-label update, otherwise `None`.
    ///
    /// `samples` contains finite local rows. `retained` supplies one inside label per row.
    /// A returned Boolean vector has one entry per supplied row. Membership includes the faces.
    /// Nonmixed labels and conflicting duplicate face rows return `None` for a full-update fallback.
    /// Invalid dimensions, nonfinite coordinates, or mixed inside rows outside the domain return errors.
    ///
    /// A mixed update restricts old inside evidence to the fresh inside box.
    /// Old rows therefore cannot extend its faces. New inside rows attain those faces unless
    /// an outside duplicate overrides a face row. The shortcut conservatively rejects every such conflict.
    /// Coordinate equality treats negative and positive zero as the same point.
    ///
    /// This method performs one membership-only pass over the supplied rows when it returns `Some`.
    /// It performs no scored classification or provider calls. Admit those rows before calling it.
    pub fn trial_membership(
        &self,
        samples: ArrayView2<'_, f64>,
        retained: ArrayView1<'_, bool>,
    ) -> RegionResult<Option<Array1<bool>>> {
        self.mixed_trial_box(samples, retained)?
            .map(|candidate| candidate.contains(samples).map_err(RegionError::from))
            .transpose()
    }

    /// Return the exact optional membership-row cost without running a membership pass.
    /// Inputs and fallback conditions equal `trial_membership`. No provider or score is queried.
    pub(crate) fn trial_membership_rows(
        &self,
        samples: ArrayView2<'_, f64>,
        retained: ArrayView1<'_, bool>,
    ) -> RegionResult<Option<usize>> {
        Ok(self
            .mixed_trial_box(samples, retained)?
            .map(|_| samples.nrows()))
    }

    /// Return actual old-evidence membership rows for one labeled update, before admission.
    /// Finite aligned inputs are required. Pure fit and duplicate checks perform no membership pass.
    /// A cheap trial costs zero rows. A mixed full merge tests every prior row once.
    pub(crate) fn trimming_classification_rows(
        &self,
        samples: ArrayView2<'_, f64>,
        retained: ArrayView1<'_, bool>,
        trial: bool,
    ) -> RegionResult<usize> {
        validate_update(samples, retained, self.bounds.dimension())?;
        if trial
            && let Some(candidate) = self.mixed_trial_box(samples, retained)?
            && !has_zero_bound(&candidate)
        {
            return Ok(0);
        }
        if !mixed_labels(retained) {
            return Ok(0);
        }
        let rows = self.definition.as_ref().map_or_else(
            || if self.has_fitted_box { 2 } else { 0 },
            |definition| definition.samples().nrows(),
        );
        if self.definition.is_some() || self.has_fitted_box {
            // Check the same fresh fit that the merge uses, without testing prior membership yet.
            evidence_box(&self.bounds, samples, retained)?;
        }
        Ok(rows)
    }

    /// Merge finite labeled rows and refit. A trial returns the same box without an evidence record.
    /// New labels replace old labels at equal coordinates. Mixed labels first restrict prior inside rows.
    /// Nonmixed labels preserve prior inside labels except where a new duplicate replaces them.
    pub(crate) fn trimmed(
        &self,
        samples: ArrayView2<'_, f64>,
        retained: ArrayView1<'_, bool>,
        trial: bool,
    ) -> RegionResult<Self> {
        validate_update(samples, retained, self.bounds.dimension())?;
        if trial
            && let Some(candidate) = self.mixed_trial_box(samples, retained)?
            && !has_zero_bound(&candidate)
        {
            return Ok(Self {
                bounds: self.bounds.clone(),
                candidate,
                definition: None,
                has_fitted_box: true,
            });
        }
        let (points, labels) = self.merged_evidence(samples, retained)?;
        if !labels.iter().any(|inside| *inside) {
            return Err(unavailable(
                GeometryStatus::Degenerate,
                "box trimming needs inside sample evidence",
            ));
        }
        let candidate = evidence_box(&self.bounds, points.view(), labels.view())?;
        let definition = if trial {
            None
        } else {
            Some(box_definition(points, labels, &candidate)?)
        };
        Ok(Self {
            bounds: self.bounds.clone(),
            candidate,
            definition,
            has_fitted_box: true,
        })
    }

    /// Prepare the fresh mixed-label box when duplicate face labels cannot change its extent.
    /// Finite local rows and aligned labels are required. This preparation computes no membership mask.
    fn mixed_trial_box(
        &self,
        samples: ArrayView2<'_, f64>,
        retained: ArrayView1<'_, bool>,
    ) -> RegionResult<Option<DesignBox>> {
        validate_update(samples, retained, self.bounds.dimension())?;
        if !mixed_labels(retained) {
            return Ok(None);
        }
        let candidate = evidence_box(&self.bounds, samples, retained)?;
        for (index, row) in samples.rows().into_iter().enumerate() {
            if retained[index]
                || !(0..row.len())
                    .any(|j| row[j] == candidate.lower()[j] || row[j] == candidate.upper()[j])
            {
                continue;
            }
            // A row outside the fresh box cannot equal any of its inside evidence rows.
            if !(0..row.len())
                .all(|j| candidate.lower()[j] <= row[j] && row[j] <= candidate.upper()[j])
            {
                continue;
            }
            // A conflicting outside row can delete a face support in the last-label-wins merge.
            // Reject even earlier outside duplicates. That conservative fallback changes only cost.
            if samples
                .rows()
                .into_iter()
                .enumerate()
                .any(|(other, inside)| retained[other] && equal_rows(row, inside))
            {
                return Ok(None);
            }
        }
        Ok(Some(candidate))
    }

    /// Return sorted unique merged evidence and its last labels for finite aligned update rows.
    /// Mixed updates test prior rows once against the fresh inside box. Other updates keep prior labels.
    fn merged_evidence(
        &self,
        samples: ArrayView2<'_, f64>,
        retained: ArrayView1<'_, bool>,
    ) -> RegionResult<(Array2<f64>, Array1<bool>)> {
        let (prior, mut prior_labels) = if let Some(definition) = &self.definition {
            (definition.samples().clone(), definition.is_inside().clone())
        } else if self.has_fitted_box {
            // Evidence-free trials still have fitted geometry. Its two corners seed a later full update.
            (self.candidate.as_array(), Array1::from_elem(2, true))
        } else {
            (
                Array2::zeros((0, self.bounds.dimension())),
                Array1::from_elem(0, false),
            )
        };
        if mixed_labels(retained) && (self.definition.is_some() || self.has_fitted_box) {
            let fresh = evidence_box(&self.bounds, samples, retained)?;
            if prior.nrows() > 0 {
                let contained = fresh.contains(prior.view())?;
                for (label, inside) in prior_labels.iter_mut().zip(contained) {
                    *label &= inside;
                }
            }
        }
        let row_count = prior
            .nrows()
            .checked_add(samples.nrows())
            .ok_or_else(|| RegionError::InvalidInput("box evidence row count overflowed".into()))?;
        let mut points = Array2::zeros((row_count, self.bounds.dimension()));
        let mut labels = Array1::from_elem(row_count, false);
        for (index, row) in prior.rows().into_iter().chain(samples.rows()).enumerate() {
            points.row_mut(index).assign(&row);
            labels[index] = if index < prior.nrows() {
                prior_labels[index]
            } else {
                retained[index - prior.nrows()]
            };
        }
        let mut order: Vec<usize> = (0..row_count).collect();
        // Stable numeric sorting groups equal coordinates, including either sign of zero.
        // Replacing the group index selects the last label and the last row's coordinate bits.
        order.sort_by(|&first, &second| compare_rows(points.row(first), points.row(second)));
        let mut unique: Vec<usize> = Vec::new();
        for index in order {
            if let Some(last) = unique.last_mut()
                && equal_rows(points.row(*last), points.row(index))
            {
                *last = index;
            } else {
                unique.push(index);
            }
        }
        Ok((
            points.select(Axis(0), &unique),
            labels.select(Axis(0), &unique),
        ))
    }
}

/// Require finite local sample rows and one retained label per row. Return no transformed data.
fn validate_update(
    samples: ArrayView2<'_, f64>,
    retained: ArrayView1<'_, bool>,
    dimension: usize,
) -> RegionResult<()> {
    validate_points(samples, dimension)?;
    if retained.len() != samples.nrows() {
        return Err(RegionError::InvalidInput(
            "retained labels must match sample rows".into(),
        ));
    }
    Ok(())
}

/// Return whether finite row labels contain both an inside label and an outside label.
fn mixed_labels(retained: ArrayView1<'_, bool>) -> bool {
    retained.iter().any(|inside| *inside) && retained.iter().any(|inside| !*inside)
}

/// Return whether any finite box bound is either sign of zero.
/// A full evidence merge can reorder tied zero extrema, so trial objects refit those bounds in full.
fn has_zero_bound(candidate: &DesignBox) -> bool {
    candidate
        .lower()
        .iter()
        .chain(candidate.upper())
        .any(|value| *value == 0.0)
}

/// Return coordinate equality for equally sized finite rows. Signed zeros compare equal.
fn equal_rows(first: ArrayView1<'_, f64>, second: ArrayView1<'_, f64>) -> bool {
    first
        .iter()
        .zip(second)
        .all(|(&left, &right)| left == right)
}

/// Order equally sized finite rows lexicographically. Signed zeros remain tied.
fn compare_rows(first: ArrayView1<'_, f64>, second: ArrayView1<'_, f64>) -> Ordering {
    for (&left, &right) in first.iter().zip(second) {
        let order = left.partial_cmp(&right).expect("box evidence is finite");
        if order != Ordering::Equal {
            return order;
        }
    }
    Ordering::Equal
}

/// Build retained finite box evidence with supplied labels and nearest projected face-support rows.
/// Membership labels remain unchanged. The first row wins each exact face-distance tie.
fn box_definition(
    samples: Array2<f64>,
    inside: Array1<bool>,
    candidate: &DesignBox,
) -> RegionResult<RegionDefinition> {
    let mut shape = Array1::from_elem(samples.nrows(), false);
    for dimension in 0..candidate.dimension() {
        for lower_face in [true, false] {
            let mut nearest: [Option<(usize, f64)>; 2] = [None, None];
            for (index, row) in samples.rows().into_iter().enumerate() {
                if !(0..candidate.dimension()).all(|other| {
                    other == dimension
                        || (candidate.lower()[other] <= row[other]
                            && row[other] <= candidate.upper()[other])
                }) {
                    continue;
                }
                let distance = if lower_face {
                    row[dimension] - candidate.lower()[dimension]
                } else {
                    candidate.upper()[dimension] - row[dimension]
                };
                let side = usize::from(distance >= 0.0);
                let magnitude = distance.abs();
                if nearest[side].is_none_or(|(_, current)| magnitude < current) {
                    nearest[side] = Some((index, magnitude));
                }
            }
            for (index, _) in nearest.into_iter().flatten() {
                shape[index] = true;
            }
        }
    }
    RegionDefinition::new(samples, inside)?.with_shape_mask(shape)
}

impl CandidateRegion for BoundingBoxRegion {
    fn membership_box(&self) -> Option<&DesignBox> {
        Some(&self.candidate)
    }
    fn is_dynamic(&self) -> bool {
        false
    }
    fn bounds(&self) -> &DesignBox {
        &self.bounds
    }
    fn sampling_box(&self) -> &DesignBox {
        &self.candidate
    }
    fn definition(&self) -> Option<&RegionDefinition> {
        self.definition.as_ref()
    }
    fn classify(&self, samples: ArrayView2<'_, f64>) -> RegionResult<RegionClassification> {
        classify_box(&self.candidate, &self.bounds, samples)
    }
    fn exact_measure(&self, _policy: &GeometryWorkPolicy) -> RegionResult<Option<f64>> {
        Ok(Some(checked_volume(&self.candidate)?))
    }
    fn expanded(&self, rate: f64, _policy: &GeometryWorkPolicy) -> RegionResult<Self> {
        let candidate = self.candidate.grow(&self.bounds, rate)?;
        if rate == 0.0 {
            return Ok(self.clone());
        }
        let definition = if let Some(prior) = &self.definition {
            let mut evidence =
                Array2::zeros((prior.samples().nrows() + 2, self.bounds.dimension()));
            for (i, row) in prior.samples().rows().into_iter().enumerate() {
                evidence.row_mut(i).assign(&row);
            }
            evidence
                .row_mut(prior.samples().nrows())
                .assign(candidate.lower());
            evidence
                .row_mut(prior.samples().nrows() + 1)
                .assign(candidate.upper());
            let labels = candidate.contains(evidence.view())?;
            Some(box_definition(evidence, labels, &candidate)?)
        } else {
            None
        };
        Ok(Self {
            bounds: self.bounds.clone(),
            candidate,
            definition,
            has_fitted_box: self.has_fitted_box,
        })
    }
}
