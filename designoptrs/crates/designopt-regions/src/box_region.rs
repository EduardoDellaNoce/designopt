//! Inclusive axis-aligned candidate geometry with retained evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::base::{
    box_labels, checked_volume, classify_box, equal_rows, evidence_box, merge_labeled_rows,
    merge_sorted_labeled_rows, unavailable, validate_contained, validate_domain, validate_points,
};
use crate::{
    CandidateRegion, GeometryStatus, GeometryWorkPolicy, RegionClassification, RegionDefinition,
    RegionError, RegionResult,
};
use designopt_core::DesignBox;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use serde::Serialize;

/// Evidence options of a bounding-box region. Planar, corner, and hull regions keep their evidence options
/// in `PlanarRegionOptions`, `CornerRegionOptions`, and `HullRegionOptions`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct BoxRegionOptions {
    /// Keep only the evidence rows that define the box record after a full update. Default false keeps every row.
    ///
    /// Behavior. False: a full update (`Region::apply_trimming` or `Region::apply_trimmings`, also through their
    /// trial forms with `trial` false) keeps every merged row, so the evidence grows by the new rows of each
    /// update. True: after the box of a full update is fitted, the evidence keeps only the first inside row at
    /// the smallest and the largest value of each coordinate, which give the box faces, and the shape rows,
    /// which are the nearest supports on both sides of each face. That is at most `6 * d` rows for `d`
    /// coordinates. The rows keep their sorted order and their labels. The box, its membership, its measure,
    /// and its shape rows of that update stay the same. The option acts on full updates only: `fit` and
    /// `with_evidence` replace the evidence, growth adds the two grown corners, and a trial keeps no evidence.
    ///
    /// Theory. The box of a mixed-label update is the box of its new inside rows: the earlier inside rows are
    /// first restricted to that box, so they cannot move a face. The box of an all-inside update is the box of
    /// the earlier face rows and the new rows, and the option keeps those face rows. The earlier rows that the
    /// option drops can therefore matter only when a new row repeats a kept face row with an outside label:
    /// then the next earlier row at that face can be gone.
    ///
    /// Tradeoff (solution quality). The cost of a full update no longer grows with the iteration count: the merge,
    /// the box fit, and the shape search see about `6 * d` earlier rows instead of all earlier rows. In the repeated-row
    /// case above, a later box can be smaller, or a later update can report `Degenerate` geometry where the full
    /// evidence still holds an inside row. The stored diagnostics change: `definition`, `active_design`, and the
    /// evidence rows that seed hit-and-run sampling hold fewer rows.
    pub keep_defining_rows_only: bool,
}

/// An inclusive candidate box inside a positive-width outer domain.
/// Stored labels describe evidence; coordinate extrema of selected rows define fitted membership.
#[derive(Debug, Clone, Serialize)]
pub struct BoundingBoxRegion {
    bounds: DesignBox,
    candidate: DesignBox,
    definition: Option<RegionDefinition>,
    options: BoxRegionOptions,
    // An evidence-free trial has fitted geometry. A new domain has no fit to seed an update.
    #[serde(skip)]
    has_fitted_box: bool,
    /// True when the evidence rows are sorted by `compare_rows` without equal rows, as a full update leaves them.
    /// The next full update then sorts only its new rows and merges the two sorted lists in one pass.
    #[serde(skip)]
    evidence_is_sorted: bool,
}

impl BoundingBoxRegion {
    /// Use the complete positive-width domain as candidate geometry, without evidence.
    pub fn new(bounds: DesignBox) -> RegionResult<Self> {
        validate_domain(&bounds)?;
        Ok(Self {
            candidate: bounds.clone(),
            bounds,
            definition: None,
            options: BoxRegionOptions::default(),
            has_fitted_box: false,
            evidence_is_sorted: false,
        })
    }

    /// Return the evidence options without copying them.
    pub fn options(&self) -> &BoxRegionOptions {
        &self.options
    }

    /// Replace the evidence options. The box and its current evidence stay the same.
    /// The options act at the next full update (see `BoxRegionOptions`).
    pub fn with_options(mut self, options: BoxRegionOptions) -> Self {
        self.options = options;
        self
    }

    /// Initialize an inclusive candidate box contained in `bounds`. Fixed seed coordinates are valid.
    pub fn from_box(bounds: DesignBox, candidate: DesignBox) -> RegionResult<Self> {
        validate_contained(&bounds, &candidate)?;
        let evidence = candidate.as_array();
        Self {
            bounds,
            candidate,
            definition: None,
            options: BoxRegionOptions::default(),
            has_fitted_box: true,
            evidence_is_sorted: false,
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
            options: BoxRegionOptions::default(),
            has_fitted_box: true,
            evidence_is_sorted: false,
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
        self.evidence_is_sorted = false;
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
    /// It performs no scored classification or provider calls.
    pub fn trial_membership(
        &self,
        samples: ArrayView2<'_, f64>,
        retained: ArrayView1<'_, bool>,
    ) -> RegionResult<Option<Array1<bool>>> {
        self.mixed_trial_box(samples, retained)?
            .map(|candidate| candidate.contains(samples).map_err(RegionError::from))
            .transpose()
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
                options: self.options.clone(),
                has_fitted_box: true,
                evidence_is_sorted: false,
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
            let definition = box_definition(points, labels, &candidate)?;
            Some(if self.options.keep_defining_rows_only {
                defining_rows(definition)?
            } else {
                definition
            })
        };
        // The merged rows are sorted and unique, so a later full update can merge into them.
        // A selection of those rows in their order keeps this property.
        let evidence_is_sorted = definition.is_some();
        Ok(Self {
            bounds: self.bounds.clone(),
            candidate,
            definition,
            options: self.options.clone(),
            has_fitted_box: true,
            evidence_is_sorted,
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
        // Equal coordinates include either sign of zero. The latest row supplies the label and the coordinate bits.
        // Evidence of a full update is sorted and unique already, so only the new rows need a sort.
        if self.evidence_is_sorted && self.definition.is_some() {
            merge_sorted_labeled_rows(prior.view(), prior_labels.view(), samples, retained)
        } else {
            merge_labeled_rows(prior.view(), prior_labels.view(), samples, retained)
        }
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

/// Return a box evidence record reduced to the rows that define the box record (`keep_defining_rows_only`).
///
/// Input: the record of `box_definition` for a fitted box, with at least one inside row. Output: a record with
/// the kept rows in their stored order, with their labels and their shape flags. A row is kept when it is a
/// shape row or the first inside row at the smallest or the largest value of a coordinate. The first rows at
/// these extrema give the faces of the box, because `evidence_box` takes the extrema of the inside rows.
/// The nearest support on each side of a face is a kept row, and the selection keeps the row order, so a shape
/// search of the kept rows marks the same rows.
fn defining_rows(definition: RegionDefinition) -> RegionResult<RegionDefinition> {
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
    let rows: Vec<usize> = (0..samples.nrows()).filter(|&i| keep[i]).collect();
    RegionDefinition::new(
        samples.select(Axis(0), &rows),
        inside.select(Axis(0), &rows),
    )?
    .with_shape_mask(definition.is_shape().select(Axis(0), &rows))
}

impl CandidateRegion for BoundingBoxRegion {
    fn membership_box(&self) -> Option<&DesignBox> {
        Some(&self.candidate)
    }
    fn is_dynamic(&self) -> bool {
        false
    }
    /// A box is exactly its inclusive membership box, so it needs no half-space.
    fn membership_half_spaces(&self) -> Option<Vec<crate::MembershipHalfSpace>> {
        Some(Vec::new())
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
        classify_box(&self.candidate, samples)
    }
    /// Return the box labels of `classify` from coordinate comparisons only, without the face scores.
    fn inside_labels(&self, samples: ArrayView2<'_, f64>) -> RegionResult<Array1<bool>> {
        box_labels(&self.candidate, samples)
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
            options: self.options.clone(),
            has_fitted_box: self.has_fitted_box,
            evidence_is_sorted: false,
        })
    }
}
