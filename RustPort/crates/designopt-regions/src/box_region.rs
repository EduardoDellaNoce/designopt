//! Inclusive axis-aligned candidate geometry with retained evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::base::{
    checked_volume, classify_box, evidence_box, validate_contained, validate_domain,
};
use crate::{
    CandidateRegion, GeometryWorkPolicy, RegionClassification, RegionDefinition, RegionResult,
};
use designopt_core::DesignBox;
use ndarray::{Array2, ArrayView1, ArrayView2};
use serde::Serialize;

/// An inclusive candidate box inside a positive-width outer domain.
/// Stored labels describe evidence; coordinate extrema of selected rows define fitted membership.
#[derive(Debug, Clone, Serialize)]
pub struct BoundingBoxRegion {
    bounds: DesignBox,
    candidate: DesignBox,
    definition: Option<RegionDefinition>,
}

impl BoundingBoxRegion {
    /// Use the complete positive-width domain as candidate geometry, without evidence.
    pub fn new(bounds: DesignBox) -> RegionResult<Self> {
        validate_domain(&bounds)?;
        Ok(Self {
            candidate: bounds.clone(),
            bounds,
            definition: None,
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
        }
        .with_evidence(evidence.view())
    }

    /// Fit the tight box of rows labeled inside and retain all finite sample evidence.
    /// Require aligned labels, at least one inside row, and inside rows within `bounds`.
    pub fn fit(
        bounds: DesignBox,
        samples: ArrayView2<'_, f64>,
        inside: ArrayView1<'_, bool>,
    ) -> RegionResult<Self> {
        validate_domain(&bounds)?;
        let candidate = evidence_box(&bounds, samples, inside)?;
        Ok(Self {
            bounds,
            candidate,
            definition: Some(RegionDefinition::new(
                samples.to_owned(),
                inside.to_owned(),
            )?),
        })
    }

    /// Return the actual inclusive membership box without copying it.
    pub fn membership_box(&self) -> Option<&DesignBox> {
        Some(&self.candidate)
    }

    /// Attach finite evidence labeled by current box membership. Preserve the actual candidate geometry.
    pub fn with_evidence(mut self, samples: ArrayView2<'_, f64>) -> RegionResult<Self> {
        let labels = self.classify(samples)?.is_inside;
        self.definition = Some(RegionDefinition::new(samples.to_owned(), labels)?);
        Ok(self)
    }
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
            Some(RegionDefinition::new(evidence, labels)?)
        } else {
            None
        };
        Ok(Self {
            bounds: self.bounds.clone(),
            candidate,
            definition,
        })
    }
}
