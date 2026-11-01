//! Protect frozen component solution snapshots and metadata-only dynamic batch exports.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignBox;
use designopt_regions::{
    CandidateRegion, DynamicRegion, DynamicRegionProvider, DynamicRegionSnapshot, Region,
    RegionCapabilities, RegionClassification, RegionDescriptor, RegionRegistry,
    RegionRestorePolicy, RegionResult,
};
use designopt_sso::batch::component_solution_metadata;
use ndarray::{Array1, ArrayView2, array};

/// A query-only provider with fully owned semantic state. Clone deeply detaches its finite interval parameters.
#[derive(Clone)]
struct BatchIntervalProvider {
    lower: f64,
    upper: f64,
}

impl DynamicRegionProvider for BatchIntervalProvider {
    /// Deeply copy the finite scalar geometry. No mutable semantic state is shared with the retained provider.
    fn clone_box(&self) -> RegionResult<Box<dyn DynamicRegionProvider>> {
        Ok(Box::new(self.clone()))
    }
    /// Export finite proposal metadata, no membership certificate, and an explicit restoration dependency.
    fn config_snapshot(&self) -> RegionResult<DynamicRegionSnapshot> {
        let descriptor = RegionDescriptor::new(
            "batch-interval-provider",
            1,
            serde_json::json!({ "lower": self.lower, "upper": self.upper }),
        )?
        .with_restore_policy(RegionRestorePolicy::RequiresRegistry {
            key: "batch-interval-registry".into(),
            version: 1,
        })?;
        let proposal = DesignBox::new(array![0.0], array![1.0]).expect("finite fixture bounds");
        DynamicRegionSnapshot::new(
            descriptor,
            proposal.clone(),
            proposal,
            None,
            None,
            RegionCapabilities::default(),
        )?
        .with_complete_dependency_key(format!(
            "interval=[{},{}];external-dependencies=none",
            self.lower, self.upper
        ))
    }
    /// Classify finite one-dimensional rows against the provider's actual interval, including outside-proposal queries.
    fn classify(&mut self, samples: ArrayView2<'_, f64>) -> RegionResult<RegionClassification> {
        Ok(RegionClassification {
            is_inside: Array1::from_iter(
                samples
                    .column(0)
                    .iter()
                    .map(|value| *value >= self.lower && *value <= self.upper),
            ),
            score: Array1::from_iter(
                samples
                    .column(0)
                    .iter()
                    .map(|value| (self.lower - *value).max(*value - self.upper)),
            ),
        })
    }
}

/// Preserve frozen saved geometry while exporting registry-dependent data without inventing executable restoration.
#[test]
fn component_metadata_export_retains_frozen_dynamic_geometry_and_registry_dependencies()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut source = BatchIntervalProvider {
        lower: 0.0,
        upper: 1.0,
    };
    let dynamic = DynamicRegion::new(Box::new(source.clone()))?;
    let saved = vec![Region::Dynamic(dynamic.clone())];
    source.lower = 2.0;
    source.upper = 3.0;
    let updated = Region::Dynamic(DynamicRegion::new(Box::new(source))?);
    let points = array![[0.5], [2.5]];
    assert_eq!(
        saved[0].classify(points.view())?.is_inside,
        array![true, false]
    );
    assert_eq!(
        updated.classify(points.view())?.is_inside,
        array![false, true]
    );
    assert!(saved[0].membership_box().is_none());
    let metadata = component_solution_metadata(&saved)?;
    assert_eq!(metadata["executable_in_export"], false);
    assert_eq!(metadata["portable_restore"], false);
    let exported = serde_json::to_string(&metadata)?;
    assert!(exported.contains("batch-interval-registry"));
    assert!(exported.contains("batch-interval-provider"));
    assert_eq!(
        metadata["regions"]
            .as_array()
            .expect("region metadata list")
            .len(),
        1
    );
    let mut registry = RegionRegistry::new();
    assert!(registry.restore(&dynamic.export_metadata()).is_err());
    assert_eq!(
        saved[0].classify(points.view())?.is_inside,
        array![true, false]
    );
    Ok(())
}
