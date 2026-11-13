//! The opt-in witness redundancy rule removes unwitnessed older cuts without proof; the exact rule keeps them.
//!
//! Domain `[0, 1]^2` with the cuts `x >= 1/4` (older) and `y >= 1/4` (current update). Both bound the
//! region. The only evidence row `(0.1, 0.1)` projects onto each plane outside the other cut, so no
//! cut has a witness.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignBox;
use designopt_regions::*;
use ndarray::{Array1, array};

/// Return the domain, the two cuts, and the evidence of the module description.
fn two_bounding_cuts() -> (DesignBox, Vec<PlanarCut>, ndarray::Array2<f64>) {
    let domain = DesignBox::new(Array1::zeros(2), Array1::ones(2)).unwrap();
    let older = PlanarCut::new(array![0.25, 0.5], array![1.0, 0.0], Array1::ones(2)).unwrap();
    let current = PlanarCut::new(array![0.5, 0.25], array![0.0, 1.0], Array1::ones(2)).unwrap();
    (domain, vec![older, current], array![[0.1, 0.1]])
}

/// The witness rule drops an older cut that still bounds the region, and the exact rule keeps it.
/// It protects the default: only the opt-in rule may trade a proven region for fewer programs.
#[test]
fn witness_rule_drops_a_cut_that_still_bounds_the_region() {
    let (domain, cuts, evidence) = two_bounding_cuts();
    let (exact, _) = prune_planar_cuts(&cuts, &domain, 1e-6, true, &[]).unwrap();
    assert_eq!(exact, cuts);
    let (witness, proofs) =
        prune_planar_cuts_by_witness(&cuts, &domain, 1e-6, &[], evidence.view(), &[false, true])
            .unwrap();
    assert_eq!(witness, vec![cuts[1].clone()]);
    assert_eq!(proofs, vec![None]);
    // The point (0.1, 0.5) was outside the older cut; the enlarged region now accepts it.
    let region = PlanarRegion::new(domain, witness).unwrap();
    assert!(
        region
            .classify(array![[0.1, 0.5]].view())
            .unwrap()
            .is_inside[0]
    );
    assert_eq!(
        PlanarRegionOptions::default().redundancy_rule,
        PlanarRedundancyRule::Exact
    );
    assert_eq!(
        PlanarRedundancyRule::parse("Witness").unwrap(),
        PlanarRedundancyRule::Witness
    );
}

/// The witness rule keeps every cut of the current update, so its proposal masks stay exact.
/// It protects against a removal of a new cut whose mask decided the current members.
#[test]
fn witness_rule_keeps_the_cuts_of_the_current_update() {
    let (domain, cuts, evidence) = two_bounding_cuts();
    let (kept, proofs) =
        prune_planar_cuts_by_witness(&cuts, &domain, 1e-6, &[], evidence.view(), &[true, true])
            .unwrap();
    assert_eq!(kept, cuts);
    assert_eq!(proofs, vec![None, None]);
    // With an evidence row on the older plane inside the current cut, the older cut keeps a witness.
    let (kept, proofs) = prune_planar_cuts_by_witness(
        &cuts,
        &domain,
        1e-6,
        &[],
        array![[0.1, 0.5]].view(),
        &[false, true],
    )
    .unwrap();
    assert_eq!(kept, cuts);
    assert_eq!(proofs[0], Some(array![0.25, 0.5]));
}
