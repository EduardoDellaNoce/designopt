//! Box updates preserve labeled history. Cheap trials preserve the exact full-update geometry.

use designopt_core::DesignBox;
use designopt_regions::*;
use ndarray::{ArrayView2, array};
use std::cell::Cell;
use std::rc::Rc;

/// Return a unit-interval box region with inside evidence at 0, 0.5, and 1.
fn interval_evidence() -> Region {
    Region::BoundingBox(
        BoundingBoxRegion::fit(
            DesignBox::new(array![0.0], array![1.0]).unwrap(),
            array![[0.0], [0.5], [1.0]].view(),
            array![true, true, true].view(),
        )
        .unwrap(),
    )
}

/// Return a valid one-dimensional plane description. Box update labels, rather than this plane, define the refit.
fn interval_description() -> RegionCut {
    RegionCut::Planar(PlanarCut::new(array![0.9], array![-1.0], array![1.0]).unwrap())
}

/// A mixed fit restricts old labels before the final duplicate label removes fresh face support.
#[test]
fn mixed_update_restricts_prior_evidence_and_the_last_duplicate_label_wins() {
    let original = interval_evidence();
    let samples = array![[0.2], [0.8], [0.8]];
    let retained = array![true, true, false];
    let policy = GeometryWorkPolicy::default();
    assert_eq!(
        original
            .trimming_trial_membership_rows(samples.view(), retained.view())
            .unwrap(),
        None
    );
    assert_eq!(
        original
            .trimming_trial_membership(samples.view(), retained.view())
            .unwrap(),
        None
    );
    assert_eq!(
        original
            .trimming_classification_rows(samples.view(), retained.view(), &[], false, &policy)
            .unwrap(),
        3
    );
    let updated = original
        .apply_trimmings(samples.view(), retained.view(), &[], &policy)
        .unwrap();
    assert_eq!(updated.membership_box().unwrap().lower(), &array![0.2]);
    assert_eq!(updated.membership_box().unwrap().upper(), &array![0.5]);
    let definition = updated.definition().unwrap();
    assert_eq!(
        definition.samples(),
        &array![[0.0], [0.2], [0.5], [0.8], [1.0]]
    );
    assert_eq!(
        definition.is_inside(),
        &array![false, true, true, false, false]
    );
    assert_eq!(
        original.definition().unwrap().is_inside(),
        &array![true, true, true]
    );
}

/// Nonmixed updates keep old inside rows, except where the new coordinate label overrides them.
#[test]
fn nonmixed_updates_preserve_other_inside_evidence_and_report_missing_inside_rows() {
    let original = interval_evidence();
    let policy = GeometryWorkPolicy::default();
    let outside = original
        .apply_trimmings(array![[1.0]].view(), array![false].view(), &[], &policy)
        .unwrap();
    assert_eq!(outside.membership_box().unwrap().lower(), &array![0.0]);
    assert_eq!(outside.membership_box().unwrap().upper(), &array![0.5]);
    let extended = outside
        .apply_trimmings(array![[0.75]].view(), array![true].view(), &[], &policy)
        .unwrap();
    assert_eq!(extended.membership_box().unwrap().lower(), &array![0.0]);
    assert_eq!(extended.membership_box().unwrap().upper(), &array![0.75]);
    assert_eq!(
        extended.definition().unwrap().is_inside(),
        &array![true, true, true, false]
    );
    assert_eq!(
        original
            .trimming_trial_membership(array![[0.75]].view(), array![true].view())
            .unwrap(),
        None
    );

    let replacement = BoundingBoxRegion::fit(
        original.bounds().clone(),
        array![[0.75]].view(),
        array![true].view(),
    )
    .unwrap();
    assert_eq!(replacement.membership_box().unwrap().lower(), &array![0.75]);
    assert_eq!(replacement.definition().unwrap().samples().nrows(), 1);
    let first_update =
        Region::BoundingBox(BoundingBoxRegion::new(original.bounds().clone()).unwrap())
            .apply_trimmings(array![[0.75]].view(), array![true].view(), &[], &policy)
            .unwrap();
    assert_eq!(
        first_update.membership_box().unwrap().lower(),
        &array![0.75]
    );
    assert_eq!(first_update.definition().unwrap().samples().nrows(), 1);
    let missing = Region::BoundingBox(replacement).apply_trimmings(
        array![[0.75]].view(),
        array![false].view(),
        &[],
        &policy,
    );
    assert!(matches!(
        missing,
        Err(RegionError::GeometryUnavailable {
            status: GeometryStatus::Degenerate,
            ..
        })
    ));
}

/// Evidence refresh replaces rows and preserves geometry without calculating unused violation scores.
#[test]
fn evidence_refresh_replaces_rows_without_refitting_or_unused_score_errors() {
    let region = BoundingBoxRegion::from_box(
        DesignBox::new(array![0.0], array![1e-300]).unwrap(),
        DesignBox::new(array![0.2e-300], array![0.8e-300]).unwrap(),
    )
    .unwrap();
    let samples = array![[0.2e-300], [1e300]];
    assert!(region.classify(samples.view()).is_err());
    let refreshed = region.with_evidence(samples.view()).unwrap();
    assert_eq!(
        refreshed.membership_box().unwrap().lower(),
        &array![0.2e-300]
    );
    assert_eq!(
        refreshed.membership_box().unwrap().upper(),
        &array![0.8e-300]
    );
    assert_eq!(refreshed.definition().unwrap().samples(), &samples);
    assert_eq!(
        refreshed.definition().unwrap().is_inside(),
        &array![true, false]
    );
}

/// Both cut dispatch methods preserve exact trial geometry; the full update retains all merged evidence.
#[test]
fn cheap_box_trials_match_full_updates_and_charge_only_actual_membership_rows() {
    let original = interval_evidence();
    let samples = array![[0.2], [0.8], [1.0]];
    let retained = array![true, true, false];
    let policy = GeometryWorkPolicy::default();
    let description = interval_description();
    assert_eq!(
        original
            .trimming_trial_membership_rows(samples.view(), retained.view())
            .unwrap(),
        Some(3)
    );
    let membership = original
        .trimming_trial_membership(samples.view(), retained.view())
        .unwrap()
        .unwrap();
    assert_eq!(membership, array![true, true, false]);
    if let Region::BoundingBox(region) = &original {
        assert_eq!(
            region
                .trial_membership(samples.view(), retained.view())
                .unwrap()
                .unwrap(),
            membership
        );
    }
    assert_eq!(
        original
            .trimming_classification_rows(
                samples.view(),
                retained.view(),
                std::slice::from_ref(&description),
                true,
                &policy,
            )
            .unwrap(),
        0
    );
    assert_eq!(
        original
            .trimming_classification_rows(
                samples.view(),
                retained.view(),
                std::slice::from_ref(&description),
                false,
                &policy,
            )
            .unwrap(),
        3
    );
    let full = original
        .apply_trimming_trial(
            samples.view(),
            retained.view(),
            &description,
            false,
            &policy,
        )
        .unwrap();
    let single_trial = original
        .apply_trimming_trial(samples.view(), retained.view(), &description, true, &policy)
        .unwrap();
    let multiple_trial = original
        .apply_trimmings_trial(
            samples.view(),
            retained.view(),
            std::slice::from_ref(&description),
            true,
            &policy,
        )
        .unwrap();
    for trial in [&single_trial, &multiple_trial] {
        assert_eq!(trial.membership_box(), full.membership_box());
        assert_eq!(
            trial.exact_measure(&policy).unwrap(),
            full.exact_measure(&policy).unwrap()
        );
        assert_eq!(
            trial.classify(samples.view()).unwrap().is_inside,
            membership
        );
        assert!(trial.definition().is_none());
    }
    assert_eq!(
        full.definition().unwrap().samples(),
        &array![[0.0], [0.2], [0.5], [0.8], [1.0]]
    );
    assert_eq!(
        full.definition().unwrap().is_inside(),
        &array![false, true, true, true, false]
    );
}

/// Signed zeros identify one coordinate. Zero-bound trials refit the merged evidence to preserve bound bits.
#[test]
fn signed_zero_equality_and_zero_bound_trial_fallback_preserve_full_results() {
    let original = Region::BoundingBox(
        BoundingBoxRegion::fit(
            DesignBox::new(array![-1.0], array![1.0]).unwrap(),
            array![[-0.5], [-0.0], [0.5]].view(),
            array![true, true, true].view(),
        )
        .unwrap(),
    );
    let policy = GeometryWorkPolicy::default();
    let samples = array![[0.0], [0.25], [0.75]];
    let retained = array![true, true, false];
    assert_eq!(
        original
            .trimming_trial_membership(samples.view(), retained.view())
            .unwrap(),
        Some(array![true, true, false])
    );
    assert_eq!(
        original
            .trimming_classification_rows(samples.view(), retained.view(), &[], true, &policy)
            .unwrap(),
        3
    );
    let full = original
        .apply_trimmings_trial(samples.view(), retained.view(), &[], false, &policy)
        .unwrap();
    let trial = original
        .apply_trimmings_trial(samples.view(), retained.view(), &[], true, &policy)
        .unwrap();
    let trial_bounds = trial.membership_box().unwrap().as_array();
    let full_bounds = full.membership_box().unwrap().as_array();
    for (actual, expected) in trial_bounds.iter().zip(full_bounds.iter()) {
        assert_eq!(actual.to_bits(), expected.to_bits());
    }
    assert!(trial.definition().is_none());
    let zeros: Vec<f64> = full
        .definition()
        .unwrap()
        .samples()
        .column(0)
        .iter()
        .copied()
        .filter(|value| *value == 0.0)
        .collect();
    assert_eq!(zeros.len(), 1);
    assert_eq!(zeros[0].to_bits(), 0.0_f64.to_bits());

    let conflict = array![[-0.0], [0.0], [0.25]];
    let conflict_labels = array![true, false, true];
    assert_eq!(
        original
            .trimming_trial_membership(conflict.view(), conflict_labels.view())
            .unwrap(),
        None
    );
    let replaced = original
        .apply_trimmings(conflict.view(), conflict_labels.view(), &[], &policy)
        .unwrap();
    assert_eq!(replaced.membership_box().unwrap().lower(), &array![0.25]);
    assert_eq!(replaced.membership_box().unwrap().upper(), &array![0.25]);
    let definition = replaced.definition().unwrap();
    let zero = definition
        .samples()
        .column(0)
        .iter()
        .position(|value| *value == 0.0)
        .unwrap();
    assert!(!definition.is_inside()[zero]);
    assert_eq!(definition.samples()[[zero, 0]].to_bits(), 0.0_f64.to_bits());
}

/// Unrelated corner extrema cannot support a face. The first tied projected row remains the support.
#[test]
fn box_face_support_uses_projection_and_first_distance_ties() {
    let region = BoundingBoxRegion::fit(
        DesignBox::new(array![-20.0, -20.0], array![20.0, 20.0]).unwrap(),
        array![
            [0.0, 0.0],
            [1.0, 1.0],
            [-0.1, 0.5],
            [-0.1, 0.5],
            [1.1, 0.5],
            [10.0, 10.0]
        ]
        .view(),
        array![true, true, false, false, false, false].view(),
    )
    .unwrap();
    assert_eq!(
        region.definition().unwrap().is_shape(),
        &array![true, true, true, false, true, false]
    );
}

/// A detached provider that fails every operation after construction, so an unintended query is observable.
#[derive(Clone)]
struct QueryGuard {
    blocked: Rc<Cell<bool>>,
}

impl DynamicRegionProvider for QueryGuard {
    /// Return a detached fixture before blocking. Later clone attempts return the original callback error.
    fn clone_box(&self) -> RegionResult<Box<dyn DynamicRegionProvider>> {
        if self.blocked.get() {
            return Err(RegionError::CallbackFailure {
                operation: "unexpected clone".into(),
                message: "trial membership must not query providers".into(),
            });
        }
        Ok(Box::new(self.clone()))
    }

    /// Describe the unit interval before blocking. Later metadata requests are forbidden.
    fn config_snapshot(&self) -> RegionResult<DynamicRegionSnapshot> {
        if self.blocked.get() {
            return Err(RegionError::CallbackFailure {
                operation: "unexpected snapshot".into(),
                message: "trial membership must not query providers".into(),
            });
        }
        let domain = DesignBox::new(array![0.0], array![1.0])?;
        DynamicRegionSnapshot::new(
            RegionDescriptor::new("box.trial.query.guard", 1, serde_json::json!({}))?,
            domain.clone(),
            domain.clone(),
            Some(domain),
            None,
            RegionCapabilities::default(),
        )
    }

    /// Reject every classification request. This fixture provides no membership shortcut.
    fn classify(&mut self, _samples: ArrayView2<'_, f64>) -> RegionResult<RegionClassification> {
        Err(RegionError::CallbackFailure {
            operation: "unexpected classification".into(),
            message: "trial membership must not query providers".into(),
        })
    }
}

/// Other variants return fallback before validation or provider work. Native box errors still propagate.
#[test]
fn trial_membership_fallback_does_not_query_other_regions_or_hide_box_input_errors() {
    let blocked = Rc::new(Cell::new(false));
    let dynamic = Region::Dynamic(
        DynamicRegion::new(Box::new(QueryGuard {
            blocked: blocked.clone(),
        }))
        .unwrap(),
    );
    blocked.set(true);
    let domain = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let others = [
        dynamic,
        Region::Planar(PlanarRegion::new(domain.clone(), vec![]).unwrap()),
        Region::CornerRemoval(CornerRemovalRegion::new(domain.clone(), vec![]).unwrap()),
        Region::ConvexHull(ConvexHullRegion::new(domain).unwrap()),
    ];
    let invalid = array![[f64::NAN, f64::INFINITY]];
    let wrong_length = array![true, false];
    for region in others {
        assert_eq!(
            region
                .trimming_trial_membership(invalid.view(), wrong_length.view())
                .unwrap(),
            None
        );
        assert_eq!(
            region
                .trimming_trial_membership_rows(invalid.view(), wrong_length.view())
                .unwrap(),
            None
        );
    }
    let box_region = interval_evidence();
    assert!(matches!(
        box_region.trimming_trial_membership(invalid.view(), wrong_length.view()),
        Err(RegionError::InvalidInput(_))
    ));
    assert!(matches!(
        box_region.trimming_trial_membership(array![[0.2], [0.8]].view(), array![true].view()),
        Err(RegionError::InvalidInput(_))
    ));
    assert!(matches!(
        box_region
            .trimming_trial_membership(array![[1.2], [0.8]].view(), array![true, false].view()),
        Err(RegionError::InvalidInput(_))
    ));
}
