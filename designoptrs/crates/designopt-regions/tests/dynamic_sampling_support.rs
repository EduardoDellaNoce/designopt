//! Proposal support and total-measure contracts for actual analytical score providers.

use designopt_core::DesignBox;
use designopt_regions::*;
use ndarray::{Array1, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Evaluate a Euclidean disk using detached owned radius configuration.
struct DiskScore {
    radius: f64,
}

impl AnalyticalScoreProvider for DiskScore {
    /// Copy every numerical parameter into a separate score provider.
    fn clone_box(&self) -> RegionResult<Box<dyn AnalyticalScoreProvider>> {
        Ok(Box::new(Self {
            radius: self.radius,
        }))
    }

    /// Return signed squared-radius deficits, one per finite two-coordinate row.
    fn score(&mut self, samples: ArrayView2<'_, f64>) -> RegionResult<Array1<f64>> {
        Ok(Array1::from_iter(samples.rows().into_iter().map(|row| {
            row.iter().map(|value| value * value).sum::<f64>() - self.radius * self.radius
        })))
    }
}

/// Make a real nonlinear score region. Box intersection and proposal bounds have independent meanings.
fn disk(radius: f64, boxed: bool) -> Region {
    let domain = DesignBox::new(array![-1.0, -1.0], array![1.0, 1.0]).unwrap();
    let proposal = DesignBox::new(array![-0.75, -0.75], array![0.75, 0.75]).unwrap();
    Region::Dynamic(
        analytical_region(
            RegionDescriptor::new("tests.disk-score", 1, serde_json::json!({"radius":radius}))
                .unwrap(),
            domain,
            Some(proposal),
            boxed,
            Some(Box::new(DiskScore { radius })),
        )
        .unwrap(),
    )
}

/// An unbounded certificate remains absent even when proposals use a finite box and most outside-domain points are rejected.
#[test]
fn analytical_membership_is_not_replaced_by_declared_or_proposal_bounds() {
    let region = disk(2.0, false);
    assert!(region.membership_box().is_none());
    assert_eq!(
        region
            .classify(array![[1.5, 0.0], [1.5, 1.5]].view())
            .unwrap()
            .is_inside,
        array![true, false]
    );
    assert!(region.is_dynamic());
    assert!(region.cache_dependency_key().is_none());
    let measured = estimate_measure(
        &region,
        &MeasureOptions::default(),
        &GeometryWorkPolicy::default(),
    );
    assert!(matches!(
        measured,
        Err(RegionError::GeometryUnavailable {
            status: GeometryStatus::CapabilityUnavailable,
            ..
        })
    ));
    let limited = sample_hit_and_run(
        &region,
        1,
        &mut ChaCha8Rng::seed_from_u64(1),
        &HitAndRunOptions::default(),
    );
    assert!(matches!(
        limited,
        Err(RegionError::GeometryUnavailable {
            status: GeometryStatus::CapabilityUnavailable,
            ..
        })
    ));
    let sampled = sample_region(
        &region,
        4,
        &mut ChaCha8Rng::seed_from_u64(2),
        &RegionSamplingOptions::default(),
    )
    .unwrap();
    assert!(
        region
            .sampling_box()
            .contains(sampled.samples.view())
            .unwrap()
            .iter()
            .all(|value| *value)
    );
    assert_eq!(sampled.samples.nrows(), 4);
}

/// Explicit box intersection certifies a finite total support and permits bounded Monte Carlo measure evidence.
#[test]
fn certified_analytical_support_enables_total_measure_without_claiming_exactness() {
    let region = disk(0.5, true);
    assert_eq!(region.membership_box(), Some(region.sampling_box()));
    assert_eq!(
        region
            .classify(array![[0.0, 0.0], [0.5, 0.5], [1.5, 0.0]].view())
            .unwrap()
            .is_inside,
        array![true, false, false]
    );
    let controls = MeasureOptions {
        number_samples: Some(2000),
        maximum_membership_rows: Some(2000),
        ..Default::default()
    };
    let measured = estimate_measure(&region, &controls, &GeometryWorkPolicy::default()).unwrap();
    assert!(!measured.exact);
    assert_eq!(measured.evaluations, 2000);
    assert_eq!(measured.sample_count, 2000);
    assert!(measured.value.unwrap() > 0.6 && measured.value.unwrap() < 0.95);
    assert!(measured.standard_error.unwrap() > 0.0);
    let sampled = sample_rejection(
        &region,
        10,
        &mut ChaCha8Rng::seed_from_u64(3),
        &RegionSamplingOptions {
            maximum_evaluations: Some(1000),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(sampled.termination, RegionSamplingTermination::Complete);
    assert!(
        region
            .classify(sampled.samples.view())
            .unwrap()
            .is_inside
            .iter()
            .all(|value| *value)
    );
    assert!(sampled.attempted_count >= 10);
}
