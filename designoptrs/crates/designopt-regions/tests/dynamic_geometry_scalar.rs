//! Scalar geometry comparison uses the authoritative provider dispatch and exact unavailable statuses.

use designopt_core::DesignBox;
use designopt_regions::*;
use ndarray::{Array1, ArrayView2, array};

/// A real annulus with an explicit comparison completion mode for this boundary regression.
#[derive(Clone)]
struct Annulus {
    outer_radius: f64,
    status: Option<GeometryStatus>,
    callback_failure: bool,
}

impl DynamicRegionProvider for Annulus {
    /// Detach every geometric and callback-decision field.
    fn clone_box(&self) -> RegionResult<Box<dyn DynamicRegionProvider>> {
        Ok(Box::new(self.clone()))
    }
    /// Declare the bounded nonlinear set and its actual comparison capability.
    fn config_snapshot(&self) -> RegionResult<DynamicRegionSnapshot> {
        let domain = DesignBox::new(array![-3.0, -3.0], array![3.0, 3.0])?;
        DynamicRegionSnapshot::new(
            RegionDescriptor::new(
                "scalar.fixture.annulus",
                1,
                serde_json::json!({"outer_radius":self.outer_radius,"status":self.status,"failure":self.callback_failure}),
            )?,
            domain.clone(),
            domain.clone(),
            Some(domain),
            None,
            RegionCapabilities {
                geometry_change: true,
                ..Default::default()
            },
        )
    }
    /// Return annulus membership and ordinary signed radial scores for finite local rows.
    fn classify(&mut self, points: ArrayView2<'_, f64>) -> RegionResult<RegionClassification> {
        let score = Array1::from_iter(points.rows().into_iter().map(|row| {
            let radius = row[0].hypot(row[1]);
            (0.5 - radius).max(radius - self.outer_radius)
        }));
        Ok(RegionClassification {
            is_inside: score.mapv(|value| value <= 0.0),
            score,
        })
    }
    /// Return outer-radius displacement, explicit unavailable evidence, or the original callback failure.
    fn geometry_change(
        &mut self,
        current: &Region,
        _: &GeometryWorkPolicy,
    ) -> RegionResult<DynamicGeometryEvidence> {
        if self.callback_failure {
            return Err(RegionError::CallbackFailure {
                operation: "annulus comparison".into(),
                message: "original comparison failure".into(),
            });
        }
        let other = current.as_dynamic().unwrap().descriptor().configuration["outer_radius"]
            .as_f64()
            .unwrap();
        Ok(DynamicGeometryEvidence {
            change: self
                .status
                .is_none()
                .then_some((self.outer_radius - other).abs()),
            complete: self.status.is_none(),
            status: self.status,
            metric: "absolute outer-radius displacement".into(),
            work: None,
            numerical_tolerance: None,
        })
    }
}

/// Both public entry points honor supported nonlinear metrics; scalar extraction cannot erase limits or callback errors.
#[test]
fn scalar_comparison_matches_provider_evidence_and_preserves_incomplete_failures() {
    let region = |radius, status, failure| {
        Region::Dynamic(
            DynamicRegion::new(Box::new(Annulus {
                outer_radius: radius,
                status,
                callback_failure: failure,
            }))
            .unwrap(),
        )
    };
    let current = region(1.25, None, false);
    let policy = GeometryWorkPolicy::default();
    let prior = region(1.0, None, false);
    assert_eq!(
        geometry_change_evidence(&prior, &current, &policy)
            .unwrap()
            .change,
        Some(0.25)
    );
    assert_eq!(geometry_change(&prior, &current, &policy), Ok(0.25));
    for status in [
        GeometryStatus::WorkLimit,
        GeometryStatus::CapabilityUnavailable,
        GeometryStatus::ArithmeticUnavailable,
    ] {
        assert!(
            matches!(geometry_change(&region(1.0,Some(status),false),&current,&policy),
            Err(RegionError::GeometryUnavailable {status:actual,..}) if actual==status)
        );
    }
    assert_eq!(
        geometry_change(&region(1.0, None, true), &current, &policy).unwrap_err(),
        RegionError::CallbackFailure {
            operation: "annulus comparison".into(),
            message: "original comparison failure".into()
        }
    );
}
