//! Component convergence cannot use geometry changed by coefficient conversion.

use designopt_core::DesignBox;
use designopt_regions::{GeometryWorkPolicy, PlanarCut, PlanarRegion, Region};
use designopt_sso::components::{
    ComponentGeometryChangeStatus, component_geometry_change, component_geometry_change_with_policy,
};
use ndarray::array;

/// Nearly opposing exact planes must retain their nonzero movement or leave convergence evidence unavailable.
#[test]
fn narrow_wedge_model_loss_cannot_supply_complete_zero_convergence_evidence() {
    let domain = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let delta = 2.0_f64.powi(-40);
    let epsilon = 2.0_f64.powi(-18);
    let wedge = |shift| {
        Region::Planar(
            PlanarRegion::new(
                domain.clone(),
                vec![
                    PlanarCut::new(array![0.5, 0.0], array![1.0, 1.0], array![1.0, 1.0]).unwrap(),
                    PlanarCut::new(
                        array![0.25 + shift, 0.25 - shift],
                        array![-1.0, -(1.0 + delta)],
                        array![1.0, 1.0],
                    )
                    .unwrap(),
                ],
            )
            .unwrap(),
        )
    };
    let evidence = component_geometry_change(&wedge(0.0), &wedge(epsilon)).unwrap();
    println!("exact change={epsilon}: {evidence:?}");
    if evidence.complete {
        assert!(evidence.change.unwrap() > 0.0);
        assert!((evidence.change.unwrap() - epsilon).abs() <= 1e-9);
    } else {
        assert_eq!(evidence.change, None);
        assert_eq!(
            evidence.status,
            ComponentGeometryChangeStatus::ArithmeticUnavailable
        );
        assert!(evidence.geometry_cells > 0);
        assert_eq!(evidence.linear_programs, 0);
    }
    let stopped = component_geometry_change_with_policy(
        &wedge(0.0),
        &wedge(epsilon),
        &GeometryWorkPolicy {
            maximum_combinations: Some(1),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!stopped.complete);
    assert_eq!(stopped.change, None);
    assert_eq!(stopped.status, ComponentGeometryChangeStatus::WorkLimit);
    assert_eq!(stopped.geometry_cells, 0);
    assert_eq!(stopped.linear_programs, 0);
}
