//! Real changed-set comparison in component exploration and work evidence without stored histories.

use designopt_core::{DesignBox, DesignEvaluation};
use designopt_regions::{GeometryWorkPolicy, PlanarCut, PlanarRegion, Region};
use designopt_sso::LeannessPolicy;
use designopt_sso::components::*;
use ndarray::{Array2, ArrayView2, array};

/// Changed native boxes, hulls, planes, and corners all provide complete phase-convergence evidence.
#[test]
fn actual_changed_geometry_can_advance_exploration_into_consolidation() {
    let domain = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let seed = DesignBox::new(array![0.2], array![0.4]).unwrap();
    let layout = ComponentLayout::new(vec![vec![0]], 1).unwrap();
    for kind in [
        ComponentRegionKind::BoundingBox,
        ComponentRegionKind::ConvexHull,
        ComponentRegionKind::Planar,
        ComponentRegionKind::CornerRemoval,
    ] {
        let initial = initialize_component_regions(
            &seed,
            &domain,
            &layout,
            &[kind],
            &GeometryWorkPolicy::default(),
        )
        .unwrap();
        let options = ComponentSsoOptions {
            number_samples: 4,
            maximum_exploration_iterations: Some(4),
            maximum_consolidation_iterations: Some(1),
            fixed_exploration_iterations: false,
            adaptive_growth: false,
            growth_rate: 0.05,
            exploration_geometry_tolerance: 0.06,
            shape_exploration: None,
            shape_consolidation: None,
            use_padding: false,
            apply_leanness: LeannessPolicy::Never,
            ..Default::default()
        };
        let mut model = |samples: ArrayView2<'_, f64>| {
            DesignEvaluation::new(
                Array2::zeros((samples.nrows(), 0)),
                Array2::zeros((samples.nrows(), 0)),
            )
        };
        let result =
            optimize_components_seeded(&mut model, &initial, &domain, &layout, &options, 32)
                .unwrap();
        assert_eq!(result.n_iterations, 2, "{kind:?}");
        assert!(result.iterations[0].phase_converged, "{kind:?}");
        let evidence = &result.iterations[0].geometry_evidence[0];
        assert!(evidence.complete, "{kind:?}: {evidence:?}");
        assert!(
            (evidence.change.unwrap() - 0.05).abs() < 1e-9,
            "{kind:?}: {evidence:?}"
        );
        assert_eq!(result.geometry_linear_programs, evidence.linear_programs);
        assert_eq!(result.geometry_cells, evidence.geometry_cells);
    }
}

/// An unavailable convergence comparison does not certify convergence and remains visible without stored histories.
#[test]
fn comparison_work_caps_do_not_become_false_convergence_or_lost_counters() {
    let domain = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let seed = DesignBox::new(array![0.2], array![0.4]).unwrap();
    let layout = ComponentLayout::new(vec![vec![0]], 1).unwrap();
    // An uncut planar region uses the target box shortcut and needs no linear program.
    // This genuine cut keeps the comparison on the convex linear-program path.
    let initial = vec![Region::Planar(
        PlanarRegion::from_box(
            domain.clone(),
            seed,
            vec![PlanarCut::new(array![0.3], array![-1.0], array![1.0]).unwrap()],
        )
        .unwrap(),
    )];
    let options = ComponentSsoOptions {
        number_samples: 4,
        maximum_exploration_iterations: Some(3),
        maximum_consolidation_iterations: Some(0),
        fixed_exploration_iterations: false,
        adaptive_growth: false,
        growth_rate: 0.05,
        exploration_geometry_tolerance: 1.0,
        shape_exploration: None,
        shape_consolidation: None,
        use_padding: false,
        apply_leanness: LeannessPolicy::Never,
        retain_iterations: false,
        trimming: ComponentTrimmingOptions {
            geometry_work: GeometryWorkPolicy {
                maximum_linear_programs: Some(0),
                ..Default::default()
            },
            ..Default::default()
        },
        ..Default::default()
    };
    let mut model = |samples: ArrayView2<'_, f64>| {
        DesignEvaluation::new(
            Array2::zeros((samples.nrows(), 0)),
            Array2::zeros((samples.nrows(), 0)),
        )
    };
    let result =
        optimize_components_seeded(&mut model, &initial, &domain, &layout, &options, 33).unwrap();
    assert_eq!(result.n_iterations, 3);
    assert_eq!(
        result.termination_reason,
        ComponentTerminationReason::GeometryIncomplete
    );
    assert_eq!(
        result.termination_reasons,
        vec![
            ComponentTerminationReason::GeometryIncomplete,
            ComponentTerminationReason::IterationLimit
        ]
    );
    assert_eq!(result.geometry_linear_programs, 0);
    assert!(result.geometry_cells > 0);
    assert!(result.iterations.is_empty());
    assert!(matches!(result.candidate_regions[0], Region::Planar(_)));
    // A requested diagnostic under fixed iterations does not make convergence incomplete.
    let fixed = ComponentSsoOptions {
        fixed_exploration_iterations: true,
        save_geometry_change: true,
        ..options
    };
    let diagnostic =
        optimize_components_seeded(&mut model, &initial, &domain, &layout, &fixed, 33).unwrap();
    assert_eq!(
        diagnostic.termination_reasons,
        vec![ComponentTerminationReason::IterationLimit]
    );
}
