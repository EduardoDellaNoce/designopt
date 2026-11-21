//! Protect the independent measure seeds of the components of one component run.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignEvaluation, Result};
use designopt_regions::{GeometryWorkPolicy, MeasureOptions, estimate_measure};
use designopt_sso::components::{
    ComponentLayout, ComponentRegionKind, ComponentSsoOptions, initialize_component_regions,
    optimize_components_seeded,
};
use ndarray::{Array1, Array2, ArrayView2, Axis};

/// Return the ball performance deficit `x . x - 0.5` without physical requirements.
fn ball(samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
    let deficits = samples.map_axis(Axis(1), |row| row.dot(&row) - 0.5);
    DesignEvaluation::new(
        deficits.insert_axis(Axis(1)),
        Array2::zeros((samples.nrows(), 0)),
    )
}

/// Component `i` estimates its measure with the seed `seed + i`, and the seed reproduces the estimate.
///
/// Two two-variable planar components of the ball fixture on `[-1, 1]^4` grow from `[-0.1, 0.1]^4` with a fixed rate,
/// so the ball cuts them, and a cut planar region has an estimated, not an exact, measure. A one-variable planar
/// region would equal its sampling box, so its estimate would not depend on the seed. The test recomputes each final
/// estimate with its recorded seed and a refreshed count, and checks that component 1 with the seed of component 0
/// gives another value. Tolerance: exact; the same seed and count give the same draws.
/// Regression: the components share one measure stream, so their estimates are correlated.
#[test]
fn component_estimates_use_one_seed_per_component() -> Result<()> {
    let domain = DesignBox::new(Array1::from_elem(4, -1.0), Array1::from_elem(4, 1.0))?;
    let seed = DesignBox::new(Array1::from_elem(4, -0.1), Array1::from_elem(4, 0.1))?;
    let layout = ComponentLayout::new(vec![vec![0, 1], vec![2, 3]], 4)?;
    let regions = initialize_component_regions(
        &seed,
        &domain,
        &layout,
        &[ComponentRegionKind::Planar, ComponentRegionKind::Planar],
        &GeometryWorkPolicy::default(),
    )?;
    let mut options = ComponentSsoOptions {
        number_samples: 40,
        maximum_exploration_iterations: Some(4),
        maximum_consolidation_iterations: Some(1),
        growth_rate: 0.2,
        adaptive_growth: false,
        ..ComponentSsoOptions::default()
    };
    options.trimming.measure.seed = 7;
    let result = optimize_components_seeded(&mut ball, &regions, &domain, &layout, &options, 3)?;
    let measures = &result.final_component_measures;
    assert_eq!(measures.len(), 2);
    assert!(measures.iter().any(|estimate| !estimate.exact));
    let reproduce = |component: usize, seed: u64| {
        estimate_measure(
            &result.candidate_regions[component],
            &MeasureOptions {
                seed,
                refresh: true,
                ..options.trimming.measure.clone()
            },
            &options.trimming.geometry_work,
        )
        .expect("estimate")
        .value
    };
    for (component, estimate) in measures.iter().enumerate() {
        assert_eq!(estimate.seed, 7 + component as u64);
        assert_eq!(reproduce(component, estimate.seed), estimate.value);
    }
    assert!(!measures[1].exact);
    assert_ne!(reproduce(1, 7), measures[1].value);
    Ok(())
}
