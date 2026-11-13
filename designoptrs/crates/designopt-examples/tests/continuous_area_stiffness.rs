//! Protect physical compliance, numerical range errors, and independent validation counts of the new area study.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignOptError;
use designopt_examples::continuous_area_stiffness::{
    ContinuousAreaConfig, ContinuousAreaStudyOptions, run_continuous_area_study,
    two_bar_continuous_area_stiffness,
};
use ndarray::{Array2, array};

/// Constant sections recover E*A/L and a linear taper converges as the trapezoidal grid is refined.
#[test]
fn sampled_area_compliance_matches_constant_and_tapered_bar_references() {
    let constant = ContinuousAreaConfig::new([1.0, 2.0], [5.0, 7.0], 100).unwrap();
    let result = two_bar_continuous_area_stiffness(array![[2.0, 3.0]].view(), &constant).unwrap();
    assert!((result[0] - 20.5).abs() < 1e-10);
    let exact = 10.0 / 3.0_f64.ln();
    let mut previous_error = f64::INFINITY;
    for points in [11, 101, 2001] {
        let config = ContinuousAreaConfig::new([2.0, 2.0], [5.0, 5.0], points).unwrap();
        let result =
            two_bar_continuous_area_stiffness(array![[1.0, 3.0, 1.0, 3.0]].view(), &config)
                .unwrap();
        let error = (result[0] - exact).abs();
        assert!(error < previous_error);
        previous_error = error;
    }
    assert!(previous_error < 1e-6 * exact);
    let empty = two_bar_continuous_area_stiffness(Array2::zeros((0, 2)).view(), &constant).unwrap();
    assert!(empty.is_empty());
    assert!(two_bar_continuous_area_stiffness(array![[0.0, 1.0]].view(), &constant).is_err());
    let tiny = ContinuousAreaConfig::new([1.0, 1.0], [1e-200, 1e-200], 2).unwrap();
    assert!(matches!(
        two_bar_continuous_area_stiffness(array![[1e-200, 1e-200]].view(), &tiny),
        Err(DesignOptError::Numerical(_))
    ));
}

/// Return a small study budget with every field explicit, so a larger study default never reaches the tests.
fn small_study(
    iterations_per_phase: usize,
    validation_samples: usize,
) -> ContinuousAreaStudyOptions {
    ContinuousAreaStudyOptions {
        divisions: 1,
        number_samples: 16,
        iterations_per_phase,
        seed: 4,
        integration_points: 50,
        validation_samples,
        keep_diagnostics: true,
    }
}

/// The study records independent draws and preserves the unavailable state when validation is disabled.
/// Regression: a method that lost validation draws, or a disabled validation that still drew designs.
#[test]
fn area_study_retains_independent_purity_evidence_for_every_method() {
    let options = small_study(1, 20);
    let searches = run_continuous_area_study(&options).unwrap();
    assert_eq!(
        searches
            .iter()
            .map(|search| search.method)
            .collect::<Vec<_>>(),
        ["box", "planar", "corner"]
    );
    for search in &searches {
        let validation = search.validation.as_ref().unwrap();
        assert_eq!(validation.draw_count, 20);
        assert_eq!(validation.design_samples.dim(), (validation.draw_count, 2));
        if let Some(purity) = validation.empirical_purity {
            let interval = validation.purity_interval.unwrap();
            assert!(
                0.0 <= interval.0
                    && interval.0 <= purity
                    && purity <= interval.1
                    && interval.1 <= 1.0
            );
        }
    }
    let disabled = run_continuous_area_study(&small_study(0, 0)).unwrap();
    assert!(disabled.iter().all(|search| search.validation.is_none()));
}
