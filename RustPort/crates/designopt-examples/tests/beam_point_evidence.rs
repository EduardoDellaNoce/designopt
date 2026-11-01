//! Protect the mapped physical optimum, separate work counts, and explicit deterministic response reuse.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, Result};
use designopt_examples::beam_point::{BeamPointModel, BeamPointStudy, minimize_beam_mass};
use designopt_point::constrained::{ConstrainedOptions, SequentialOptions};
use ndarray::array;

/// Solve deflection-active, stress-active, and lower-bound-active studies against independent analytic height limits.
#[test]
fn mapped_beam_minimum_matches_engineering_limits() -> Result<()> {
    for (lower, deflection_limit, stress_limit) in [
        (0.02_f64, 0.005_f64, 150e6_f64),
        (0.02, 0.02, 50e6),
        (0.09, 0.02, 150e6),
    ] {
        let study = BeamPointStudy {
            objective_column: 0,
            maximum_deflection: deflection_limit,
            maximum_stress: stress_limit,
            ..Default::default()
        };
        let p = study.parameters;
        let expected = lower
            .max(
                (4.0 * p.force * p.length.powi(3)
                    / (p.young_modulus * study.fixed_width * deflection_limit))
                    .cbrt(),
            )
            .max((6.0 * p.force * p.length / (study.fixed_width * stress_limit)).sqrt());
        let result = minimize_beam_mass(
            study,
            &DesignBox::new(array![lower], array![0.12])?,
            0.10,
            &SequentialOptions {
                common: ConstrainedOptions {
                    max_iterations: 60,
                    max_evaluations: Some(400),
                    retain_history: false,
                    ..Default::default()
                },
                ..Default::default()
            },
            true,
        )?;
        assert!(result.optimization.success, "{:?}", result.optimization);
        assert!((result.optimization.point[0] - expected).abs() < 1e-6);
        assert!(result.optimization.final_checked);
        let final_response = result.final_evaluation.expect("final callbacks completed");
        assert_eq!(final_response.full_design[1], result.optimization.point[0]);
        assert_eq!(
            Some(final_response.objective),
            result.optimization.objective_value
        );
        assert_eq!(
            final_response.constraints()?,
            *result
                .optimization
                .final_constraints
                .as_ref()
                .expect("accepted residual witness")
        );
        assert!(
            result
                .optimization
                .observation_witness
                .as_ref()
                .expect("accepted scalar witness")
                .matches(
                    array![final_response.full_design[1]].view(),
                    Some(final_response.objective)
                )
        );
        assert_eq!(final_response.performance_residuals[0], f64::NEG_INFINITY);
        assert!(final_response.physical_residuals.is_empty());
        assert!(
            final_response
                .performance_residuals
                .iter()
                .all(|value| *value <= 1e-8)
        );
        let callbacks =
            result.optimization.counts.objective + result.optimization.counts.constraints;
        assert_eq!(result.work.requests, callbacks);
        assert_eq!(
            result.work.physical_rows + result.work.cache_hits,
            callbacks
        );
        assert!(result.work.physical_rows < callbacks);
    }
    Ok(())
}

/// Reuse one deterministic response across objective and residual queries, then preserve nonfinite rejection without a finite penalty.
#[test]
fn deterministic_cache_is_explicit_and_keeps_rejection_signals() -> Result<()> {
    for reuse in [false, true] {
        let mut model = BeamPointModel::new(BeamPointStudy::default(), reuse)?;
        let objective = model.evaluate(array![0.08].view())?.objective;
        let constraints = model.evaluate(array![0.08].view())?.constraints()?;
        assert!((objective - 25.12 / 30.0).abs() < 1e-14);
        assert_eq!(constraints.inequality[0], f64::NEG_INFINITY);
        assert_eq!(model.work().physical_rows, if reuse { 1 } else { 2 });
        model.evaluate(array![0.09].view())?;
        model.evaluate(array![0.08].view())?;
        assert_eq!(model.work().requests, 4);
        assert_eq!(model.work().physical_rows, if reuse { 3 } else { 4 });
        assert_eq!(model.work().cache_hits, usize::from(reuse));
        let rejected = model.evaluate(array![0.0].view())?;
        assert_eq!(rejected.objective, f64::INFINITY);
        assert!(
            rejected
                .performance_residuals
                .iter()
                .all(|value| *value == f64::INFINITY)
        );
        assert_eq!(rejected.constraints()?.violation(), f64::INFINITY);
    }
    Ok(())
}
