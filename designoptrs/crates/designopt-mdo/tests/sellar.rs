//! Check native Sellar formulations against DesignOptPy and the active-limit solution.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use designopt_core::Result;
use designopt_mdo::{Architecture, Formulation, SolveOptions, solve};
use ndarray::{Array1, array};
use serde::Deserialize;

#[derive(Deserialize)]
struct Expected {
    objective_value: f64,
    inequalities: Vec<f64>,
    equalities: Vec<f64>,
    scaled_governing: Vec<f64>,
    scaled_consistency: Vec<f64>,
}

fn check_vector(
    architecture: Architecture,
    name: &str,
    actual: &Array1<f64>,
    expected: &[f64],
    tolerance: f64,
) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{architecture:?} {name} width"
    );
    for (index, (&value, &target)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (value - target).abs() <= tolerance,
            "{architecture:?} {name}[{index}] = {value}, expected {target}"
        );
    }
}

/// Each formulation must evaluate the same packed trial as DesignOptPy.
#[test]
fn sellar_trials_match_designoptpy() -> Result<()> {
    let problem = common::sellar()?;
    let options = SolveOptions::default();
    let trials = common::trials::<Expected>();
    assert!(!trials.is_empty());
    for trial in trials {
        let architecture = trial.architecture;
        let mut form = Formulation::new(
            &problem,
            architecture,
            trial.initial_couplings.view(),
            &options,
        )?;
        let observed = form.evaluate(trial.packed.view())?;
        let expected = trial.expected;
        assert!(
            (observed.objective_value - expected.objective_value).abs() <= 1e-11,
            "{architecture:?} cost = {}, expected {}",
            observed.objective_value,
            expected.objective_value
        );
        for (name, actual, target) in [
            ("values", &observed.values, trial.values.as_slice().unwrap()),
            (
                "inequalities",
                &observed.inequalities,
                &expected.inequalities,
            ),
            ("equalities", &observed.equalities, &expected.equalities),
            (
                "governing",
                &observed.scaled_governing,
                &expected.scaled_governing,
            ),
            (
                "consistency",
                &observed.scaled_consistency,
                &expected.scaled_consistency,
            ),
        ] {
            check_vector(architecture, name, actual, target, 1e-11);
        }
    }
    Ok(())
}

/// The coupled solution has x = z2 = 0 and y1 at its lower limit.
#[test]
fn sellar_solves_recover_the_active_limit() -> Result<()> {
    let problem = common::sellar()?;
    let y1 = 3.16_f64;
    let z1 = 0.1 + (0.01 + y1 + 0.2 * y1.sqrt()).sqrt();
    let y2 = z1 + y1.sqrt();
    let cost = y1 + (-y2).exp();
    for architecture in Architecture::ALL {
        for analytical in [false, true] {
            let options = SolveOptions {
                analytical,
                ..Default::default()
            };
            let result = solve(&problem, architecture, array![1., 1.].view(), &options)?;
            assert!(
                result.success,
                "{architecture:?} analytical={analytical} stopped with {}",
                result.status
            );
            let final_point = result.final_observation.unwrap();
            check_vector(
                architecture,
                "values",
                &final_point.values,
                &[z1, 0., 0., y1, y2],
                1e-5,
            );
            assert!(
                (final_point.objective_value - cost).abs() <= 1e-5,
                "{architecture:?} cost"
            );
            let best = result.best_feasible.unwrap();
            assert!(
                (best.objective_value - cost).abs() <= 1e-5,
                "{architecture:?} best cost"
            );
        }
    }
    Ok(())
}
