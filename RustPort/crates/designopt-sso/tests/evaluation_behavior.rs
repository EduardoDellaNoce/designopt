//! Protect native composite evidence, row counts, and bounded compensation behavior.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::{cell::Cell, rc::Rc};

use designopt_core::{
    DeficitConversionPolicy, DesignBox, DesignEvaluation, DesignEvaluator, MappedDesignEvaluator,
    MappingResponse, Result,
};
use designopt_sso::evaluation::*;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};

/// Return constant performance and physical deficits for every requested row.
fn constant_evaluation(
    samples: ArrayView2<'_, f64>,
    performance: f64,
    physical: Option<f64>,
) -> Result<DesignEvaluation> {
    DesignEvaluation::new(
        Array2::from_elem((samples.nrows(), 1), performance),
        physical.map_or_else(
            || Array2::zeros((samples.nrows(), 0)),
            |value| Array2::from_elem((samples.nrows(), 1), value),
        ),
    )
}

/// Select no row unless the adapter forces fallback for a rejected low-model result.
fn select_none(
    samples: ArrayView2<'_, f64>,
    _evaluation: &DesignEvaluation,
) -> Result<Array1<bool>> {
    Ok(Array1::from_elem(samples.nrows(), false))
}

#[test]
/// Force detailed fallback for positive infinity in either group while preserving inactive negative infinity.
fn rejected_low_rows_force_aligned_high_fidelity_replacement() {
    let low = |_samples: ArrayView2<'_, f64>| {
        DesignEvaluation::new(
            array![[f64::NEG_INFINITY], [f64::INFINITY], [-1.0]],
            array![[0.0], [0.0], [f64::INFINITY]],
        )
    };
    let high = |samples: ArrayView2<'_, f64>| {
        DesignEvaluation::new(
            samples.to_owned(),
            Array2::from_elem((samples.nrows(), 1), -2.0),
        )
    };
    let mut evaluator = MultiFidelityEvaluator::new(low, high, select_none);
    evaluator.set_physical_policy(PhysicalFidelityPolicy::TrustLowFidelity);
    evaluator.set_retain_evaluations(true);
    let result = evaluator
        .evaluate(array![[0.0], [1.0], [2.0]].view())
        .unwrap();
    assert_eq!(
        result.performance_deficit(),
        &array![[f64::NEG_INFINITY], [1.0], [2.0]]
    );
    assert_eq!(
        result.physical_feasibility_deficit(),
        &array![[0.0], [-2.0], [-2.0]]
    );
    assert_eq!(evaluator.diagnostics().unwrap().low_rows, 3);
    assert_eq!(evaluator.diagnostics().unwrap().high_rows, 2);
    assert_eq!(
        evaluator
            .diagnostics()
            .unwrap()
            .performance_selected
            .as_ref()
            .unwrap(),
        &array![false, true, true]
    );
}

#[test]
/// Protect the default of the Python package: an unselected row stays low fidelity. `VerifyAll` costs one high-fidelity row per design.
fn physical_fidelity_defaults_to_trusting_low_fidelity() {
    let low = |samples: ArrayView2<'_, f64>| constant_evaluation(samples, -1.0, Some(-1.0));
    let high = |samples: ArrayView2<'_, f64>| constant_evaluation(samples, 7.0, Some(2.0));
    let mut evaluator = MultiFidelityEvaluator::new(low, high, select_none);
    let trusted = evaluator.evaluate(array![[0.0]].view()).unwrap();
    assert_eq!(evaluator.diagnostics().unwrap().high_rows, 0);
    assert_eq!(trusted.physical_feasibility_deficit(), &array![[-1.0]]);
    evaluator.set_physical_policy(PhysicalFidelityPolicy::VerifyAll);
    let evaluation = evaluator.evaluate(array![[0.0], [1.0]].view()).unwrap();
    assert_eq!(evaluator.diagnostics().unwrap().high_rows, 2);
    assert_eq!(evaluation.performance_deficit(), &array![[-1.0], [-1.0]]);
    assert_eq!(
        evaluation.physical_feasibility_deficit(),
        &array![[2.0], [2.0]]
    );
}

#[test]
/// Distinguish absent bands, an explicit zero band, and unavailable calibration evidence.
fn uncertainty_thresholds_preserve_missing_and_zero_semantics() {
    let deficits = array![[-1.0], [0.0], [1.0]];
    assert_eq!(
        ScoreThreshold::default().select(deficits.view()).unwrap(),
        array![false, false, false]
    );
    assert_eq!(
        ScoreThreshold::symmetric(0.0)
            .unwrap()
            .select(deficits.view())
            .unwrap(),
        array![false, true, false]
    );
    let mut policy = ScoreThreshold {
        calibration: CalibrationEvidence::NoErrorsConservative,
        ..ScoreThreshold::default()
    };
    assert_eq!(
        policy.select(deficits.view()).unwrap(),
        array![true, true, true]
    );
    policy.calibration = CalibrationEvidence::NoErrorsEmpirical;
    assert!(policy.select(deficits.view()).is_err());
    policy.interval = Some((-0.1, 0.1));
    assert_eq!(
        policy.select(deficits.view()).unwrap(),
        array![false, true, false]
    );
    policy.calibration = CalibrationEvidence::InsufficientEvidence;
    policy.interval = Some((1.0, -1.0));
    assert!(policy.select(deficits.view()).is_err());
    let extreme = array![[f64::MAX, f64::MAX]];
    assert_eq!(
        ScoreThreshold::default().select(extreme.view()).unwrap(),
        array![false]
    );
    assert_eq!(
        ScoreThreshold {
            calibration: CalibrationEvidence::InsufficientEvidence,
            ..ScoreThreshold::default()
        }
        .select(extreme.view())
        .unwrap(),
        array![true]
    );
}

#[test]
/// Screen predictions before model work and retain effective measures with their trusted-range mask.
fn prediction_range_screening_preserves_only_available_evidence() {
    let conversion = DeficitConversionPolicy::default();
    let range = PredictionRange::from_training(
        array![[0.0], [1.0]].view(),
        array![[-4.0], [-4.0]].view(),
        &conversion,
        EmptyPredictionRangePolicy::Error,
    )
    .unwrap();
    let group = PredictionGroup::new(
        |samples| Ok(Array2::from_elem((samples.nrows(), 1), -4.0)),
        conversion,
        range,
    )
    .unwrap();
    let mut evaluator = FastForwardEvaluator::new(
        group,
        PredictionGroup::default_deficit(Array1::zeros(0)).unwrap(),
    );
    evaluator.set_diagnostics(true);
    let result = evaluator.evaluate(array![[0.5], [2.0]].view()).unwrap();
    assert_eq!(
        result.performance_deficit(),
        &array![[-4.0], [f64::INFINITY]]
    );
    assert_eq!(
        evaluator.diagnostics().unwrap().performance_measure,
        array![[-4.0], [f64::INFINITY]]
    );
    assert_eq!(
        evaluator
            .diagnostics()
            .unwrap()
            .performance_prediction_range_valid,
        Some(array![true, false])
    );
    assert!(
        PredictionRange::from_training(
            array![[0.0]].view(),
            array![[1.0]].view(),
            &DeficitConversionPolicy::default(),
            EmptyPredictionRangePolicy::Error
        )
        .is_err()
    );
    let empty_range = PredictionRange::from_training(
        array![[0.0]].view(),
        array![[1.0]].view(),
        &DeficitConversionPolicy::default(),
        EmptyPredictionRangePolicy::RejectAll,
    )
    .unwrap();
    let group = PredictionGroup::new(
        |samples: ArrayView2<'_, f64>| Ok(Array2::from_elem((samples.nrows(), 1), -4.0)),
        DeficitConversionPolicy::default(),
        empty_range,
    )
    .unwrap();
    let mut rejected = FastForwardEvaluator::new(
        group,
        PredictionGroup::default_deficit(Array1::zeros(0)).unwrap(),
    );
    assert_eq!(
        rejected
            .evaluate(array![[0.0]].view())
            .unwrap()
            .performance_deficit(),
        &array![[f64::INFINITY]]
    );
}

#[test]
/// Reuse core mapping conversion, including asymmetric signed deficits and inactive requirements.
fn mapped_evaluations_reuse_shared_conversion_without_losing_rejection() {
    let policy = DeficitConversionPolicy {
        lower_limit: Some(array![f64::NEG_INFINITY]),
        upper_limit: Some(array![f64::INFINITY]),
        ..DeficitConversionPolicy::default()
    };
    let mapped = MappedDesignEvaluator::new(
        |samples: ArrayView2<'_, f64>| {
            MappingResponse::new(samples.to_owned(), Array2::zeros((samples.nrows(), 0)))
        },
        policy,
        DeficitConversionPolicy::default(),
    )
    .unwrap();
    let mut leaf = mapped;
    assert_eq!(
        leaf.evaluate(array![[0.0], [1.0]].view())
            .unwrap()
            .performance_deficit(),
        &array![[f64::NEG_INFINITY], [f64::NEG_INFINITY]]
    );
    // A finite design can produce an explicit raw model rejection even with inactive limits.
    let mut rejected = MappedDesignEvaluator::new(
        |samples: ArrayView2<'_, f64>| {
            MappingResponse::new(
                Array2::from_elem((samples.nrows(), 1), f64::INFINITY),
                Array2::zeros((samples.nrows(), 0)),
            )
        },
        DeficitConversionPolicy {
            upper_limit: Some(array![f64::INFINITY]),
            ..DeficitConversionPolicy::default()
        },
        DeficitConversionPolicy::default(),
    )
    .unwrap();
    assert_eq!(
        rejected
            .evaluate(array![[0.0]].view())
            .unwrap()
            .performance_deficit()[(0, 0)],
        f64::INFINITY
    );
}

#[test]
/// Find bounded compensating coordinates and return rows in original order despite nearest-neighbor traversal.
fn compensation_finds_actual_satisfying_designs_in_input_order() {
    let space =
        CompensationSpace::new(vec![true, false], array![-2.0, -2.0], array![2.0, 2.0]).unwrap();
    let base = |samples: ArrayView2<'_, f64>| {
        let deficit = Array2::from_shape_fn((samples.nrows(), 1), |(row, _)| {
            (samples[(row, 0)] + samples[(row, 1)]).abs() - 0.01
        });
        DesignEvaluation::new(deficit, Array2::zeros((samples.nrows(), 0)))
    };
    let options = CompensationOptions {
        retention: CompensationRetention {
            designs: true,
            path: true,
            searches: true,
            ..CompensationRetention::default()
        },
        ..CompensationOptions::default()
    };
    let mut evaluator = CompensationEvaluator::new(base, space, options).unwrap();
    let evaluation = evaluator
        .evaluate(array![[1.0], [-1.0], [0.0]].view())
        .unwrap();
    assert!(
        evaluation
            .performance_deficit()
            .iter()
            .all(|value| *value <= 0.0)
    );
    let diagnostics = evaluator.diagnostics().unwrap();
    assert_eq!(
        diagnostics.a_space_path_order.as_ref().unwrap(),
        &vec![0, 2, 1]
    );
    for (index, a) in [1.0_f64, -1.0, 0.0].iter().enumerate() {
        let b = diagnostics.samples[index]
            .b_space_selected
            .as_ref()
            .unwrap()[0];
        assert!((a + b).abs() <= 0.01);
        assert_eq!(
            diagnostics.samples[index].status,
            CompensationRowStatus::Complete
        );
    }
    assert_eq!(
        diagnostics
            .samples
            .iter()
            .map(|row| row.number_of_evaluations)
            .sum::<usize>(),
        diagnostics.number_of_evaluations
    );
}

struct ProposedDesignOptimizer;

impl CompensationOptimizer for ProposedDesignOptimizer {
    /// Return an unevaluated proposal to ensure the compensation adapter resolves real model evidence.
    fn optimize(
        &mut self,
        _objective: &mut dyn CompensationObjective,
        _initial: ArrayView1<'_, f64>,
        _bounds: &DesignBox,
    ) -> Result<CompensationSearchResult> {
        Ok(CompensationSearchResult {
            design: array![1.0],
            termination: CompensationSearchTermination::CustomReturned,
            iterations: 0,
        })
    }
}

#[test]
/// Verify custom proposals before ranking and retain the better actual initial design.
fn compensation_custom_proposals_cannot_supply_false_success() {
    let calls = Cell::new(0);
    let base = |samples: ArrayView2<'_, f64>| {
        calls.set(calls.get() + samples.nrows());
        DesignEvaluation::new(
            samples
                .column(1)
                .mapv(|b| b + 0.5)
                .insert_axis(ndarray::Axis(1)),
            Array2::zeros((samples.nrows(), 0)),
        )
    };
    let space = CompensationSpace::new(vec![true, false], array![-1.0], array![1.0]).unwrap();
    let mut evaluator = CompensationEvaluator::with_optimizer(
        base,
        space,
        CompensationOptions::default(),
        ProposedDesignOptimizer,
    )
    .unwrap();
    assert_eq!(
        evaluator
            .evaluate(array![[0.0]].view())
            .unwrap()
            .performance_deficit(),
        &array![[0.5]]
    );
    assert_eq!(calls.get(), 2);
}

#[test]
/// Recover physical feasibility during native polling and reject a custom proposal with better performance but violated physics.
fn compensation_uses_physical_constraints_for_search_and_selection() {
    let space = CompensationSpace::new(vec![true, false], array![-1.0], array![1.0]).unwrap();
    let base = |samples: ArrayView2<'_, f64>| {
        let b = samples.column(1).to_owned().insert_axis(ndarray::Axis(1));
        DesignEvaluation::new(b.mapv(|b| b - 0.75), b.mapv(|b| 0.25 - b))
    };
    let mut native =
        CompensationEvaluator::new(base, space.clone(), CompensationOptions::default()).unwrap();
    let recovered = native.evaluate(array![[0.0]].view()).unwrap();
    assert!(
        recovered
            .performance_deficit()
            .iter()
            .all(|value| *value <= 0.0)
    );
    assert!(
        recovered
            .physical_feasibility_deficit()
            .iter()
            .all(|value| *value <= 0.0)
    );

    let base = |samples: ArrayView2<'_, f64>| {
        let b = samples.column(1).to_owned().insert_axis(ndarray::Axis(1));
        DesignEvaluation::new(
            b.mapv(|b| if b > 0.0 { -10.0 } else { 1.0 }),
            b.mapv(|b| b - 0.5),
        )
    };
    let propose = |_objective: &mut dyn CompensationObjective,
                   _initial: ArrayView1<'_, f64>,
                   _bounds: &DesignBox| {
        Ok(CompensationSearchResult {
            design: array![1.0],
            termination: CompensationSearchTermination::CustomReturned,
            iterations: 0,
        })
    };
    let mut custom =
        CompensationEvaluator::with_optimizer(base, space, CompensationOptions::default(), propose)
            .unwrap();
    let selected = custom.evaluate(array![[0.0]].view()).unwrap();
    assert_eq!(selected.performance_deficit(), &array![[1.0]]);
    assert_eq!(selected.physical_feasibility_deficit(), &array![[-0.5]]);
}

#[test]
/// Rank conflicting infeasible starts consistently and verify custom proposals. In noisy mode a refinement competes by a fresh observation.
fn explicit_selection_policy_controls_infeasible_starts_and_actual_final_evidence() {
    assert_eq!(
        CompensationOptions::default().selection_policy,
        CompensationSelectionPolicy::PerformanceScore
    );
    for policy in [
        CompensationSelectionPolicy::PerformanceScore,
        CompensationSelectionPolicy::PhysicalViolationThenPerformance,
    ] {
        for noisy in [false, true] {
            let calls = Cell::new(0_usize);
            let first_solver_start = Cell::new(None);
            let base = |samples: ArrayView2<'_, f64>| {
                calls.set(calls.get() + samples.nrows());
                let (performance, physical) = if noisy && calls.get() == 3 {
                    // The fresh observation of the refinement is worse, so the earlier start stays selected.
                    (99.0, 7.0)
                } else if samples[(0, 1)] == 0.0 {
                    (-10.0, 5.0)
                } else {
                    (2.0, 1.0)
                };
                constant_evaluation(samples, performance, Some(physical))
            };
            let optimizer = |_objective: &mut dyn CompensationObjective,
                             initial: ArrayView1<'_, f64>,
                             _bounds: &DesignBox| {
                first_solver_start.set(Some(initial[0]));
                // Propose the other already examined witness. Its real evidence must govern selection.
                Ok(CompensationSearchResult {
                    design: array![1.0 - initial[0]],
                    termination: CompensationSearchTermination::CustomReturned,
                    iterations: 0,
                })
            };
            let options = CompensationOptions {
                initial_design: Some(array![0.0]),
                additional_starts: vec![array![1.0]],
                use_center: false,
                use_closest: false,
                maximum_optimizations: Some(1),
                noisy_repeats: noisy,
                selection_policy: policy,
                retention: CompensationRetention {
                    designs: true,
                    scores: true,
                    searches: true,
                    ..CompensationRetention::default()
                },
                ..CompensationOptions::default()
            };
            let space =
                CompensationSpace::new(vec![true, false], array![0.0], array![1.0]).unwrap();
            let mut evaluator =
                CompensationEvaluator::with_optimizer(base, space, options, optimizer).unwrap();
            let evaluation = evaluator.evaluate(array![[0.0]].view()).unwrap();
            let (selected_b, performance, physical) = match policy {
                CompensationSelectionPolicy::PerformanceScore => (0.0, -10.0, 5.0),
                CompensationSelectionPolicy::PhysicalViolationThenPerformance => (1.0, 2.0, 1.0),
            };
            assert_eq!(first_solver_start.get(), Some(selected_b));
            assert_eq!(evaluation.performance_deficit(), &array![[performance]]);
            assert_eq!(
                evaluation.physical_feasibility_deficit(),
                &array![[physical]]
            );
            let expected_rows = if noisy { 3 } else { 2 };
            assert_eq!(calls.get(), expected_rows);
            let diagnostics = evaluator.diagnostics().unwrap();
            assert_eq!(diagnostics.selection_policy, policy);
            let row = &diagnostics.samples[0];
            assert_eq!(row.b_space_selected.as_ref().unwrap(), &array![selected_b]);
            assert_eq!(row.number_of_evaluations, expected_rows);
            assert_eq!(row.attempted_starts, 2);
            assert_eq!(row.attempted_refinements, 1);
            assert_eq!(row.skipped_refinements, 1);
            assert_eq!(
                row.termination,
                Some(CompensationRowTermination::RefinementLimit)
            );
            assert!((row.performance_score.unwrap() - performance).abs() < 1e-12);
            assert_eq!(
                row.search_outputs.as_ref().unwrap()[0].design,
                array![1.0 - selected_b]
            );
        }
    }
}

#[test]
/// Noisy mode evaluates duplicate starts again. The selected row is one observation, and no final evaluation replaces it.
fn noisy_compensation_repeats_starts_without_a_final_evaluation() {
    let calls = Rc::new(Cell::new(0));
    let shared = Rc::clone(&calls);
    let base = move |samples: ArrayView2<'_, f64>| {
        shared.set(shared.get() + 1);
        constant_evaluation(samples, if shared.get() < 3 { -1.0 } else { 7.0 }, None)
    };
    let space = CompensationSpace::new(vec![true, false], array![-1.0], array![1.0]).unwrap();
    let options = CompensationOptions {
        initial_design: Some(array![0.0]),
        noisy_repeats: true,
        maximum_optimizations: Some(0),
        do_not_optimize_if_initial_is_valid: false,
        ..CompensationOptions::default()
    };
    let mut evaluator = CompensationEvaluator::new(base, space, options).unwrap();
    assert_eq!(
        evaluator
            .evaluate(array![[0.0]].view())
            .unwrap()
            .performance_deficit(),
        &array![[-1.0]]
    );
    assert_eq!(calls.get(), 2);
    assert_eq!(evaluator.diagnostics().unwrap().number_of_evaluations, 2);
}

/// A point that a solver only examines cannot become the selected design.
/// Protects against selecting an interior trial that the solver itself rejected.
#[test]
fn solver_trial_points_do_not_become_the_selected_design() {
    let base = |samples: ArrayView2<'_, f64>| {
        DesignEvaluation::new(
            samples
                .column(1)
                .mapv(|b| (b - 0.9).abs() + 1.0)
                .insert_axis(ndarray::Axis(1)),
            Array2::zeros((samples.nrows(), 0)),
        )
    };
    let optimizer = |objective: &mut dyn CompensationObjective,
                     initial: ArrayView1<'_, f64>,
                     _bounds: &DesignBox| {
        objective.evaluate(array![0.9].view())?;
        Ok(CompensationSearchResult {
            design: initial.to_owned(),
            termination: CompensationSearchTermination::CustomReturned,
            iterations: 1,
        })
    };
    let space = CompensationSpace::new(vec![true, false], array![0.0], array![1.0]).unwrap();
    let options = CompensationOptions {
        initial_design: Some(array![0.0]),
        use_center: false,
        use_closest: false,
        retention: CompensationRetention {
            designs: true,
            ..CompensationRetention::default()
        },
        ..CompensationOptions::default()
    };
    let mut evaluator =
        CompensationEvaluator::with_optimizer(base, space, options, optimizer).unwrap();
    evaluator.evaluate(array![[0.0]].view()).unwrap();
    assert_eq!(
        evaluator.diagnostics().unwrap().samples[0]
            .b_space_selected
            .as_ref()
            .unwrap(),
        &array![0.0]
    );
}

#[test]
/// Return a declared empty schema without model work and distinguish retained empty paths from disabled paths.
fn empty_compensation_requires_available_schema_and_preserves_retention() {
    let calls = Cell::new(0);
    let base = |samples: ArrayView2<'_, f64>| {
        calls.set(calls.get() + 1);
        constant_evaluation(samples, -1.0, None)
    };
    let space = CompensationSpace::new(vec![true, false], array![0.0], array![0.0]).unwrap();
    let options = CompensationOptions {
        requirement_widths: Some((2, 0)),
        retention: CompensationRetention {
            path: true,
            ..CompensationRetention::default()
        },
        ..CompensationOptions::default()
    };
    let mut evaluator = CompensationEvaluator::new(base, space, options).unwrap();
    let evaluation = evaluator.evaluate(Array2::zeros((0, 1)).view()).unwrap();
    assert_eq!(evaluation.performance_deficit().dim(), (0, 2));
    assert_eq!(evaluation.physical_feasibility_deficit().dim(), (0, 0));
    assert_eq!(calls.get(), 0);
    assert_eq!(
        evaluator.diagnostics().unwrap().a_space_path_order,
        Some(Vec::new())
    );
}

#[test]
/// Reject malformed inputs before any model rows, and keep extreme finite midpoints representable.
fn compensation_validates_a_bounds_and_preserves_extreme_midpoint() {
    let space = CompensationSpace::new(
        vec![true, false],
        array![-1.0, -f64::MAX],
        array![1.0, f64::MAX],
    )
    .unwrap();
    let calls = Cell::new(0);
    let base = |samples: ArrayView2<'_, f64>| {
        calls.set(calls.get() + 1);
        assert_eq!(samples[(0, 1)], 0.0);
        constant_evaluation(samples, -1.0, None)
    };
    let mut evaluator =
        CompensationEvaluator::new(base, space, CompensationOptions::default()).unwrap();
    assert!(evaluator.evaluate(array![[2.0]].view()).is_err());
    assert_eq!(calls.get(), 0);
    assert!(evaluator.evaluate(array![[0.0]].view()).is_ok());
    assert_eq!(calls.get(), 1);
}
