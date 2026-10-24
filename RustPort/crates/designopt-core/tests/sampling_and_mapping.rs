//! Native sampling and mapping behavior used by optimization workflows.

use designopt_core::{
    BadScorePolicy, BottomUpMapping, DeficitConversionPolicy, DeficitScoringPolicy, DesignBox,
    DesignEvaluator, FixedVariableMapping, GoodScorePolicy, MappedDesignEvaluator, MappingResponse,
    RejectionSamplingOptions, SamplingTermination, sample_full_factorial, sample_latin_hypercube,
    sample_rejection, score_deficits_with_policy,
};
use ndarray::{Array1, Array2, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Stratified sampling covers every free interval. Factorial sampling retains its documented order.
#[test]
fn latin_intervals_and_factorial_combinations_cover_the_box() {
    let bounds = DesignBox::new(array![0.0, 4.0, -1.0], array![1.0, 4.0, 1.0]).unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(31);
    let latin = sample_latin_hypercube(&bounds, 16, &mut rng).unwrap();
    assert!(bounds.contains(latin.view()).unwrap().iter().all(|x| *x));
    for column in [0, 2] {
        let mut strata: Vec<usize> = latin
            .column(column)
            .iter()
            .map(|value| {
                (((value - bounds.lower()[column])
                    / (bounds.upper()[column] - bounds.lower()[column]))
                    * 16.0)
                    .floor() as usize
            })
            .collect();
        strata.sort_unstable();
        assert_eq!(strata, (0..16).collect::<Vec<usize>>());
    }
    let simple = DesignBox::new(array![0.0, 0.0], array![1.0, 2.0]).unwrap();
    assert_eq!(
        sample_full_factorial(&simple, 2, false).unwrap(),
        array![[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [1.0, 2.0]]
    );
    assert_eq!(
        sample_full_factorial(&simple, 1, false).unwrap(),
        array![[0.5, 1.0]]
    );
    assert!(sample_full_factorial(&simple, usize::MAX, false).is_err());
}

/// Exhausted sampling budgets return partial evidence instead of false completion.
#[test]
fn rejection_sampling_distinguishes_completion_from_budget_exhaustion() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(9);
    let options = RejectionSamplingOptions {
        batch_size: 3,
        max_proposals: 7,
        retain_history: true,
    };
    let mut reject = |rows: ArrayView2<'_, f64>| Ok(Array1::from_elem(rows.nrows(), false));
    let partial = sample_rejection(&bounds, 2, &mut rng, &mut reject, &options).unwrap();
    assert_eq!(
        partial.termination,
        SamplingTermination::ProposalBudgetExhausted
    );
    assert_eq!(partial.samples.dim(), (0, 1));
    assert_eq!(partial.proposals, 7);
    assert_eq!(partial.batches, 3);
    assert_eq!(partial.history.unwrap().proposals.dim(), (7, 1));
    let mut accept = |rows: ArrayView2<'_, f64>| Ok(Array1::from_elem(rows.nrows(), true));
    let complete = sample_rejection(&bounds, 2, &mut rng, &mut accept, &options).unwrap();
    assert_eq!(
        complete.termination,
        SamplingTermination::SampleCountReached
    );
    assert_eq!(complete.samples.nrows(), 2);
    assert_eq!(complete.proposals, 3);
}

/// Fixed-variable adapters preserve coordinate order and convert model responses with stable scales.
#[test]
fn fixed_variables_and_requirement_conversion_compose_with_diagnostics() {
    let model = |rows: ArrayView2<'_, f64>| {
        assert_eq!(rows.ncols(), 3);
        let response = rows
            .sum_axis(ndarray::Axis(1))
            .insert_axis(ndarray::Axis(1));
        MappingResponse::new(response, Array2::zeros((rows.nrows(), 0)))
    };
    let fixed = FixedVariableMapping::new(model, vec![Some(2.0), None, Some(4.0)]).unwrap();
    assert_eq!(fixed.free_dimension(), 1);
    assert_eq!(
        fixed.expand(array![[1.0], [3.0]].view()).unwrap(),
        array![[2.0, 1.0, 4.0], [2.0, 3.0, 4.0]]
    );
    let policy = DeficitConversionPolicy {
        upper_limit: Some(array![8.0]),
        normalization_factor: Some(array![1.0]),
        ..Default::default()
    };
    let mut evaluator =
        MappedDesignEvaluator::new(fixed, policy, DeficitConversionPolicy::default()).unwrap();
    evaluator.set_diagnostics(true);
    let evaluated = evaluator.evaluate(array![[1.0], [3.0]].view()).unwrap();
    assert_eq!(evaluated.performance_deficit(), &array![[-1.0], [1.0]]);
    let diagnostics = evaluator.diagnostics().unwrap();
    assert_eq!(diagnostics.samples, 2);
    assert_eq!(diagnostics.evaluations, 1);
    assert_eq!(
        diagnostics
            .last_response
            .as_ref()
            .unwrap()
            .performance_measure(),
        &array![[7.0], [9.0]]
    );
    let broken =
        |_: ArrayView2<'_, f64>| MappingResponse::new(Array2::zeros((0, 1)), Array2::zeros((0, 0)));
    let mut adapter = FixedVariableMapping::new(broken, vec![None]).unwrap();
    assert!(adapter.map(array![[1.0]].view()).is_err());
}

/// Worst-case ranking weights violations and divides satisfying margins without changing labels.
#[test]
fn worst_case_ranking_weights_violations_and_satisfying_margins_separately() {
    let policy = DeficitScoringPolicy {
        good: GoodScorePolicy::WorstCase,
        bad: BadScorePolicy::WorstCase,
    };
    let (labels, scores) = score_deficits_with_policy(
        array![
            [-0.5, -1.0],
            [3.0, 4.0],
            [f64::NEG_INFINITY, f64::NEG_INFINITY]
        ]
        .view(),
        Some(array![2.0, 1.0].view()),
        &policy,
    )
    .unwrap();
    assert_eq!(labels, array![true, false, true]);
    assert_eq!(scores, array![-0.25, 6.0, -1.0]);
    let (_, scores) =
        score_deficits_with_policy(array![[f64::MAX, f64::MAX]].view(), None, &policy).unwrap();
    assert_eq!(scores, array![f64::MAX]);
}

/// A mapping's positive-infinity rejection survives lower-only and fully inactive limits in both groups.
#[test]
fn mapped_model_rejections_survive_any_limit_configuration() {
    for lower in [0.0, f64::NEG_INFINITY] {
        let model =
            |rows: ArrayView2<'_, f64>| MappingResponse::new(rows.to_owned(), rows.to_owned());
        let policy = DeficitConversionPolicy {
            lower_limit: Some(array![lower]),
            upper_limit: Some(array![f64::INFINITY]),
            ..Default::default()
        };
        let mut evaluator = MappedDesignEvaluator::new(model, policy.clone(), policy).unwrap();
        let result = evaluator.evaluate(array![[f64::INFINITY]].view());
        // Design inputs are finite. The physical model supplies the rejection response.
        assert!(result.is_err());
        let rejecting_model = |rows: ArrayView2<'_, f64>| {
            let response = Array2::from_shape_fn((rows.nrows(), 1), |(row, _)| {
                if row == 0 {
                    f64::INFINITY
                } else {
                    f64::NEG_INFINITY
                }
            });
            MappingResponse::new(response.clone(), response)
        };
        let policy = DeficitConversionPolicy {
            lower_limit: Some(array![lower]),
            upper_limit: Some(array![f64::INFINITY]),
            ..Default::default()
        };
        let mut evaluator =
            MappedDesignEvaluator::new(rejecting_model, policy.clone(), policy).unwrap();
        let result = evaluator.evaluate(array![[0.0], [1.0]].view()).unwrap();
        assert_eq!(result.performance_deficit()[(0, 0)], f64::INFINITY);
        assert_eq!(result.physical_feasibility_deficit()[(0, 0)], f64::INFINITY);
        let expected_negative = if lower == f64::NEG_INFINITY {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
        assert_eq!(result.performance_deficit()[(1, 0)], expected_negative);
        assert_eq!(
            result.physical_feasibility_deficit()[(1, 0)],
            expected_negative
        );
    }
}
