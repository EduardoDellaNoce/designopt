//! Protect optional actual base evidence after compensation optimizer proposals.

use designopt_core::{DesignBox, DesignEvaluation};
use designopt_sso::evaluation::*;
use designopt_sso::model_work::{LeafEvaluator, ModelWorkPolicy, evaluate_with_work};
use ndarray::{Array2, ArrayView1, ArrayView2, array};
use std::cell::Cell;

/// Retention records the verified full design and deficits without adding physical model work.
#[test]
fn optimizer_base_records_keep_actual_evidence_without_extra_calls() {
    for retain in [false, true] {
        let calls = Cell::new(0usize);
        let base = LeafEvaluator::new(|samples: ArrayView2<'_, f64>| {
            calls.set(calls.get() + samples.nrows());
            DesignEvaluation::new(
                Array2::from_shape_fn((samples.nrows(), 1), |(row, _)| 1.0 - samples[[row, 1]]),
                Array2::zeros((samples.nrows(), 0)),
            )
        });
        let optimizer = |_: &mut dyn CompensationObjective,
                         _: ArrayView1<'_, f64>,
                         _: &DesignBox,
                         _: &CompensationSearchOptions| {
            Ok(CompensationSearchResult {
                design: array![1.0],
                termination: CompensationSearchTermination::CustomReturned,
                iterations: 0,
            })
        };
        let options = CompensationOptions {
            initial_design: Some(array![0.0]),
            use_center: false,
            use_closest: false,
            retention: CompensationRetention {
                base_evaluations: retain,
                ..Default::default()
            },
            ..Default::default()
        };
        let space = CompensationSpace::new(vec![true, false], array![0.0], array![1.0]).unwrap();
        let mut evaluator =
            CompensationEvaluator::with_optimizer(base, space, options, optimizer).unwrap();
        let result = evaluate_with_work(
            &mut evaluator,
            array![[0.25]].view(),
            ModelWorkPolicy::default(),
        );
        assert_eq!(result.result.unwrap().performance_deficit(), &array![[0.0]]);
        assert_eq!(calls.get(), 2);
        let records =
            &evaluator.diagnostics().unwrap().samples[0].base_evaluation_records_optimization;
        if retain {
            let records = records.as_ref().unwrap();
            assert_eq!(records.len(), 1);
            assert_eq!(records[0].design, array![0.25, 1.0]);
            assert_eq!(records[0].performance_deficit, array![[0.0]]);
            assert_eq!(records[0].physical_feasibility_deficit.dim(), (1, 0));
        } else {
            assert!(records.is_none());
        }
    }
}
